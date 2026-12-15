"""Étude hors échantillon des références logistiques et des résolutions temporelles."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from . import data, events, sim, validation
from .core import RESERVED, array, atomic, epoch, protocol, save, sha, table
from .hpc import _lock, cache_key, parallel_map

DAY = 86400
FIELDS = ("body", "upper", "lower", "ret", "age", "mask")
QUANTILE_END = epoch("2020-08-04")
THRESHOLDS = ("atr", "atr_0.8", "atr_1.2", "relative_0.002", "q60")
CACHE_FORMAT = 1


def _inputs(root, c):
    files = data.discover(root)[0]["M1"]
    return cache_key(
        CACHE_FORMAT,
        c,
        FIELDS,
        THRESHOLDS,
        QUANTILE_END,
        inspect.getsource(_engineer),
        inspect.getsource(prepare_cache),
        [sha(f) for f in [*files, data.__file__, events.__file__]],
    )


def _engineer(frame, name, partial):
    f = data.features(frame, [name], partial)
    values = f[[name + "_" + field for field in FIELDS]].to_numpy(dtype=np.float32, copy=True)
    values[:, 3] /= 0.00035 * np.sqrt(data.MINUTES[name] or 30 * 1440)
    values[:, 4] /= (data.MINUTES[name] or 30 * 1440) * 60
    return np.ascontiguousarray(np.nan_to_num(values).clip(-10, 10)), f[name + "_atr14"].to_numpy()


def prepare_cache(root, out):
    """Feature arrays carry no labels. Each scale is stored independently and mapped read-only."""
    c, _ = protocol()
    key = _inputs(root, c)
    directory = Path(out) / "inputs" / key
    marker = directory / "manifest.json"
    with _lock(directory / ".lock"):
        if marker.exists():
            meta = json.loads(marker.read_text())
            if all(
                (directory / file).is_file() and sha(directory / file) == fingerprint
                for file, fingerprint in meta["files"].items()
            ):
                return directory
        ticks = data.load_m1(root, c["first_day"], c["reserved"])
        t = ticks.time.to_numpy() + 60
        if len(t) < 1 or t[0] >= QUANTILE_END or t[-1] > RESERVED:
            raise ValueError("Période historique absente ou réservée")
        table(directory / "bars.parquet", ticks)
        array(directory / "time.npy", t)
        for partial, scales in [(False, data.ALL_SCALES), (True, data.MAIN_SCALES)]:
            for name in scales:
                values, atr = _engineer(ticks, name, partial)
                suffix = "-partial" if partial else ""
                array(directory / f"{name}{suffix}.npy", values)
                if name == "M15" and not partial:
                    array(directory / "unit.npy", atr)
                print("Variables", name, suffix, flush=True)
        unit = np.load(directory / "unit.npy")
        level = events.Scale.quantile(unit, t, QUANTILE_END)
        for threshold in THRESHOLDS:
            if threshold == "q60":
                eligible = t >= QUANTILE_END
                u = np.full(len(t), np.nan)
                u[eligible] = level.transform(ticks.loc[eligible], None)
            elif threshold == "relative_0.002":
                u = events.Scale("relative", 0.002).transform(ticks, unit)
            else:
                u = unit * (1 if threshold == "atr" else float(threshold.split("_")[1]))
            lab = events.labels(ticks, u, c["primary"], c["target"], c["stop"], c["pullback"])
            array(directory / f"{threshold}-y.npy", lab.y.fillna(-2).to_numpy(np.int8) + 1)
            array(directory / f"{threshold}-episode.npy", lab.episode_id.to_numpy())
            array(directory / f"{threshold}-end.npy", lab.label_end.to_numpy())
            print("Cible", threshold, len(lab), flush=True)
            del lab
        paths = [*directory.glob("*.npy"), directory / "bars.parquet"]
        save(
            marker,
            {
                "fingerprint": key,
                "n": len(t),
                "q60": level.value,
                "q_cut": QUANTILE_END,
                "files": {f.name: sha(f) for f in paths},
            },
        )
    return directory


def jobs(seeds):
    """Same decisions across all variants. Trial count is fixed before scoring."""
    main = data.MAIN_SCALES
    for seed in seeds:
        for days, observe, mode in [
            (10, 3, "rolling"),
            (30, 5, "rolling"),
            (45, 5, "rolling"),
            (45, 30, "rolling"),
            (None, 30, "expanding"),
            (None, 30, "resume"),
        ]:
            yield (days, observe, mode, main, "atr", False, seed)
        for scales in [
            main,
            data.ALL_SCALES,
            *((s,) for s in data.ALL_SCALES),
            *[tuple(k for k in main if k != s) for s in main],
            main[:3],
            main[3:],
        ]:
            yield (None, 366, "annual", scales, "atr", False, seed)
        yield (None, 366, "annual", main, "atr", True, seed)
        for method in THRESHOLDS[1:]:
            yield (None, 366, "annual", main, method, False, seed)


def _calendar(first, end, observe):
    if not 0 < observe <= 366 or first >= end or end > RESERVED:
        raise ValueError("Plage de validation interdite")
    while first < end:
        stop = min(first + observe * DAY, end)
        yield first, stop
        first = stop


def _fit(x, y, idx, seed, estimator=None):
    """One shuffled epoch on eligible examples, with a frozen input transform."""
    if estimator is None:
        estimator = SGDClassifier(
            loss="log_loss",
            learning_rate="constant",
            eta0=0.001,
            average=True,
            alpha=1e-4,
            random_state=seed,
            n_jobs=1,
        )
    if not len(idx) or (y[idx] < 0).any():
        raise ValueError("Cible censurée ou aucun exemple admis")
    estimator.partial_fit(x[idx], y[idx], classes=np.arange(3))
    return estimator


def _proba(x, weights, bias):
    from scipy.special import expit

    p = expit(x @ weights.T + bias)
    return p / p.sum(axis=1, keepdims=True)


def _predict(t, x, y, r, episodes, plan, c):
    """No observation's outcome may influence its own signal, even for calibration."""
    days, observe, mode, _, _, _, seed = plan
    previous = None
    estimator = None
    folds = []
    chunks = []
    for period in (2023, 2024):
        first = epoch(f"{period}-01-01")
        end = epoch(f"{period + 1}-01-01")
        for start, stop in _calendar(first, end, observe):
            meta = start - (1 if days == 10 else 5) * DAY
            since = t[0] if days is None else meta - days * DAY
            if mode == "resume" and previous is not None:
                since = previous - c["embargo_minutes"] * 60
            left, _cut, begin, right = t.searchsorted([since, meta, start, stop])
            section = slice(left, begin)
            train, cal = validation.split(
                t[section], r[section], episodes[section], meta, start, c["embargo_minutes"], since=since
            )
            train += left
            cal += left
            train = train[y[train] >= 0]
            valid = np.arange(begin, right)
            if not len(valid) or not len(cal):
                raise ValueError("Pli non observable")
            validation.check_time(t[valid], t[valid], resolved=r[train], cutoff=meta)
            estimator = _fit(x, y, train, seed, estimator if mode == "resume" else None)
            previous = meta
            threshold = np.quantile(
                estimator.predict_proba(x[cal])[:, [0, 2]].max(axis=1), c["alert_quantile"]
            )
            predicted = estimator.predict_proba(x[valid])
            sample = slice(begin, min(begin + 32, right))
            np.testing.assert_allclose(
                _proba(x[sample], estimator.coef_, estimator.intercept_), predicted[:32], atol=2e-6
            )
            score = predicted[:, [0, 2]].max(axis=1)
            signal = np.sign(predicted[:, 2] - predicted[:, 0]).astype(np.int8)
            signal[score <= threshold] = 0
            chunks.append((valid, predicted, signal, np.full(len(valid), len(folds), np.int16)))
            folds.append(
                {
                    "fold": len(folds),
                    "period": period,
                    "cutoff": int(meta),
                    "start": start,
                    "stop": stop,
                    "max_label_end": int(r[train].max()),
                    "first_train": int(t[train[0]]),
                    "last_train": int(t[train[-1]]),
                    "n_new": len(train),
                    "n_cal": len(cal),
                    "n_test": len(valid),
                    "alert_threshold": float(threshold),
                    "weights": estimator.coef_.tolist(),
                    "intercept": estimator.intercept_.tolist(),
                }
            )
    return (*(np.concatenate(v) for v in zip(*chunks)), folds)


def _measure(y, p, ep, signal, days):
    valid = y >= 0
    out = {
        "n": len(y),
        "resolved": int(valid.sum()),
        "coverage": float(valid.mean()),
        "alerts": int((signal != 0).sum()),
    }
    if not valid.any():
        return out
    truth, proba = y[valid], p[valid].astype(float)
    proba /= proba.sum(1, keepdims=True)
    out["log_loss"] = float(log_loss(truth, proba, labels=[0, 1, 2]))
    out["brier"] = float(np.mean(np.sum((np.eye(3)[truth] - proba) ** 2, axis=1)))
    for label, name in [(0, "down"), (2, "up")]:
        hit = truth == label
        alert = signal[valid] == label - 1
        ids = ep[valid]
        n_ep = len(np.unique(ids[hit & (ids >= 0)]))
        n_hits = len(np.unique(ids[hit & alert & (ids >= 0)]))
        out[f"episodes_{name}"] = n_ep
        out[f"prevalence_{name}"] = float(hit.mean())
        out[f"ap_{name}"] = (
            float(average_precision_score(hit, proba[:, label])) if hit.any() and not hit.all() else None
        )
        out[f"precision_{name}"] = float(hit[alert].mean()) if alert.any() else None
        out[f"fp_day_{name}"] = float((~hit & alert).sum() / days)
        out[f"episode_recall_{name}"] = n_hits / n_ep if n_ep else None
    return out


def _job(task):
    directory, out, plan, version = task
    days, observe, mode, scales, threshold, partial, seed = plan
    code = cache_key(directory.name, version, plan)[:20]
    report = out / "jobs" / f"{code}.json"
    paths = [
        out / folder / f"{code}.{ext}"
        for folder, ext in [("predictions", "parquet"), ("trades", "parquet"), ("models", "json")]
    ]
    if report.is_file():
        saved = json.loads(report.read_text())
        if all(
            p.is_file() and sha(p) == fingerprint
            for p, fingerprint in zip(paths, saved["sha256"], strict=True)
        ):
            return saved["results"]

    def mapped(name):
        return np.load(directory / f"{name}.npy", mmap_mode="r")

    started = time.perf_counter()
    c, _ = protocol()
    t = mapped("time")
    y = mapped(threshold + "-y")
    e = mapped(threshold + "-episode")
    r = mapped(threshold + "-end")
    unit = mapped("unit")
    x = np.column_stack([mapped(s + ("-partial" if partial else "")) for s in scales])
    with threadpool_limits(limits=1):
        ix, p, signal, fold_ids, folds = _predict(t, x, y, r, e, plan, c)
    save(
        paths[2],
        {
            "id": code,
            "version": version,
            "configuration": plan,
            "folds": folds,
            "inputs": directory.name,
            "features": FIELDS,
        },
    )
    del x
    published = pd.DataFrame(
        {
            "decision_time": t[ix],
            "fold": fold_ids,
            "train_cutoff": np.array([f["cutoff"] for f in folds])[fold_ids],
            "model_id": code,
            "model_version": version,
            "down": p[:, 0],
            "neutral": p[:, 1],
            "up": p[:, 2],
            "signal": signal,
        }
    )
    if published.decision_time.duplicated().any() or (published.decision_time >= RESERVED).any():
        raise AssertionError("Décisions dupliquées ou réservées")
    table(paths[0], published)
    all_bars = pd.read_parquet(
        directory / "bars.parquet", columns=["time", "open", "high", "low", "close"]
    )
    rows = []
    trades = []
    for period in (2023, 2024):
        start, end = epoch(f"{period}-01-01"), epoch(f"{period + 1}-01-01")
        mask = (t[ix] >= start) & (t[ix] < end)
        valid = ix[mask]
        labels = np.where(r[valid] <= end, y[valid], -1)
        measures = _measure(labels, p[mask], e[valid], signal[mask], (end - start) / DAY)
        # One known context bar on the left and all exit bars strictly inside this year.
        stop = t.searchsorted(end, side="right")
        bars = all_bars.iloc[valid[0] : stop]
        daily_signal = np.zeros(len(bars), np.int8)
        daily_signal[valid - valid[0]] = signal[mask]
        executions = sim.simulate(
            bars,
            daily_signal,
            unit[valid[0] : stop],
            cost=c["primary_cost"],
            target=c["target"],
            stop=c["stop"],
            horizon=c["primary"],
            source=code,
        )
        if len(executions) and (executions.exit_time.max() > end or executions.fill_time.min() <= start):
            raise AssertionError("Exécution hors période")
        executions["period"] = period
        trades.append(executions)
        stats = sim.diagnostics(executions, (end - start) // 60)
        stats.pop("rejections", None)
        stats["n_trades"] = stats.pop("trades")
        rows.append(
            {
                "id": code,
                "period": period,
                "profile": f"{days or 'long'}/{observe}",
                "mode": mode,
                "scales": "+".join(scales),
                "threshold": threshold,
                "partial": partial,
                "seed": seed,
                "n_folds": sum(f["period"] == period for f in folds),
                "net_stress": stats["gross"] - stats["n_trades"] * 0.2,
                **measures,
                **stats,
            }
        )
    table(paths[1], pd.concat(trades, ignore_index=True))
    seconds = time.perf_counter() - started
    save(report, {"results": rows, "sha256": [sha(p) for p in paths], "seconds": seconds})
    print(code, plan, round(seconds, 2), flush=True)
    return rows


def run(root="Data", out="artifacts/long"):
    _c, p = protocol()
    out = Path(out)
    start = time.perf_counter()
    plans = list(jobs(p["seeds"]))
    with _lock(out / "run.lock"):
        directory = prepare_cache(root, out)
        bars = pd.read_parquet(directory / "bars.parquet")
        bars["atr"] = np.load(directory / "unit.npy", mmap_mode="r")
        table(out / "m1.parquet", bars)
        version = cache_key([sha(m.__file__) for m in (sim, validation)] + [sha(__file__)])[:16]
        tasks = [(directory, out, plan, version) for plan in plans]
        workers = min(6, p["workers"] + 2)  # CPU-only budget. At most two numerical threads per worker.
        rows = parallel_map(_job, tasks, workers=workers)
        results = pd.DataFrame([r for pair in rows for r in pair])
        if results.groupby("period").n.nunique().max() != 1:
            raise AssertionError("Cadences non comparables")
        atomic(out / "results.csv", lambda f: results.to_csv(f, index=False))
        summary = {
            "profiles": len(plans),
            "periods": [2023, 2024],
            "seeds": p["seeds"],
            "minutes_per_year": results.groupby("period").n.first().to_dict(),
            "folds": int(results.n_folds.sum()),
            "workers": workers,
            "inputs": directory.name,
            "version": version,
            "seconds": time.perf_counter() - start,
            "eligible": False,
            "test_consumed": False,
        }
        save(out / "summary.json", summary)
    return summary


def reconcile(out="artifacts/long"):
    """Replay frozen signals after an accounting change. Refuse any changed trade."""
    out = Path(out)
    c, _ = protocol()
    changed = {}
    with _lock(out / "run.lock"):
        source = out / "results.csv"
        before = sha(source)
        results = pd.read_csv(source, float_precision="round_trip")
        bars = pd.read_parquet(out / "m1.parquet")
        t = bars.time.to_numpy() + 60
        for code, entries in results.groupby("id"):
            signals = pd.read_parquet(
                out / "predictions" / f"{code}.parquet", columns=["decision_time", "signal"]
            )
            expected = pd.read_parquet(out / "trades" / f"{code}.parquet")
            for i, row in entries.iterrows():
                start, end = epoch(f"{row.period}-01-01"), epoch(f"{row.period + 1}-01-01")
                block = signals.loc[(signals.decision_time >= start) & (signals.decision_time < end)]
                left = t.searchsorted(start)
                right = t.searchsorted(end, side="right")
                frame = bars.iloc[left:right]
                ids = t.searchsorted(block.decision_time)
                np.testing.assert_array_equal(t[ids], block.decision_time)
                signal = np.zeros(len(frame), np.int8)
                signal[ids - left] = block.signal
                observed = sim.simulate(
                    frame,
                    signal,
                    frame.atr,
                    cost=c["primary_cost"],
                    target=c["target"],
                    stop=c["stop"],
                    horizon=c["primary"],
                    source=code,
                )
                previous = (
                    expected.loc[expected.period == row.period]
                    .drop(columns="period")
                    .reset_index(drop=True)
                )
                pd.testing.assert_frame_equal(
                    previous,
                    observed,
                    check_exact=True,
                    check_categorical=False,
                    check_dtype=not previous.empty,
                )
                metrics = sim.diagnostics(observed, (end - start) // 60)
                for k in ("underwater_seconds", "sharpe", "sortino"):
                    new = metrics[k]
                    old = row[k]
                    if (new is None and pd.notna(old)) or (new is not None and new != old):
                        changed[k] = changed.get(k, 0) + 1
                        results.at[i, k] = new
        snapshot = out / "checks" / f"{before}.csv"
        atomic(snapshot, lambda p: p.write_bytes(source.read_bytes()))
        atomic(source, lambda p: results.to_csv(p, index=False))
        status = {
            "before": before,
            "after": sha(source),
            "sim": sha(sim.__file__),
            "verified_rows": len(results),
            "trades_checked": int(results.n_trades.sum()),
            "updated": changed,
        }
        save(out / "reconciliation.json", status)
    return status


if __name__ == "__main__":
    print(run())
