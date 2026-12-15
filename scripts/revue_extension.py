"""Relecture CPU du registre à 90 jours, sans appel aux routines de simulation ou de validation."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa

from vol25.data import load_m1
from vol25.events import labels

ROOT = Path("artifacts/extension-90-v1")
SRC = Path("artifacts/recherche-v2")
OUT = Path("artifacts/final_review")
DAY = 86400
DAYS = 90
TESTS = 244
ALPHA = 0.05
EPS = 1e-8
pa.set_cpu_count(2)
pa.set_io_thread_count(2)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(y, m, d):
    return int(pd.Timestamp(year=y, month=m, day=d, tz="UTC").timestamp())


def check_files():
    plan = read(Path("docs/EXTENSION.json"))
    record = read(ROOT / "summary.json")
    names = [Path("scripts/extension.py"), Path("scripts/detecteur.py")]
    key = json.dumps([plan, *map(sha, names)], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(key.encode()).hexdigest() == record["digest"]
    assert sha(SRC / "frozen.json") == plan["manifest"]
    frozen = read(SRC / "frozen.json")
    assert not frozen["eligible"] and not frozen["consumed"]
    for file, digest in frozen["signature"].items():
        assert sha(Path(file)) == digest
    for file, digest in frozen["files"].items():
        assert sha(SRC / file) == digest
    assert len(record["tasks"]) == 4
    assert {r["path"] for r in record["tasks"]} == {
        str(ROOT / str(y) / str(seed)) for y in [2023, 2024] for seed in [42, 137]
    }
    for r in record["tasks"]:
        folder = Path(r["path"])
        assert read(folder / "complete.json") == r
        assert len(r["files"]) == 6
        for file, digest in r["files"].items():
            assert sha(folder / file) == digest
    journal = [json.loads(row) for row in (ROOT / "scheduler/journal.jsonl").read_text().splitlines()]
    finished = [i for i in journal if i["status"] == "completed"]
    assert len(finished) == len({i["card"] for i in finished}) == 4
    assert sorted(i["job"] for i in finished) == list(range(4))
    return {
        "digest": record["digest"],
        "manifest": plan["manifest"],
        "inputs": len(frozen["signature"]),
        "source_files": len(frozen["files"]),
        "files": 24,
        "cards": 4,
        "results_csv": sha(ROOT / "results.csv"),
    }


def data(year):
    start = stamp(year, 1, 6)
    stop = start + DAYS * DAY
    assert stop < stamp(2025, 1, 1)
    assert stop == stamp(year, 4, 6 if year == 2023 else 5)
    f = load_m1("Data", start - DAY, stop - 60)
    # Agrégation indépendante des quarts d'heure. L'ATR repart de zéro après chaque trou.
    group = f.time.diff().ne(60).cumsum()
    q = f.groupby([group.rename("run"), (f.time // 900).rename("bucket")], sort=False)
    bars = q.agg(high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("time", "size"))
    bars = bars[bars.n == 15].reset_index()
    previous = bars.groupby("run").close.shift()
    tr = pd.concat(
        [bars.high - bars.low, (bars.high - previous).abs(), (bars.low - previous).abs()], axis=1
    ).max(axis=1)
    atr = tr.groupby(bars.run).rolling(14).mean().reset_index(level=0, drop=True)
    close_end = (bars.bucket + 1) * 900
    f["atr"] = pd.Series((f.time + 60).map(dict(zip(close_end, atr)))).groupby(group).ffill()
    f = f.loc[f.time >= start - 60].reset_index(drop=True)
    assert f.time.iloc[0] == start - 60 and f.time.iloc[-1] == stop - 120
    lab = labels(f, f.atr.to_numpy())
    assert lab.label_end.dropna().max() < stop
    # L'oracle lent reconstruit les deux ordres de franchissement sur des sous-fenêtres.
    for offset in [0, 36000, 100000, len(f) - 512]:
        subset = f.iloc[offset : offset + 512]
        oracle = labels(subset, subset.atr.to_numpy(), reference=True)
        ix = oracle.index[:-61]
        np.testing.assert_equal(oracle.y.loc[ix].values, lab.y.loc[ix].values)
    return f, lab, start, stop


def replay(f, sig, tr):
    # Réévaluation indépendante des alertes, de l'ordre d'entrée et des deux barrières.
    t, o, h, l, c, u = (f[k].to_numpy() for k in ("time", "open", "high", "low", "close", "atr"))
    actual = []
    last = -1
    for i in np.flatnonzero(sig):
        k = i + 2
        if i <= last or k >= len(f) or t[k] != t[i] + 120:
            continue
        d = sig[i]
        take = o[k] + d * 2 * u[i]
        stop = o[k] - d * u[i]
        for j in range(k, min(len(f), k + 60)):
            if t[j] != t[k] + (j - k) * 60:
                break
            last = j
            price = c[j]
            if d * (o[j] - stop) <= 0 or d * (o[j] - take) >= 0:
                price = o[j]
                break
            if (d > 0 and l[j] <= stop) or (d < 0 and h[j] >= stop):
                price = stop
                break
            if (d > 0 and h[j] >= take) or (d < 0 and l[j] <= take):
                price = take
                break
        actual.append(
            (
                t[i] + 60,
                t[k],
                t[last] + 60,
                d,
                last - k + 1,
                o[k],
                price,
                u[i],
                d * (price - o[k]) / u[i],
            )
        )
    cols = [
        "decision_time",
        "fill_time",
        "exit_time",
        "side",
        "bars",
        "entry_price",
        "exit_price",
        "scale",
        "gross",
    ]
    np.testing.assert_allclose(
        np.asarray(actual).reshape(-1, len(cols)), tr[cols].to_numpy(), rtol=0, atol=EPS
    )
    assert (tr["size"] == 1).all() and (tr.scenario_cost == 0.1).all()
    np.testing.assert_allclose(tr.net, tr.gross - 0.1, rtol=0, atol=EPS)


def matched(f, tr, seed, start, reps=32):
    if tr.empty:
        return np.zeros((reps, DAYS)), 0
    t, u, o, c = (f[k].to_numpy() for k in ("time", "atr", "open", "close"))
    length = tr.bars.to_numpy(int)
    fills = t.searchsorted(tr.fill_time.to_numpy())
    limits = [2]
    for i in range(1, len(fills)):
        limits.append((fills[i - 1] + length[i - 1] + fills[i]) // 2)
    lower = np.array(limits)
    upper = np.array(limits[1:] + [len(t)]) - length + 1
    rng = np.random.default_rng(seed)
    trial = rng.integers(lower, upper, size=(reps, len(fills)))
    fallback = 0
    for j in range(9):
        exit_index = trial + length - 1
        bad = (t[exit_index] - t[trial - 2] != (length + 1) * 60) | ~(u[trial - 2] > 0)
        if not bad.any():
            break
        if j == 8:
            fallback = int(bad.sum())
            trial[bad] = np.broadcast_to(fills, trial.shape)[bad]
        else:
            trial[bad] = rng.integers(lower, upper, size=trial.shape)[bad]
    at = trial + length - 1
    assert (at[:, :-1] < trial[:, 1:]).all()
    assert (t[at] - t[trial - 2] == (length + 1) * 60).all() and (u[trial - 2] > 0).all()
    net = (c[at] - o[trial]) * tr.side.to_numpy() / u[trial - 2] - 0.1
    day = (t[at] - start) // DAY
    assert day.min() >= 0 and day.max() < DAYS
    flat = day + DAYS * np.arange(reps)[:, None]
    return np.bincount(flat.ravel(), weights=net.ravel(), minlength=DAYS * reps).reshape(
        reps, DAYS
    ), fallback


def boot(series, seed, block=7, reps=20000):
    # Somme explicite des fenêtres circulaires, indépendante des cumuls de production.
    windows = series[(np.arange(DAYS)[:, None] + np.arange(block)) % DAYS]
    q, r = divmod(DAYS, block)
    full = windows.sum(axis=1)
    tail = windows[:, :r].sum(axis=1)
    rng = np.random.default_rng(seed)
    values = np.empty(reps)
    for i in range(0, reps, 20000):
        a = values[i : i + 20000]
        starts = rng.integers(DAYS, size=(len(a), q + bool(r)))
        a[:] = full[starts[:, :q]].sum(axis=1)
        if r:
            a += tail[starts[:, -1]]
        a /= DAYS
    mean = series.mean()
    lo, hi, low = np.quantile(values, [0.025, 0.975, ALPHA / TESTS])
    p = (1 + int((values >= 2 * mean).sum())) / (reps + 1)
    return {"mean": mean, "lo": lo, "hi": hi, "lower_simultaneous": low, "p": p}


def predictive(lab, p, sig):
    y = lab.y.fillna(-2).to_numpy(int) + 1
    ep = lab.episode_id.to_numpy()
    valid = y >= 0
    scores = p[valid] / p[valid].sum(axis=1, keepdims=True)
    truth = y[valid]
    actual = scores[np.arange(len(truth)), truth]
    out = {
        "n": len(y),
        "resolu": int(valid.sum()),
        "couverture": valid.mean(),
        "alertes": int((sig != 0).sum()),
        "logloss": -np.log(actual.clip(min=np.finfo(float).eps)).mean(),
        "brier": (1 - 2 * actual + (scores**2).sum(axis=1)).mean(),
    }
    for cls, suffix, col in [(0, "bas", "down_minutes"), (2, "haut", "up_minutes")]:
        # Précision moyenne par niveau de score distinct, avec gestion explicite des ex aequo.
        pos = truth == cls
        rank = np.argsort(-scores[:, cls], kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(scores[rank, cls])), len(rank) - 1]
        tp = pos[rank].cumsum()[ends]
        ap = np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / pos.sum()
        mask = sig[valid] == cls - 1
        ids = ep[valid][pos]
        hits = valid & (y == cls) & (sig == cls - 1)
        first = np.flatnonzero(hits)[np.unique(ep[hits], return_index=True)[1]]
        budget = np.argsort(-p[:, cls], kind="stable")[:630]
        known = budget[valid[budget]]
        values = {
            "prevalence": pos.mean(),
            "episodes": len(set(ids)),
            "rappel_episode": len(first) / len(set(ids)),
            "fp_jour": ((~pos) & mask).sum() / DAYS,
            "precision": pos[mask].mean() if mask.any() else np.nan,
            "pr_auc": ap,
            "avance_min": np.median(lab[col].to_numpy()[first]) if len(first) else np.nan,
            "precision_budget": (y[known] == cls).mean() if len(known) else np.nan,
            "resolus_budget": len(known),
        }
        out.update({k + "_" + suffix: v for k, v in values.items()})
    return out


def economic(tr, actual):
    pnl = tr.net.to_numpy()
    up = pnl[pnl > 0]
    down = -pnl[pnl < 0]
    equity = np.r_[0, pnl.cumsum()]
    peak = np.maximum.accumulate(equity)
    seconds = 0
    if len(tr):
        now = tr.fill_time.iloc[0]
        for i, end in enumerate(tr.exit_time, 1):
            if equity[i] < peak[i] or equity[i - 1] < peak[i - 1]:
                seconds = max(seconds, end - now)
            if equity[i] >= peak[i]:
                now = end
    vol = actual.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(actual, 0) ** 2))
    return {
        "trades": len(tr),
        "gross": tr.gross.sum(),
        "net": pnl.sum(),
        "stress_net": pnl.sum() - 0.1 * len(pnl),
        "net_per_day": pnl.sum() / DAYS,
        "expectancy": pnl.mean() if len(pnl) else np.nan,
        "profit_factor": up.sum() / down.sum() if len(down) else np.nan,
        "realized_ratio": up.mean() / down.mean() if len(up) * len(down) else np.nan,
        "exposure": tr.bars.sum() / (DAYS * 1440),
        "turnover": 2 * len(pnl),
        "max_drawdown": max(peak - equity),
        "underwater_seconds": seconds,
        "tail_01": np.quantile(pnl, 0.01) if len(pnl) else np.nan,
        "sharpe": actual.mean() / vol * np.sqrt(365) if vol else np.nan,
        "sortino": actual.mean() / downside * np.sqrt(365) if downside else np.nan,
        "ambiguous": tr.ambiguous.sum(),
        "ticks": tr.resolved_by_ticks.sum(),
    }


def process(year, seed, f, lab, start, stop, comparisons, sensitivity):
    folder = ROOT / str(year) / str(seed)
    source = SRC / f"{year}-01-01" / str(seed)
    threshold = read(source / "thresholds.json")
    model = joblib.load(source / "consensus.joblib")
    index = read(folder / "index.json")
    methods = index["methods"]
    assert index["seed"] == seed and index["fold"] == f"{year}-01-01"
    assert index["model_version"] == read(SRC / "state.json")["version"]
    assert index["train_cutoff"] == stamp(year, 1, 1) < start
    assert index["start"] == start and index["stop"] == stop and index["n"] == len(f)
    assert methods == sorted(threshold) and len(methods) == 61
    times = np.load(folder / "times.npy")
    np.testing.assert_array_equal(times, f.time + 60)
    probabilities = np.load(folder / "probabilities.npy", mmap_mode="r")
    assert probabilities.shape == (61, len(f), 3)
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=2), 1, rtol=0, atol=EPS)
    # Les quatre combinaisons sont recalculées à partir des méthodes de base et du gel.
    cols = [methods.index(k) for k in model["methods"]]
    assert len(cols) == 35
    for k in range(0, len(f), 5000):
        batch = slice(k, k + 5000)
        base = probabilities[cols, batch, :].transpose(1, 0, 2)
        for key, z in [
            ("mean", base.mean(1)),
            ("weighted_mean", np.einsum("ijk,j->ik", base, model["weights"])),
            ("vote", (np.eye(3)[base.argmax(2)].sum(axis=1) + 1) / 38),
            ("stacking", model["meta"].predict_proba(base.reshape(len(base), -1))),
        ]:
            np.testing.assert_allclose(probabilities[methods.index(key), batch], z, rtol=0, atol=EPS)
    trades = pd.read_parquet(folder / "trades.parquet")
    metrics = pd.read_parquet(folder / "metrics.parquet")
    assert metrics.name.tolist() == methods and set(trades.source) <= set(methods)
    assert (metrics.year == year).all() and (metrics.seed == seed).all()
    paired = np.load(folder / "paired_daily.npy")
    assert paired.shape == (61, 90)
    fallback = 0
    details = {}
    for i, name in enumerate(methods):
        p = probabilities[i]
        sig = np.sign(p[:, 2] - p[:, 0]).astype(int)
        sig[(np.maximum(p[:, 0], p[:, 2]) <= threshold[name]) | ~(f.atr.to_numpy() > 0)] = 0
        tr = trades[trades.source == name]
        replay(f, sig, tr)
        actual = np.bincount(
            (tr.exit_time.to_numpy() - 1 - start) // DAY, weights=tr.net.to_numpy(), minlength=DAYS
        )
        schedules, count = matched(f, tr, seed, start)
        fallback += count
        diff = actual - schedules.mean(0)
        np.testing.assert_allclose(diff, paired[i], rtol=0, atol=EPS)
        result = dict(
            threshold=threshold[name],
            random_net_day=schedules.mean(),
            **predictive(lab, p, sig),
            **economic(tr, actual),
            **boot(diff, seed),
        )
        assert set(result) == set(metrics) - {"year", "name", "seed"}
        row = metrics.iloc[i]
        err = {
            key: abs(value - row[key]) if pd.notna(value) or pd.notna(row[key]) else 0.0
            for key, value in result.items()
        }
        err["calendar"] = abs(diff - paired[i]).max()
        failures = {key: (result.get(key), row.get(key)) for key, e in err.items() if not e <= EPS}
        if failures:
            print("Divergence", year, seed, name, failures, flush=True)
        comparisons.append(dict(year=year, seed=seed, name=name, **err))
        if name in {"cross_no_H4", "transformer", "siamese", "bert", "stacking"}:
            details[name] = {
                "net_by_side": tr.groupby("side").net.sum().to_dict(),
                "trades_by_side": tr.groupby("side").size().to_dict(),
                "net_by_30_days": actual.reshape(3, 30).sum(1).tolist(),
                "stress_net": result["stress_net"],
                "net": result["net"],
                "mean": result["mean"],
            }
        if year == 2023 and seed == 42 and name in ["cross_no_H4", "transformer"]:
            many, _ = matched(f, tr, 20261215, start, 2048)
            for size, sample in [(32, schedules), (2048, many)]:
                for block in [3, 7, 14]:
                    stats = boot(actual - sample.mean(0), seed, block, 1000000)
                    sensitivity.append(
                        dict(
                            name=name,
                            calendars=size,
                            block=block,
                            reps=1000000,
                            bonferroni=min(1, TESTS * stats["p"]),
                            **stats,
                        )
                    )
    print(year, seed, len(f), len(trades), "replis", fallback, flush=True)
    return metrics, {
        "year": year,
        "seed": seed,
        "rows": len(f),
        "resolved": int(lab.y.notna().sum()),
        "missing": DAYS * 1440 - len(f),
        "trades": len(trades),
        "fallback": fallback,
        "status": lab.status.value_counts().to_dict(),
        "details": details,
        "max_label_end": int(lab.label_end.max()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = check_files()
    print("Empreintes vérifiées", summary, flush=True)
    comparisons = []
    sensitivity = []
    blocks = []
    tables = []
    for year in [2023, 2024]:
        f, lab, start, stop = data(year)
        for seed in [42, 137]:
            table, info = process(year, seed, f, lab, start, stop, comparisons, sensitivity)
            tables.append(table)
            blocks.append(info)
    keys = ["year", "seed", "name"]
    scores = pd.concat(tables, ignore_index=True).sort_values(keys).reset_index(drop=True)
    assert len(scores) == TESTS and not scores.duplicated(keys).any()
    # Holm sur l'ensemble des comparaisons, y compris l'abstention.
    sorted_p = scores.p.sort_values()
    scores["p_holm"] = (sorted_p * np.arange(TESTS, 0, -1)).cummax().clip(upper=1)
    published = pd.read_csv(ROOT / "results.csv").sort_values(keys).reset_index(drop=True)
    assert set(scores) == set(published)
    pd.testing.assert_frame_equal(scores, published[scores.columns], check_dtype=False, atol=EPS, rtol=0)
    empirical = read(ROOT / "summary.json")
    positive = scores.groupby(["name", "seed"])[["net", "stress_net"]].min()
    win = positive.index[positive.net > 0].tolist()
    stress = positive.index[positive.stress_net > 0].tolist()
    assert empirical["comparisons"] == TESTS and empirical["min_holm"] == scores.p_holm.min()
    assert empirical["positive_both"] == len(win) and empirical["stress_positive_both"] == len(stress)
    errors = pd.DataFrame(comparisons)
    errors.to_csv(OUT / "extension_errors.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT / "extension_sensitivity.csv", index=False)
    max_err = errors.drop(columns=keys).max().to_dict()
    summary.update(
        blocks=blocks,
        errors=max_err,
        tests=TESTS,
        signals=int(scores.alertes.sum()),
        triplets=int(scores.n.sum()),
        trades=int(scores.trades.sum()),
        positive=int((scores.net > 0).sum()),
        stress_positive=int((scores.stress_net > 0).sum()),
        unadjusted=int((scores.p < ALPHA).sum()),
        abstentions=int((scores.trades == 0).sum()),
        empty_budget=int((scores[["resolus_budget_bas", "resolus_budget_haut"]] == 0).sum().sum()),
        positive_both=win,
        stress_positive_both=stress,
        significant=scores.loc[scores.p_holm < ALPHA, keys].to_dict(orient="records"),
        lower_positive=scores.loc[scores.lower_simultaneous > 0, keys].to_dict(orient="records"),
        min_holm=scores.p_holm.min(),
    )
    (OUT / "extension.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    assert errors.drop(columns=keys).notna().all().all() and max(max_err.values()) <= EPS
    print("Revue achevée", summary["tests"], summary["trades"], max(max_err.values()), flush=True)


if __name__ == "__main__":
    main()
