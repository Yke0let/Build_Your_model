"""Rejeu continu de chaque année de développement depuis les modèles de janvier."""

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from detecteur import Detector, read_json
from extension import forecasts

from vol25 import hpc
from vol25.core import RESERVED, array, atomic, epoch, save, sha, table
from vol25.data import features, load_m1
from vol25.economy import matched
from vol25.events import labels
from vol25.pipeline import location
from vol25.preparation import sequences, tabular
from vol25.rules import failures, signals
from vol25.sim import diagnostics, simulate
from vol25.validation import bootstrap, classification, holm

CONFIG = Path("docs/ANNUEL.json")
OPTIONS = {
    "entry_confirmation": {"entry": "confirmation"},
    "entry_pullback": {"entry": "pullback"},
    "entry_invalidation": {"entry": "invalidation"},
    "entry_abstain": {"entry": "abstain"},
    "upper_bound": {"optimistic": True},
    "ratio_10": {"target": 10.0},
    "delayed": {"latency": 3},
}


def bounds(year):
    first, end = [epoch(f"{yr}-01-01") for yr in (year, year + 1)]
    if year not in (2023, 2024) or end > RESERVED:
        raise ValueError("Année hors développement")
    return first, end, (end - first) // 86400


def daily_score(y, p, stamps, start, days):
    ok = y >= 0
    d = (stamps[ok] - start) // 86400
    counts = np.bincount(d, minlength=days)
    if len(counts) != days or not counts.all():
        raise ValueError("Couverture quotidienne incomplète")
    loss = -np.log(p[ok, y[ok]].clip(1e-15, 1))
    return np.bincount(d, weights=loss, minlength=days) / counts


def precision_at_budget(y, prob, dates, start, days, k):
    """Premières k probabilités du jour par sens, sans consulter la résolvabilité."""
    d = (dates - start) // 86400
    if d.min() < 0 or d.max() >= days or np.any(np.diff(d) < 0):
        raise ValueError("Calendrier incohérent")
    parts = np.searchsorted(d, np.arange(days + 1))
    stats = {}
    for label, suffix in [(0, "bas"), (2, "haut")]:
        keys = np.concatenate(
            [a + np.argsort(-prob[a:b, label], kind="stable")[:k] for a, b in itertools.pairwise(parts)]
        )
        obs = y[keys]
        obs = obs[obs >= 0]
        stats["resolus_budget_" + suffix] = len(obs)
        stats["precision_budget_" + suffix] = float((obs == label).mean()) if len(obs) else None
    return stats


def score(job, device):
    torch.set_num_threads(2)
    tic = time.monotonic()
    plan, yr, seed = job["plan"], job["year"], job["seed"]
    start, stop, days = bounds(yr)
    base = location(plan["source"])
    folder = location(plan["id"]) / str(yr) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "complete.json"
    if marker.exists():
        previous = read_json(marker)
        if (
            previous.get("digest") == job["digest"]
            and previous.get("device") == device
            and previous.get("path") == str(folder)
            and "metrics.parquet" in previous.get("files", {})
            and all(
                (folder / f).is_file() and sha(folder / f) == h for f, h in previous["files"].items()
            )
        ):
            return previous
    model = Detector(base, f"{yr}-01-01", seed)
    threshold = read_json(model.path / "thresholds.json")
    records = read_json(base / "frozen.json")["files"]
    frame = load_m1("Data", start - 86400, stop - 60)
    feat = features(frame)
    ix = np.flatnonzero(frame.time.to_numpy() + 60 >= start)
    df = frame.iloc[ix].reset_index(drop=True)
    t = df.time.to_numpy() + 60
    if t.min() < start or t.max() >= stop or np.any(np.diff(t) <= 0):
        raise ValueError("Horodatage invalide")
    unit = feat.M15_atr14.to_numpy()[ix]
    preds = forecasts(
        model, tabular(feat.iloc[ix]), sequences(frame, feat, ix), t, job["batch_size"], device, records
    )
    if len(preds) != plan["methods"] or set(preds) != set(threshold):
        raise ValueError("Prédicteurs manquants")
    names = sorted(preds)
    array(folder / "times.npy", t)
    array(folder / "probabilities.npy", np.stack([preds[n] for n in names]))
    decisions = {}
    for name, p in preds.items():
        decisions[name] = np.where(
            (p[:, [0, 2]].max(1) > threshold[name]) & (unit > 0), np.sign(p[:, 2] - p[:, 0]), 0
        ).astype("int8")
    rule = signals(frame).iloc[ix].reset_index(drop=True)
    decisions.update({"rule_" + n: s.to_numpy() for n, s in rule.items()})
    decisions.update({k: decisions["stacking"] for k in OPTIONS})
    if len(rule.columns) != plan["rules"] or len(OPTIONS) != plan["variants"]:
        raise ValueError("Scénarios incomplets")
    scenarios = sorted(decisions)
    table(folder / "signals.parquet", pd.DataFrame({"decision_time": t, **decisions}))
    save(
        folder / "index.json",
        {
            "methods": names,
            "scenarios": scenarios,
            "seed": seed,
            "year": yr,
            "start": start,
            "stop": stop,
            "days": days,
            "n": len(t),
            "version": model.version,
            "device": device,
        },
    )
    # Les prévisions et signaux sont persistés avant toute lecture des résultats.
    lab = labels(df, unit)
    y = lab.y.fillna(-2).to_numpy(int) + 1
    table(folder / "failures.parquet", failures(rule, lab))
    table(folder / "outcomes.parquet", lab)
    lead = {0: lab.down_minutes.to_numpy(), 2: lab.up_minutes.to_numpy()}
    baseline = daily_score(y, preds["frequency"], t, start, days)
    rows, logs, daily, daily_loss, curves = [], [], [], [], {}
    blocks = len(plan["years"]) * len(plan["seeds"])

    def test(delta, m):
        return bootstrap(delta, plan["block"], seed, plan["bootstrap_reps"], blocks * m)

    for name in scenarios:
        sig = decisions[name]
        metrics = {}
        if name in preds:
            p = preds[name]
            metrics, curves[name] = classification(y, p, lab.episode_id, sig, days, lead)
            metrics.update(precision_at_budget(y, p, t, start, days, plan["budget"]))
            improvement = baseline - daily_score(y, p, t, start, days)
            metrics.update({"loss_" + k: v for k, v in test(improvement, len(names)).items()})
            daily_loss.append(improvement)
        tr = simulate(df, sig, unit, cost=plan["cost"], source=name, **OPTIONS.get(name, {}))
        risk = diagnostics(tr, days * 1440)
        risk.pop("rejections")
        tr.attrs.clear()
        logs.append(tr)
        random = matched(df, tr, unit, seed, cost=plan["cost"]).mean(0)
        if df.time.iloc[0] < start:
            if random[0] != 0:
                raise ValueError("Liquidation avant le début du pli")
            random = random[1:]
        random = np.pad(random, (0, days - len(random)))
        actual = np.bincount(
            (tr.exit_time.to_numpy() - 1 - start) // 86400, weights=tr.net.to_numpy(), minlength=days
        )
        delta = actual - random
        daily.append(delta)
        rows.append(
            dict(
                year=yr,
                seed=seed,
                name=name,
                threshold=threshold.get(name),
                stress_net=risk["gross"] - len(tr) * plan["stress"],
                random_net_day=float(random.mean()),
                **risk,
                **metrics,
                **test(delta, len(scenarios)),
            )
        )
    save(folder / "curves.json", curves)
    table(folder / "metrics.parquet", pd.DataFrame(rows))
    table(folder / "trades.parquet", pd.concat(logs, ignore_index=True))
    array(folder / "paired_daily.npy", np.stack(daily))
    array(folder / "loss_daily.npy", np.stack(daily_loss))
    info = {
        "path": str(folder),
        "seconds": time.monotonic() - tic,
        "digest": job["digest"],
        "device": device,
        "peak_bytes": torch.cuda.max_memory_allocated() if device != "cpu" else 0,
        "files": {f.name: sha(f) for f in folder.iterdir() if f.name != "complete.json"},
    }
    save(folder / "complete.json", info)
    return info


def run():
    plan = read_json(CONFIG)
    root = location(plan["source"])
    dest = location(plan["id"])
    if sha(root / "frozen.json") != plan["manifest"]:
        raise ValueError("Gel modifié")
    for f, h in read_json(root / "frozen.json")["signature"].items():
        if sha(f) != h:
            raise ValueError(f)
    key = hpc.cache_key(
        plan, *[sha(Path(__file__).with_name(n + ".py")) for n in ("annuel", "extension", "detecteur")]
    )
    jobs = [
        {"year": year, "seed": seed, "plan": plan, "digest": key, "batch_size": plan["batch_size"]}
        for year in plan["years"]
        for seed in plan["seeds"]
    ]
    data = hpc.dispatch(
        score,
        jobs,
        devices="auto",
        workers=plan["workers"],
        run_dir=dest / "scheduler",
        timeout_s=plan["max_seconds_per_job"],
    )
    for info in data:
        if not all(sha(Path(info["path"]) / f) == h for f, h in info["files"].items()):
            raise ValueError("Résultats altérés")
    df = pd.concat(
        [pd.read_parquet(Path(info["path"]) / "metrics.parquet") for info in data], ignore_index=True
    )
    df["p_holm"] = holm(df.p)
    keep = df.loss_p.notna()
    df.loc[keep, "loss_holm"] = holm(df.loc[keep, "loss_p"])
    atomic(dest / "results.csv", lambda tmp: df.to_csv(tmp, index=False))
    detail = {
        "digest": key,
        "tasks": data,
        "records": len(df),
        "predictions": int(df.n.sum()),
        "comparisons": int(keep.sum()),
        "min_p": df.p_holm.min(),
        "min_loss_p": df.loss_holm.min(),
        "positive_both": int((df.groupby(["name", "seed"]).net.min() > 0).sum()),
        "stress_positive_both": int((df.groupby(["name", "seed"]).stress_net.min() > 0).sum()),
    }
    save(dest / "summary.json", detail)
    print({k: v for k, v in detail.items() if k != "tasks"})


if __name__ == "__main__":
    run()
