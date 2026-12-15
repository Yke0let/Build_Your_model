"""Frozen-policy 2024 evaluation from chronological 2023 and 2024 OOF inputs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .core import RESERVED, atomic, epoch, protocol, save, sha, table
from .economy import economic
from .events import labels
from .hpc import _lock, cache_key, parallel_map
from .validation import holm


def inputs(folder, seed):
    results = pd.read_csv(folder / "results.csv")
    ids = results.loc[
        (results.profile == "45/5")
        & (results["mode"] == "rolling")
        & ~results.partial
        & (results.scales == "M1+M5+M15+H1+H4")
        & (results.threshold == "atr")
        & (results.seed == seed),
        "id",
    ].unique()
    if len(ids) != 1:
        raise ValueError("Need a unique chronological run")
    code = ids[0]
    model = folder / "models" / f"{code}.json"
    file = folder / "predictions" / f"{code}.parquet"
    report = json.loads((folder / "jobs" / f"{code}.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    info = json.loads(model.read_text())
    if (
        sha(file) != report["sha256"][0]
        or sha(model) != report["sha256"][2]
        or summary["inputs"] != info["inputs"]
        or summary["version"] != info["version"]
    ):
        raise ValueError("Mismatched predictions")
    folds = info["folds"]
    if not all(f["max_label_end"] < f["cutoff"] < f["start"] < f["stop"] <= RESERVED for f in folds):
        raise ValueError("Unresolved supervised labels")
    forecast = pd.read_parquet(file)
    t = forecast.decision_time.to_numpy()
    f = forecast.fold.to_numpy()
    if (
        np.any(np.diff(t) <= 0)
        or t.min() < epoch("2023-01-01")
        or t.max() >= RESERVED
        or np.any(f < 0)
        or np.any(f >= len(folds))
        or np.any(forecast.train_cutoff.to_numpy() != np.array([r["cutoff"] for r in folds])[f])
        or np.any(t < np.array([r["start"] for r in folds])[f])
        or np.any(t >= np.array([r["stop"] for r in folds])[f])
    ):
        raise ValueError("Historical chronology error")
    data = pd.read_parquet(folder / "m1.parquet")
    data = data[(data.time + 60 >= epoch("2023-01-01")) & (data.time + 60 < RESERVED)].reset_index(
        drop=True
    )
    if not np.array_equal(t, data.time.to_numpy() + 60):
        raise ValueError("Minute coverage differs")
    return code, data, forecast


def _study(task):
    from .rl import experiment

    folder, base, seed, steps = task
    then = perf_counter()
    code, data, p = inputs(folder, seed)
    cut = epoch("2024-01-01")
    n = int((p.decision_time < cut).sum())
    sources = [
        Path(__file__).with_name(f"{name}.py")
        for name in ("sim", "events", "rl", "rl_study", "validation", "economy")
    ]
    stamp = cache_key(
        code,
        seed,
        steps,
        [sha(f) for f in sources],
        sha(folder / "m1.parquet"),
        sha(folder / "predictions" / f"{code}.parquet"),
    )
    out = base / str(seed) / stamp[:16]
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "done.json"
    if complete.exists():
        entry = json.loads(complete.read_text())
        if (
            entry["stamp"] == stamp
            and all(sha(out / k) == v for k, v in entry["files"].items() if (out / k).exists())
            and all((out / k).exists() for k in entry["files"])
        ):
            return entry["results"]
    print(f"seed={seed}, id={code}, train={n}, score={len(p) - n}, out={out}", flush=True)
    preds = p[["down", "neutral", "up"]].to_numpy()
    u = data.atr.to_numpy()
    sig = experiment(data, preds, u, n, out, seed, steps)
    bars = data.iloc[n:].reset_index(drop=True)
    p = p.iloc[n:].reset_index(drop=True)
    table(
        out / "signals.parquet",
        pd.concat([p[["decision_time", "fold", "model_id", "train_cutoff"]], pd.DataFrame(sig)], axis=1),
    )
    targets = labels(bars, u[n:])
    reports = []
    paths = []
    for name, signals in sig.items():
        trades, d = economic(bars, signals, u[n:], seed, name)
        valid = targets.y.notna().to_numpy()
        y = targets.y.to_numpy()
        alerts = signals != 0
        selected = valid & alerts
        correct = selected & (y == signals)
        ep = targets.episode_id.to_numpy()
        all_hits = valid & (ep >= 0)
        covered = np.unique(ep[correct]).size
        known = np.unique(ep[all_hits]).size
        expected = np.where(signals > 0, p.up.to_numpy(), p.down.to_numpy())
        d.update(
            model=name,
            seed=seed,
            source=code,
            rl_cutoff=cut,
            historical_year=2024,
            train_minutes=n,
            evaluation_minutes=len(bars),
            diagnostic="oracle" in name,
            alerts=int(alerts.sum()),
            expected=float(expected[selected].mean()) if selected.any() else None,
            observed=float(correct.sum() / selected.sum()) if selected.any() else None,
            missed_episodes=int(known - covered),
            known_episodes=int(known),
            stress_02=float(d["gross"] - 0.2 * len(trades)),
        )
        trades.attrs.clear()
        paths.append(trades)
        reports.append(d)
    table(out / "transactions.parquet", pd.concat(paths, ignore_index=True))
    files = {str(f.relative_to(out)): sha(f) for f in out.rglob("*") if f.is_file() and f != complete}
    save(
        complete, {"results": reports, "files": files, "stamp": stamp, "elapsed": perf_counter() - then}
    )
    print(f"Terminé {seed} en {perf_counter() - then:.2f}s", flush=True)
    return reports


def run(root="artifacts/long", output="artifacts/rl_long", steps=8192):
    folder, base = Path(root), Path(output)
    _, profile = protocol()
    if not 64 <= steps <= 16384:
        raise ValueError("Invalid policy budget")
    with _lock(base / "rl.lock"):
        save(
            base / "run.json",
            {"pid": os.getpid(), "seeds": profile["seeds"], "steps": steps, "reserved": RESERVED},
        )
        parts = parallel_map(
            _study, [(folder, base, seed, steps) for seed in profile["seeds"]], workers=2
        )
        results = pd.DataFrame([row for seed in parts for row in seed])
        results["p_holm"] = holm(results.paired_p.to_numpy())
        atomic(base / "results.csv", lambda f: results.to_csv(f, index=False))
        return len(results)


if __name__ == "__main__":
    print(run())
