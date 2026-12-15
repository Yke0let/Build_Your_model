"""Restitution du détecteur annuel et diagnostic séparé des risques annoncés."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save, sha, table
from vol25.data import SYMBOL, features, load_m1
from vol25.hpc import parallel_map
from vol25.preparation import tabular

OUT = Path("artifacts/risque_annuel")
BASE = Path("artifacts/recherche-v2")
ANNUAL = Path("artifacts/annuel-v1")
KEYS = [
    f"{d}_{v}"
    for d in ("down", "up")
    for v in ("mfe_atr", "mae_atr", "pullback_atr", "minutes", "correction")
]


def read(p):
    return json.loads(p.read_text())


def forecast(t, unit, probs, model, x, threshold, year, seed, fold, version):
    if (
        len(t) == 0
        or t.min() < fold["cut"]
        or t.max() >= min(epoch(f"{year + 1}-01-01"), RESERVED)
        or np.any(np.diff(t) <= 0)
        or fold["cal_begin"] >= fold["cut"]
    ):
        raise ValueError("Horodatage du détecteur hors période")
    signal = np.where(
        (probs[:, [0, 2]].max(1) > threshold) & (unit > 0), np.sign(probs[:, 2] - probs[:, 0]), 0
    )
    output = pd.DataFrame(
        {
            "symbol": SYMBOL,
            "timeframe": "M1",
            "decision_id": t,
            "decision_time": t,
            "available_at": t,
            "fold": fold["day"],
            "seed": seed,
            "train_cutoff": fold["cut"],
            "base_cutoff": fold["cal_begin"],
            "model_version": version,
            "signal": signal.astype("int8"),
            "down": probs[:, 0],
            "neutral": probs[:, 1],
            "up": probs[:, 2],
            "entropy": -(probs * np.log(probs.clip(1e-12, 1))).sum(1),
            "scale_at_decision": unit,
        }
    )
    values = np.empty((len(t), 20))
    for i in range(0, len(t), 8192):
        trees = np.stack([tree.predict(x[i : i + 8192]) for tree in model.estimators_])
        values[i : i + 8192, :10] = trees.mean(0)
        values[i : i + 8192, 10:] = trees.std(0)
    output[KEYS + [key + "_sd" for key in KEYS]] = values
    return output


def score(result, lab, constant):
    np.testing.assert_array_equal(result.decision_time, lab.decision_time)
    rows = []
    for key, base in zip(KEYS, constant, strict=True):
        direction = key.split("_")[0]
        if key.endswith("_atr"):
            true = lab[key[:-4]] / lab.scale
        elif key.endswith("_correction"):
            true = (lab[direction + "_reason"] == "pullback").astype(float)
        else:
            true = lab[key]
        for scope in ("resolved", "alerts"):
            mask = lab.y.notna() & np.isfinite(true)
            if scope == "alerts":
                mask &= result.signal.eq(1 if direction == "up" else -1)
            obs = true[mask].to_numpy(float)
            pred = result.loc[mask, key].to_numpy()
            error = pred - obs
            sd = result.loc[mask, key + "_sd"].to_numpy()
            diag = {"target": key, "scope": scope, "n": len(obs), "constant": base}
            if len(obs):
                diag.update(
                    predicted=pred.mean(),
                    observed=obs.mean(),
                    bias=error.mean(),
                    mae=np.abs(error).mean(),
                    mse=(error**2).mean(),
                    mse_constant=((base - obs) ** 2).mean(),
                    mean_sd=sd.mean(),
                    within_one_sd=(np.abs(error) <= sd).mean(),
                )
            rows.append(diag)
    return pd.DataFrame(rows)


def worker(job):
    year, seed = job
    if year not in (2023, 2024):
        raise ValueError("Année interdite")
    data = ANNUAL / str(year) / str(seed)
    info = read(data / "complete.json")
    if info not in read(ANNUAL / "summary.json")["tasks"]:
        raise ValueError("Tâche inconnue")
    for f in ("probabilities.npy", "times.npy", "index.json", "signals.parquet", "outcomes.parquet"):
        if sha(data / f) != info["files"][f]:
            raise ValueError(f)
    frozen = read(BASE / "frozen.json")["files"]
    root = BASE / f"{year}-01-01" / str(seed)
    for f in ("risk.joblib", "thresholds.json", "detector.parquet"):
        if sha(root / f) != frozen[str((root / f).relative_to(BASE))]:
            raise ValueError(f)
    fold = read(root.parent / "fold.json")
    start, stop = epoch(f"{year}-01-01"), epoch(f"{year + 1}-01-01")
    meta = read(data / "index.json")
    if start != meta["start"] or stop != meta["stop"] or fold["cut"] != start:
        raise ValueError("Mauvais pli")
    bars = load_m1("Data", start - 86400, stop - 60)
    feat = features(bars).loc[bars.time + 60 >= start]
    t = np.load(data / "times.npy")
    np.testing.assert_array_equal(t, (bars.time + 60).loc[feat.index])
    unit = feat.M15_atr14.to_numpy()
    p = np.load(data / "probabilities.npy", mmap_mode="r")[meta["methods"].index("stacking")]
    model = joblib.load(root / "risk.joblib")
    result = forecast(
        t,
        unit,
        p,
        model,
        tabular(feat),
        read(root / "thresholds.json")["stacking"],
        year,
        seed,
        fold,
        "0.1.0-" + meta["version"],
    )
    ref = pd.read_parquet(root / "detector.parquet")
    np.testing.assert_array_equal(ref.decision_time, result.decision_time.iloc[: len(ref)])
    np.testing.assert_allclose(result[KEYS].iloc[: len(ref)], ref[KEYS], rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(
        result.signal, pd.read_parquet(data / "signals.parquet", columns=["stacking"]).stacking
    )
    folder = OUT / str(year) / str(seed)
    table(folder / "detector.parquet", result)
    # Les sorties de résolution sont consultées après persistance seulement.
    lab = pd.read_parquet(data / "outcomes.parquet")
    constant = np.stack([tree.tree_.value[0, :, 0] for tree in model.estimators_]).mean(0)
    metrics = score(result, lab, constant)
    metrics["year"] = year
    metrics["seed"] = seed
    table(folder / "risk.parquet", metrics)
    return {
        "year": year,
        "seed": seed,
        "path": str(folder),
        "n": len(t),
        "alerts": int((result.signal != 0).sum()),
        "files": {f: sha(folder / f) for f in ("detector.parquet", "risk.parquet")},
    }


def run():
    plan = read(Path("docs/ANNUEL.json"))
    if sha(BASE / "frozen.json") != plan["manifest"]:
        raise ValueError("Identité du gel")
    for f, h in read(BASE / "frozen.json")["signature"].items():
        if sha(f) != h:
            raise ValueError(f)
    jobs = [(year, seed) for year in plan["years"] for seed in plan["seeds"]]
    blocks = parallel_map(worker, jobs, workers=4)
    rows = pd.concat(
        [pd.read_parquet(Path(b["path"]) / "risk.parquet") for b in blocks], ignore_index=True
    )
    atomic(OUT / "results.csv", lambda tmp: rows.to_csv(tmp, index=False))
    save(
        OUT / "summary.json",
        {
            "blocks": blocks,
            "source": sha(ANNUAL / "summary.json"),
            "script": sha(__file__),
            "metrics": sha(OUT / "results.csv"),
        },
    )
    print(len(rows), sum(b["alerts"] for b in blocks))


if __name__ == "__main__":
    run()
