"""Contrat du petit pli V2.1 et témoins appariés de représentation."""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from V25_LAB_16000.vol25_v21 import fold
from vol25.core import RESERVED, array, atomic, epoch, save
from vol25.data import features
from vol25.hpc import parallel_map
from vol25.preparation import sequences

from .passage import candidates, plan, prices


def archive(path, values):
    def write(p):
        with p.open("wb") as f:
            np.savez_compressed(f, **values)

    atomic(path, write)


def sample(root, profile):
    out = root / "reference"
    y = plan()[profile]["folds"][0]
    bars = pd.read_parquet(root / "bars.parquet")
    t, (o, h, l, _) = prices(bars)
    idx = candidates(t)
    cutoff = epoch(f"{y}-01-01")
    # Fixed 6 h schedule, never conditioned on an outcome.
    idx = idx[(t[idx] + 60) % 21600 == 0]
    end = min(RESERVED, cutoff + 120 * 86400)
    idx = idx[t[idx] + 120 < end]
    decision = t[idx] // 60 + 1
    groups = decision // (2 * 1440)
    x = np.load(root / "native" / "descriptors.npy", mmap_mode="r")[idx, :85]
    for side, d in [("down", -1), ("up", 1)]:
        data = {
            "unit": "price_units",
            "steps_per_unit": 100,
            "horizon": 20160,
            "cutoff": cutoff // 60,
            "entry_index": idx + 2,
            "entry_price": o[idx + 2],
            "decision": decision,
            "available": decision,
            "groups": groups,
            "X": x,
            "side": d,
            "minutes": t // 60,
            "high": h,
            "low": l,
        }
        archive(out / f"{side}.npz", data)
        result, pred = fold.evaluate(data, k=8, seed=42)
        a, b, _ = fold.label_fold(data)
        ref = pd.read_parquet(root / "labels" / f"{side}.parquet", columns=["status", "duration"]).iloc[
            idx
        ]
        np.testing.assert_array_equal(a, ref.duration)
        np.testing.assert_array_equal(b, ref.status)
        result["parity_rows"] = len(a)
        save(out / f"{side}.json", result)
        archive(out / f"{side}_pred.npz", pred)


def representation(args):
    root, yr, seeds = args
    bars = pd.read_parquet(root / "bars.parquet")
    # Only five scale histories are needed here, exactly as for the V1 control.
    f = features(bars)
    source = root / "neural" / "inputs" / str(yr)
    pack = np.load(source / "pack.npz")
    indices = np.r_[pack["train_i"], pack["valid_i"], pack["query_i"]]
    old = sequences(bars, f, indices)
    new = np.load(source / "x.npy", mmap_mode="r")
    n = len(pack["train_i"])
    start = n + len(pack["valid_i"])
    metrics = {}
    for seed in seeds:
        folder = root / "witness" / str(yr) / str(seed)
        for method, design in (("v1_32", old), ("native_32", new)):
            forecasts = []
            for side in range(2):
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.01, random_state=seed, max_iter=350)
                )
                model.fit(
                    design[:n].reshape(n, -1),
                    pack["y"][:, side],
                    logisticregression__sample_weight=pack["weights"][:, side],
                )
                file = folder / "weights" / f"{method}-{side}.joblib"
                atomic(file, lambda tmp, model=model: joblib.dump(model, tmp))
                values = design[start:].reshape(len(design) - start, -1)
                p = joblib.load(file).predict_proba(values)[:, 1]
                forecasts.append(p[pack["broadcast"]])
            array(folder / f"{method}.npy", np.column_stack(forecasts))
            metrics[method] = {"shape": list(design.shape), "training": n, "features": 1120}
        save(folder / "weights" / "details.json", metrics)


def witness(root, profile):
    c = plan()[profile]
    parallel_map(
        representation, [(root, yr, c["seeds"]) for yr in c["folds"]], workers=min(len(c["folds"]), 2)
    )
