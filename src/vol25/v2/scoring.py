"""Ajustement par sens et horodatage des décisions. Les cibles de test restent fermées."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from vol25.core import RESERVED, array, save, table
from vol25.hpc import parallel_map
from vol25.rules import signals

from .passage import plan

MEMBERS = (
    "logit",
    "lightgbm",
    "hazard",
    "lstm",
    "tcn",
    "siamese",
    "cross",
    "patchtst",
    "mamba",
    "ts2vec",
)
NEIGHBORS = ("knn", "siamese_neighbors", "triplet_neighbors", "supcon_neighbors", "ts2vec_neighbors")


def calibrate(raw, j, y):
    z = logit(raw.clip(1e-6, 1 - 1e-6))
    valid = np.isin(y, [0, 1, 2])
    keep = np.flatnonzero(valid)[::60]
    outcomes = y[keep] == 1
    info = {"n": len(keep), "positives": int(outcomes.sum())}
    if len(np.unique(outcomes)) < 2:
        return raw, info | {"fallback": "classe unique ou vide"}
    model = LogisticRegression(C=0.05, max_iter=200).fit(z[j[keep], None], outcomes)
    intercept = float(model.intercept_[0])
    slope = float(model.coef_[0, 0])
    return expit(intercept + slope * z), info | {"intercept": intercept, "slope": slope}


def decide(values, threshold):
    active = values > threshold
    conflict = active.all(axis=1)
    choice = active[:, 1].astype(np.int8) - active[:, 0].astype(np.int8)
    choice[conflict] = np.sign(values[conflict, 1] - values[conflict, 0]).astype(np.int8)
    return choice


def history_signal(t, p, q):
    # At a gap, skip the stale part of the window by rolling on UTC time.
    f = pd.DataFrame(p, index=pd.to_datetime(t, unit="s", utc=True))
    thresholds = f.rolling("7D", closed="left", min_periods=1440).quantile(q).to_numpy()
    return decide(p, thresholds)


def record(indices, t, p, s, threshold=None):
    cols = {"i": indices, "decision_time": t, "down": p[:, 0], "up": p[:, 1], "signal": s}
    if threshold is not None:
        cols.update(available_at=t, threshold_down=threshold[0], threshold_up=threshold[1])
    return pd.DataFrame(cols)


def worker(args):
    root, year, seed = args
    inputs = np.load(root / "splits" / f"{year}.npz")
    cal, tune, test, infer = (inputs[k] for k in ("cal", "tune", "test", "infer"))
    j, k, eval_i = [np.searchsorted(infer, ix) for ix in (cal, tune, test)]
    cutoff = int(pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp())
    bars = pd.read_parquet(root / "bars.parquet")
    t = bars.time.to_numpy() + 60
    if not (t[cal[-1]] < t[tune[0]] <= t[tune[-1]] < cutoff <= t[test[0]] <= t[test[-1]] < RESERVED):
        raise ValueError("Fuite chronologique")
    ys = []
    for side in ("down", "up"):
        frame = pd.read_parquet(
            root / "labels" / f"{side}.parquet",
            columns=["decision_time", "status", "label_end"],
            filters=[("decision_time", "<", int(t[tune[0]]))],
        ).iloc[cal]
        if not (frame.label_end < t[tune[0]]).all() or not np.array_equal(frame.decision_time, t[cal]):
            raise ValueError("Issue de calibration inconnue")
        ys.append(frame.status.to_numpy())
    suffix = Path(str(year)) / str(seed)
    out = root / "scores" / suffix
    methods = {}
    details = {}
    q = plan()["alert_quantile"]
    raw_sum = np.zeros((len(infer), 2))
    for cat in ("tab", "neural", "witness"):
        for path in sorted((root / cat / suffix).glob("*.npy")):
            key = path.stem
            raw = np.load(path).astype(float)
            if (
                key in methods
                or raw.shape != (len(infer), 2)
                or not np.isfinite(raw).all()
                or raw.min() < -1e-5
                or raw.max() > 1.00001
            ):
                raise ValueError(str(path))
            raw = np.clip(raw, 0.0, 1.0)
            if key in MEMBERS:
                raw_sum += raw
            if key == "frequency":
                methods[key] = raw
                continue
            pred = np.empty_like(raw)
            details[key] = {}
            for d, side in enumerate(("down", "up")):
                pred[:, d], details[key][side] = calibrate(raw[:, d], j, ys[d])
            methods[key] = pred
    methods["consensus"] = sum(methods[key] for key in MEMBERS) / len(MEMBERS)
    methods["with_neighbors"] = sum(methods[key] for key in MEMBERS + NEIGHBORS) / (
        len(MEMBERS) + len(NEIGHBORS)
    )
    methods["uncalibrated"] = raw_sum / len(MEMBERS)
    methods["common_threshold"] = methods["consensus"]
    sigs = {}
    levels = {}
    for name, p in methods.items():
        th = np.quantile(p[k], q, axis=0)
        if name == "common_threshold":
            th[:] = np.quantile(p[k].max(1), q)
        levels[name] = th.tolist()
        sigs[name] = decide(p[eval_i], th)
        array(out / "probabilities" / f"{name}.npy", p[eval_i].astype("float32"))
    for name, column in signals(bars).items():
        sigs["rule_" + name] = column.to_numpy(np.int8)[test]
    sigs["abstain"] = np.zeros(len(test), np.int8)
    table(out / "signals.parquet", pd.DataFrame(sigs))
    test_time = t[test]
    p = methods["consensus"]
    table(
        out / "decisions.parquet",
        record(test, test_time, p[eval_i], sigs["consensus"], levels["consensus"]),
    )
    table(out / "history.parquet", record(tune, t[tune], p[k], history_signal(t[tune], p[k], q)))
    save(out / "calibration.json", details)
    save(out / "thresholds.json", levels)
    summary = {
        "year": year,
        "seed": seed,
        "cut": cutoff,
        "decisions": len(test),
        "methods": list(sigs),
        "members": MEMBERS,
        "neighbors": NEIGHBORS,
        "thresholds_start": int(t[tune[0]]),
        "first": int(test_time[0]),
        "last": int(test_time[-1]),
        "alerts": int((sigs["consensus"] != 0).sum()),
    }
    save(out / "index.json", summary)
    return summary


def run(root, profile):
    cfg = plan()[profile]
    results = parallel_map(worker, [(root, y, s) for y in cfg["folds"] for s in cfg["seeds"]], workers=4)
    save(root / "scores" / "summary.json", results)
