"""Plis imbriqués, sans identifiants de test dans les sélections de construction."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save

from .passage import groups, plan

DAY = 86400


def split(t, labels, year, stop, cfg):
    start = epoch(f"{year}-01-01")
    if stop > RESERVED or start >= stop or np.any(np.diff(t) <= 0):
        raise ValueError("Calendrier interdit")
    gap = cfg["embargo_minutes"] * 60
    if gap < (max(cfg["horizons"]) + cfg["latency_minutes"]) * 60:
        raise ValueError("Marge insuffisante")
    tune = start - 30 * DAY
    cal = start - cfg["calibration_days"] * DAY
    val = cal - gap - 60 * DAY
    result = {}
    notes = {}
    for name, left, right in [("train", 0, val), ("valid", val, cal), ("cal", cal, tune)]:
        mask = (t >= left) & (t < right - gap)
        n = int(mask.sum())
        for lab in labels:
            end = lab.label_end28.to_numpy()
            mask &= (end > t) & (end < right)
            for suffix in ("", "28"):
                e = lab["label_end" + suffix].to_numpy()
                ep = groups(t + 60, e, (lab["status" + suffix].to_numpy() == 1) & (e < right))
                known = (t >= right - gap) & (t < right) & (end < right) & (ep >= 0)
                mask &= ~np.isin(ep, np.unique(ep[known]))
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise ValueError("Pli de construction vide")
        result[name] = indices
        notes[name] = {
            "n": len(indices),
            "start": int(t[indices[0]]),
            "end": int(t[indices[-1]]),
            "cutoff": right,
            "purged_unavailable_or_groups": n - len(indices),
            "latest_resolution": max(int(lab.label_end28.to_numpy()[indices].max()) for lab in labels),
        }
    for name, left, right in [("tune", tune, start), ("test", start, stop), ("infer", cal, stop)]:
        ix = np.flatnonzero((t >= left) & (t < right))
        if not len(ix):
            raise ValueError("Bloc vide")
        result[name] = ix
        notes[name] = {"n": len(ix), "start": int(t[ix[0]]), "end": int(t[ix[-1]]), "cutoff": right}
    return result, notes


def build(root, profile):
    root = Path(root)
    cfg = plan()
    c = cfg[profile]
    t = pd.read_parquet(root / "bars.parquet", columns=["time"]).time.to_numpy() + 60
    labs = [
        pd.read_parquet(
            root / "labels" / f"{side}.parquet",
            columns=["label_end", "label_end28", "status", "status28"],
        )
        for side in ("down", "up")
    ]
    for year in c["folds"]:
        stop = min(epoch(c["stop"]), epoch(f"{year + 1}-01-01"))
        indices, meta = split(t, labs, year, stop, cfg)

        def write(path, indices=indices):
            with path.open("wb") as fp:
                np.savez(fp, **indices)

        atomic(root / "splits" / f"{year}.npz", write)
        save(root / "splits" / f"{year}.json", meta)
