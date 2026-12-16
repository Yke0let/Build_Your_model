"""Première rencontre de barrières, grille au centième. Unités de temps en secondes UTC."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from V25_LAB_16000.vol25_v21.labels import first_passage
from vol25.core import RESERVED, save, table
from vol25.data import load_m1

CONFIG = Path("docs/v2_16000/protocole.json")


def plan():
    return json.loads(CONFIG.read_text())


def prices(bars):
    t = bars.time.to_numpy(np.int64)
    if len(t) < 3 or t.max() >= RESERVED or (np.diff(t) <= 0).any() or (t % 60).any():
        raise ValueError("Grille M1 invalide ou période interdite")
    x = bars[["open", "high", "low", "close"]].to_numpy() * 100
    if not np.isfinite(x).all() or np.max(np.abs(x - np.rint(x))) > 1e-5:
        raise ValueError("Précision à contrôler")
    return t, np.ascontiguousarray(np.rint(x).astype(np.int64).T)


def candidates(t):
    return np.flatnonzero(t[2:] - t[:-2] == 120)


def groups(times, ends, hit):
    ids = np.full(len(times), -1, dtype=np.int64)
    ix = np.flatnonzero(hit)
    if len(ix):
        first = np.r_[True, times[ix[1:]] >= np.maximum.accumulate(ends[ix])[:-1]]
        ids[ix] = times[ix[first]][np.cumsum(first) - 1]
    return ids


def unique_windows(frame):
    # Earliest finish gives the largest non-intersecting set, retrospectively.
    f = frame.loc[frame.status == 1].sort_values(["label_end", "fill_time", "side"])
    chosen = []
    boundary = -1
    for idx, start, end in zip(f.index, f.fill_time, f.label_end, strict=True):
        if start >= boundary:
            chosen.append(idx)
            boundary = end
    return f.loc[chosen]


def quick(out):
    cfg = plan()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bars = load_m1("Data", end=RESERVED)
    t, (o, h, l, _) = prices(bars)
    ii = candidates(t) + 2
    seg = np.cumsum(np.r_[True, np.diff(t) != 60])
    rows = []
    for d in (1, -1):
        duration, code = first_passage(
            h,
            l,
            ii,
            o[ii],
            np.full(len(ii), d),
            segment=seg,
            horizon=cfg["horizon"],
            target=cfg["threshold"] * 100,
            adverse=cfg["adverse"] * 100,
        )
        last = ii + duration - 1
        gap = d * (o[last] - o[ii])
        code[(code == 3) & (gap > cfg["threshold"] * 100)] = 1
        code[(code == 3) & (gap <= -cfg["adverse"] * 100)] = 2
        end = t[last] + 60
        ids = groups(t[ii], end, code == 1)
        r = pd.DataFrame(
            {
                "side": np.int8(d),
                "decision_time": t[ii] - 60,
                "fill_time": t[ii],
                "label_end": end,
                "duration": duration.astype(np.int32),
                "status": code,
                "episode": ids,
            }
        )
        table(out / f"primary_{d}.parquet", r)
        print(
            d,
            r.status.value_counts().to_dict(),
            "episodes",
            r.loc[r.status == 1, "episode"].nunique(),
            flush=True,
        )
        rows.append(r.loc[r.status == 1])
    good = pd.concat(rows, ignore_index=True)
    first = (
        good.groupby(["side", "episode"], sort=False)
        .agg(
            first=("fill_time", "min"),
            last=("label_end", "max"),
            n=("duration", "size"),
            minutes=("duration", "min"),
        )
        .reset_index()
    )
    first["year"] = pd.to_datetime(first["first"], unit="s", utc=True).dt.year
    first.to_csv(out / "episodes.csv", index=False)
    separate = unique_windows(good)
    separate.to_csv(out / "disjoint.csv", index=False)
    summary = {
        "bars": len(t),
        "candidates": len(ii),
        "unavailable": len(t) - 1 - len(ii),
        "directional": first.groupby("side").size().to_dict(),
        "disjoint": separate.groupby("side").size().to_dict(),
    }
    save(out / "summary.json", summary)
    print(summary, first.groupby(["year", "side"]).size(), flush=True)


if __name__ == "__main__":
    quick("artifacts/v2_16000/faisabilite")
