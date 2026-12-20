"""Atlas sans serveur. Les paquets aveugles ne consultent ni prédictions ni cibles."""

import base64
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.data import ALL_SCALES
from vol25.v3.studio import records, tab

from .paths import A, W, save, write
from .source import admissible, cuts

N_BLIND = 96
STEPS = 6
SEED = 42
OUT = W / "assets"
AUDIT = A / "atlas"
ROOT = Path(__file__).parent
WEB = ROOT / "web"


def pack(bucket, name, obj):
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError(name)
    raw = (
        obj
        if isinstance(obj, bytes)
        else json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    )
    data = base64.b64encode(gzip.compress(raw, compresslevel=2, mtime=0)).decode("ascii")
    write(OUT / bucket / (name + ".js"), f'put("{name}","{data}")')


def calendar(g):
    candidates = g.loc[(g.part == "test") & g.eligible, "t"]
    return np.random.default_rng(SEED).choice(candidates, size=N_BLIND, replace=False)


def blind_path(g, t):
    """La série s'interrompt à la première clôture manquante, sans annoncer sa durée."""
    origin = g.loc[t]
    for step in range(STEPS + 1):
        u = t + step * 14400
        if u not in g.index or g.at[u, "segment"] != origin.segment:
            yield u, None
            continue
        yield u, g.loc[u]


def generate_blind(run):
    root = A / run
    g = pd.read_parquet(root / "grid.parquet", columns=["t", "part", "eligible", "segment"])
    assert admissible(g.t.to_numpy(), cuts(run)).all()
    g["k"] = g.index
    starts = calendar(g)
    g = g.set_index("t")
    s = root / "scales"

    def mapped(name):
        return np.load(s / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    bars = {unit: mapped("bars_" + unit) for unit in ALL_SCALES}
    partial = mapped("partial_ohlc")
    begins = mapped("partial_start")
    expected = mapped("end")
    stops = {
        unit: np.searchsorted(b[:, 1], g.index.to_numpy(), side="right") for unit, b in bars.items()
    }
    trace = []
    for number, t0 in enumerate(starts):
        for step, (t, row) in enumerate(blind_path(g, int(t0))):
            if row is None:
                obj = {"t": t, "bars": {}, "forming": {}}
            else:
                obj = {"t": t, "bars": {}, "forming": {}}
                for j, (unit, b) in enumerate(bars.items()):
                    end = stops[unit][row.k]
                    z = b[max(0, end - 200) : end]
                    z = z[z[:, 6] == row.segment]
                    if len(z):
                        assert z[-1, 1] == expected[row.k, j] and z[-1, 1] <= t
                        obj["bars"][unit] = z[:, 1:6].tolist()
                    if begins[row.k, j] > 0:
                        assert begins[row.k, j] < t
                        obj["forming"][unit] = [int(begins[row.k, j]), *partial[row.k, j].tolist()]
            name = f"b-{run}-{number}-{step}"
            pack("blind", name, obj)
            trace.append(
                {"name": name, "t": t, "t0": int(t0), "step": step, "available": bool(obj["bars"])}
            )
    save(AUDIT / (run + "-blind.json"), trace)


def price(run):
    """Séries natives agrégées, centièmes exacts et fenêtres segmentées sur consultation."""
    r = A / run
    for unit in ALL_SCALES:
        b = np.load(r / "scales" / ("bars_" + unit + ".npy"), mmap_mode="r", allow_pickle=False)
        assert admissible(b[:, 1], cuts(run)).all()
        assert (b[:, 1:6] == b[:, 1:6].astype("<i4")).all()
        # Petits blocs pour les unités à forte densité.
        key = f"bar-{run}-{unit}"
        starts = []
        for index, j in enumerate(range(0, len(b), 90000)):
            z = b[j : j + 90000, 1:6].astype("<i4")
            pack("prices", key + f"-{index}", z.tobytes())
            starts.append([int(z[0, 0]), int(z[-1, 0])])
        pack("prices", key, starts)
    p = np.load(r / "scales/partial_ohlc.npy", mmap_mode="r", allow_pickle=False)
    a = np.load(r / "scales/partial_start.npy", mmap_mode="r", allow_pickle=False)
    g = pd.read_parquet(r / "grid.parquet")
    parts = {
        str(t): {u: [int(a[i, j]), *p[i, j].tolist()] for j, u in enumerate(ALL_SCALES) if a[i, j] > 0}
        for i, t in enumerate(g.t)
    }
    pack("prices", f"parts-{run}", parts)


def coverage(run):
    root = A / run
    e = root / "events"
    g = pd.read_parquet(root / "grid.parquet")
    c = pd.read_parquet(e / "catalogue.parquet")
    intervals = cuts(run)
    source = pd.read_parquet(root / "m1.parquet", columns=["t", "segment"])
    segments = source.groupby("segment", as_index=False).t.agg(["min", "max", "size"])
    t = source.t.to_numpy()
    assert admissible(t, intervals).all()
    gap = np.flatnonzero(np.diff(t) != 60)
    gaps = []
    for j in gap:
        reason = "coupure" if any(t[j] < a and t[j + 1] > b for a, b in intervals) else "lacune"
        gaps.append([int(t[j]), int(t[j + 1]), int((t[j + 1] - t[j]) // 60 - 1), reason])
    # Compter les minutes absentes par date, même pour une coupure qui traverse une année.
    year_info = []
    for year in range(2020, 2025):
        left, right = [int(pd.Timestamp(f"{yr}-01-01", tz="UTC").timestamp()) for yr in [year, year + 1]]
        in_year = (t >= left) & (t < right)
        missing = 0
        cuts_n = 0
        for a, b, _, reason in gaps:
            lack = max(0, min(right, b) - max(left, a + 60)) // 60
            if reason == "coupure":
                cuts_n += lack
            else:
                missing += lack
        year_info.append(
            {"year": year, "m1": int(in_year.sum()), "missing": missing, "excluded": cuts_n}
        )
    cov = pd.read_csv(e / "coverage.csv", dtype={"level": str})
    big = c[c.large]
    z = big.merge(
        cov[["movement_id"] + [k for k in cov if k.startswith(("all_", "eligible_"))]],
        on="movement_id",
        validate="1:1",
    )
    assert len(z) == len(big)
    q = g.merge(pd.read_parquet(e / "labels.parquet"), on=["t", "i"], validate="1:m")
    q = q.merge(pd.read_parquet(e / "h4_periods.parquet"), on=["t", "side"], validate="1:1")
    v = pd.read_parquet(root / "scores/v3.parquet")
    q = q.merge(v, on=["t", "side"], how="left", validate="1:1")
    q["year"] = pd.to_datetime(q.t, unit="s", utc=True).dt.year
    base = {
        "segments": records(segments),
        "gaps": gaps,
        "years": year_info,
        "cuts": intervals,
        "n": len(g),
        "access": tab(pd.read_csv(e / "cluster_access.csv")),
        "movements": tab(z),
        "delays": tab(pd.read_csv(e / "delays.csv", dtype={"level": str})),
        "scales": tab(pd.read_csv(root / "scales/coverage.csv")),
    }
    pack("grid", "cover-" + run, base)
    pack("grid", "labels-" + run, tab(q))
    pack("grid", "windows-" + run, tab(pd.read_parquet(e / "windows.parquet")))
    pack("grid", "cat-" + run, tab(c))
