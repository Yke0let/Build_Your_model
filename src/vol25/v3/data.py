"""Points de décision H4 et descripteurs observables. Archives V2 en lecture seule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, save, table
from vol25.data import ALL_SCALES, OHLC
from vol25.v2.runner import Campaign

from .data_marks import H4, A, N, csv, verified


def archive(unit, end):
    """Exclure les créneaux non observables avant tout accès aux prix archivés."""
    if end >= RESERVED:
        raise ValueError("Fin de disponibilité réservée")
    e = np.load(N / f"{unit}_edges.npy", mmap_mode="r")
    upto = np.searchsorted(e, end, side="right")
    return e[:upto], np.load(N / f"{unit}_ohlc.npy", mmap_mode="r")[: max(0, upto - 1)]


def gather(values, idx):
    out = np.zeros(len(idx), dtype=values.dtype)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def extra(e, ohlc, t, unit, base):
    """En H4, sérialiser uniquement le dernier créneau de chaque unité déjà disponible."""
    j = np.searchsorted(e[1:], t, side="right") - 1
    prefix = unit + "_"
    width = ohlc[:, 1] - ohlc[:, 2]
    mask = np.isfinite(width)
    valid = gather(mask, j)
    np.testing.assert_array_equal(valid, base[prefix + "mask"] > 0)
    color = np.sign(np.nan_to_num(ohlc[:, 3] - ohlc[:, 0])).astype(np.int8)
    reset = np.zeros(len(color), dtype=bool)
    reset[1:] = color[1:] != color[:-1]
    streak = color * (
        np.arange(1, len(reset) + 1) - np.maximum.accumulate(np.where(reset, np.arange(len(reset)), 0))
    )
    x = {prefix + k: gather(np.nan_to_num(a), j) for k, a in zip(OHLC, ohlc.T, strict=True)}
    op, h, l, c = (x[prefix + k] for k in OHLC)
    x[prefix + "available"] = np.where(valid, gather(e[1:], j), 0)
    x[prefix + "streak"] = gather(streak, j).astype("int32")
    x[prefix + "range"] = h - l
    x[prefix + "location"] = np.divide(c - l, h - l, out=np.zeros_like(c), where=h > l)
    x[prefix + "rel_range"] = np.divide(h - l, op, out=np.zeros_like(c), where=op > 0)
    # Comparaison au canal des vingt bougies antérieures contiguës uniquement.
    prevhigh = pd.Series(ohlc[:, 1]).rolling(20).max().shift().to_numpy()
    prevlow = pd.Series(ohlc[:, 2]).rolling(20).min().shift().to_numpy()
    top, bot = gather(prevhigh, j), gather(prevlow, j)
    x[prefix + "failed_high"] = fh = (h > top) & (c <= top) & valid
    x[prefix + "failed_low"] = fl = (l < bot) & (c >= bot) & valid
    x[prefix + "failed_breakout"] = fl.astype("int8") - fh.astype("int8")
    # Déplacement depuis le dernier extrême, en étendues moyennes par bougie.
    for name in ["rebound", "drawdown"]:
        bars = base[prefix + name + "_bars"]
        x[prefix + name + "_speed"] = np.divide(
            base[prefix + name], bars, out=np.zeros_like(bars), where=bars > 0
        )
    x[prefix + "speed"] = x[prefix + "rebound_speed"] - x[prefix + "drawdown_speed"]
    return x


def grid(t):
    if t.ndim != 1 or not len(t) or np.any(t % 60) or (np.diff(t) <= 0).any() or t[-1] >= RESERVED:
        raise ValueError("Horloge M1 non admissible")
    return np.flatnonzero(t % H4 == 0)


def build():
    times = np.load(N / "times.npy", mmap_mode="r")
    t = times[: np.searchsorted(times, RESERVED)]
    i = grid(t)
    z = {"i": i, "t": t[i]}
    for stem, key, prefix in [("descriptors", "descriptor", ""), ("partial", "partial", "partial_")]:
        names = json.loads((N / f"{key}_names.json").read_text())
        mat = np.load(N / f"{stem}.npy", mmap_mode="r")[i]
        if not np.isfinite(mat).all():
            raise ValueError("Descripteurs non finis")
        z.update({prefix + s: x for s, x in zip(names, mat.T, strict=True)})
    for unit in ALL_SCALES:
        e, ohlc = archive(unit, t[-1])
        z.update(extra(e, ohlc, t[i], unit, z))
    f = pd.DataFrame(z)
    assert f.t.max() < RESERVED and not f.isna().any(axis=None) and f.t.is_unique
    table(A / "features.parquet", f)
    save(A / "feature_names.json", list(f))
    data = []
    for u in ALL_SCALES:
        mask = f[u + "_mask"].astype(bool)
        data.append(
            {
                "unit": u,
                "h4_rows": len(f),
                "available": mask.sum(),
                "missing": (~mask).sum(),
                "partial_at_h4": int(f["partial_" + u + "_mask"].sum()) if u != "M1" else 0,
                "failed_high": f[u + "_failed_high"].sum(),
                "failed_low": f[u + "_failed_low"].sum(),
            }
        )
    csv(pd.DataFrame(data), "branches.csv")
    print(
        "Descripteurs", f.shape, "M1 admissibles", len(t), "H4 valides", int(f.H4_mask.sum()), flush=True
    )


def inputs():
    return [
        N / k
        for k in (
            "times.npy",
            "descriptors.npy",
            "descriptor_names.json",
            "partial.npy",
            "partial_names.json",
        )
    ] + [N / f"{unit}_{suffix}.npy" for unit in ALL_SCALES for suffix in ("edges", "ohlc")]


def main():
    with Campaign(A) as c:
        c.stage(
            "features",
            build,
            inputs=[Path(__file__), Path(__file__).with_name("data_marks.py")],
            outputs=[A / k for k in ("features.parquet", "feature_names.json", "branches.csv")],
            params=verified(inputs()),
        )


if __name__ == "__main__":
    main()
