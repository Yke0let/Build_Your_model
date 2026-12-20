"""Fenêtres locales sans issue et dictionnaire de découverte isolé pour les réseaux V4."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from vol25.core import RESERVED, array, atomic, save, table
from vol25.data import ALL_SCALES

from .paths import CAL, TEST
from .scales import DEPTHS, mapped

DEPTH = 20
EXTRA = 14 * 86400 + 60
FIELDS = ("t", "x", "partial", "start", "train", "prefix")
FILES = [f"{name}.npy" for name in FIELDS] + ["train.npz", "pairs.parquet", "audit.json"]


def encode(raw, mask):
    """Échelle cumulée au rang k, jusqu'à k inclus, plancher d'un centième."""
    v = raw[mask]
    if (v <= 0).any():
        raise ValueError("Masque incohérent")
    o, h, l, c = v.transpose(2, 0, 1)
    ranks = np.arange(1, v.shape[1] + 1)
    scale = np.maximum(1, (h - l).cumsum(1) / ranks)
    encoded = np.zeros((*raw.shape[:2], 5), dtype=np.float32)
    encoded[mask] = np.stack(
        (
            (c - o) / scale,
            (h - np.maximum(c, o)) / scale,
            (np.minimum(c, o) - l) / scale,
            (c - o[:, :1]) / (scale * np.sqrt(ranks)),
            np.ones_like(c),
        ),
        axis=-1,
    )
    return encoded


def mine(x, t, start, y, batch=128):
    """Paires les plus proches, de même issue ou d'issue différente.

    Chaque période inclut toutes les branches réellement employées et le suivi de l'étiquette.
    Les négatifs n'ont pas besoin d'être rares. Tous les cas complets entrent dans la banque.
    """
    if np.any(start > t) or not np.isin(y, (0, 1)).all():
        raise ValueError("Périodes ou étiquettes invalides")
    flat = x.reshape(len(x), -1).astype(np.float64)
    labels = y[:, 0] * 2 + y[:, 1]
    rows = []
    for lo in range(0, len(x), batch):
        i = np.arange(lo, min(len(x), lo + batch))
        valid = (t[i, None] + EXTRA <= start) | (t[None, :] + EXTRA <= start[i, None])
        same = labels[i, None] == labels
        d = cdist(flat[i], flat)
        dp, dn = np.where(valid & same, d, np.inf), np.where(valid & ~same, d, np.inf)
        pos, neg = dp.argmin(1), dn.argmin(1)
        keep = np.isfinite(dp.min(1)) & np.isfinite(dn.min(1))
        rows.append(np.column_stack((i, pos, neg))[keep])
    return np.concatenate(rows)


def prepare(root, out):
    s = root / "scales"
    g = pd.read_parquet(root / "grid.parquet", columns=["t", "part", "eligible", "prefix20"])
    t = g.t.to_numpy(np.int64)
    if (
        not len(t)
        or (np.diff(t) <= 0).any()
        or t.max() >= RESERVED
        or not np.array_equal(t < CAL, g.part == "train")
    ):
        raise ValueError("Horodatage ou partition invalide")
    train = ((t < CAL) & g.eligible).to_numpy()
    prefix = g.prefix20.to_numpy(bool)
    if (train & (~prefix | (t + EXTRA >= CAL))).any():
        raise ValueError("Embargo insuffisant ou passé incomplet")
    depth = DEPTHS.index(DEPTH)
    mask = mapped(s, "mask")[:, :, depth]
    starts = mapped(s, "start")[:, :, depth]
    ends = mapped(s, "end")
    if np.any(mask & ((ends > t[:, None]) | (starts >= ends) | (starts <= 0))):
        raise ValueError("Fenêtre de bougies closes invalide")
    x = np.stack(
        [encode(mapped(s, unit)[:, -DEPTH:], mask[:, j]) for j, unit in enumerate(ALL_SCALES)], axis=2
    )
    start = np.where(mask, starts, t[:, None]).min(1)
    partial = mapped(s, "partial").copy()
    part_start = mapped(s, "partial_start")
    if np.any((partial[:, :, 5] > 0) & ((part_start >= t[:, None]) | (part_start <= 0))):
        raise ValueError("Bougie partielle sans origine")
    partial[:, :, 3] = np.arcsinh(partial[:, :, 3])
    if not np.isfinite(partial).all() or not np.isfinite(x).all():
        raise ValueError("Représentation invalide")
    for name, value in zip(FIELDS, (t, x, partial, start, train, prefix), strict=True):
        array(out / f"{name}.npy", value)
    # Aucun accès aux issues de calibration ni de test dans cette phase.
    l = pd.read_parquet(
        root / "events/labels.parquet", columns=["t", "side", "y", "complete"], filters=[("t", "<", CAL)]
    )
    y = (
        l[l.complete]
        .pivot(index="t", columns="side", values="y")
        .reindex(index=t, columns=[1, -1])
        .to_numpy()
    )
    labelled = train & np.isin(y, [0, 1]).all(1)
    pairs = mine(x[labelled], t[labelled], start[labelled], y[labelled])

    def export(path):
        with path.open("wb") as f:
            np.savez(f, labelled=labelled, y=y[labelled].astype(np.int8), pairs=pairs)

    atomic(out / "train.npz", export)
    examples = {}
    for name, indices in zip(("anchor", "positive", "negative"), pairs.T):
        examples[name] = t[labelled][indices]
        examples[name + "_start"] = start[labelled][indices]
        examples[name + "_up"], examples[name + "_down"] = y[labelled][indices].astype(np.int8).T
    table(out / "pairs.parquet", pd.DataFrame(examples))
    save(
        out / "audit.json",
        {
            "grid": len(t),
            "unsupervised": train.sum(),
            "labelled": labelled.sum(),
            "pairs": len(pairs),
            "insufficient": labelled.sum() - len(pairs),
            "first": start[train].min(),
            "last_label": t[labelled].max() + EXTRA,
            "closed_train": dict(zip(ALL_SCALES, mask[train].sum(0))),
            "partial_train": dict(zip(ALL_SCALES, partial[train, :, -1].sum(0))),
        },
    )


def windows(root):
    return {k: mapped(root, k) for k in FIELDS}


def same_history(first, second):
    a, b = windows(first), windows(second)
    for k in FIELDS:
        np.testing.assert_array_equal(a[k][a["t"] < TEST], b[k][b["t"] < TEST], err_msg=k)
    with np.load(first / "train.npz") as p, np.load(second / "train.npz") as q:
        for k in p.files:
            x, y = p[k], q[k]
            if k == "labelled":
                x, y = a["t"][x], b["t"][y]
            np.testing.assert_array_equal(x, y, err_msg=k)


def training(root, supervised):
    w = windows(root)
    with np.load(root / "train.npz") as d:
        ix = d["labelled"] if supervised else w["train"]
        result = {k: w[k][ix] for k in ("x", "partial")}
        if supervised:
            result.update(y=d["y"], pairs=d["pairs"])
        return result
