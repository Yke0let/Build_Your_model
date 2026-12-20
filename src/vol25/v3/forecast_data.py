"""Échantillonnage H4 par pli, variables et références historiques V3."""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit

from vol25.core import RESERVED, atomic, epoch, save, table
from vol25.data import ALL_SCALES
from vol25.v2.native import FIELDS, FORMING
from vol25.v2.tab_risk import aj_neighbors, check_mass

from .forecast_math import (
    SIDES,
    H,
    causal_windows,
    descriptive_smoother,
    filtered,
    matrix_dtw,
    observed_labels,
    standard,
    train_bank,
)

ROOT = Path("artifacts/v3_vol25")
A = ROOT / "models"
C = Path("reports/v3_vol25/comparaisons/modeles")
R = Path("artifacts/v2_16000/research")
F = ROOT / "data/features.parquet"
NAMES = ("down", "up")
PARTS = ("train", "valid", "cal", "tune", "test")
CLOSED = tuple(c for c in FIELDS if c != "mask") + (
    "streak",
    "failed_breakout",
    "location",
    "speed",
    "rel_range",
    "mask",
)
Q = ("q10", "q50", "q90", "mae10", "mae50", "mae90")
LABELS = [
    "decision_time",
    "fill_time",
    "observed",
    "first_target",
    "first_adverse",
    "priority",
    "episode",
    "mae",
    "potential",
    "label_end",
    "label_end28",
    "episode28",
]


def save_arrays(path, **data):
    def write(p):
        with p.open("wb") as f:
            np.savez(f, **data)

    atomic(path, write)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def positions(arr, ids):
    pos = np.searchsorted(arr, ids)
    if (pos >= len(arr)).any() or not np.array_equal(arr[pos], ids):
        raise ValueError("Correspondance de temps absente")
    return pos


def load_labels(side, stop):
    if stop > RESERVED or side not in NAMES:
        raise ValueError("Frontière interdite")
    return pd.read_parquet(
        R / f"labels/{side}.parquet",
        columns=LABELS,
        filters=[("decision_time", "<", int(stop))],
        use_threads=False,
    )


def folds(year):
    if year not in (2023, 2024):
        raise ValueError("Année inadmissible")
    stop = epoch(f"{year + 1}-01-01")
    f = pd.read_parquet(F, filters=[("t", "<", stop)], use_threads=False)
    all_rows = int((f.t >= epoch(f"{year}-01-01")).sum())
    f = f.loc[f.H4_mask == 1].reset_index(drop=True)
    t, i = f.t.to_numpy(np.int64), f.i.to_numpy(np.int64)
    if (np.diff(t) <= 0).any() or (np.diff(i) <= 0).any() or t[-1] >= stop or (t % 14400).any():
        raise ValueError("Grille H4 incorrecte")
    for tf in ALL_SCALES:
        if np.any(f[tf + "_available"] > t):
            raise ValueError("Branche non causale")
    splits = read_arrays(R / f"splits/{year}.npz")
    ix = {k: np.flatnonzero(np.isin(i, splits[k])) for k in PARTS}
    if (np.diff(np.concatenate(list(ix.values()))) <= 0).any() or any(not len(x) for x in ix.values()):
        raise ValueError("Partitions incompatibles")
    if not np.array_equal(ix["test"], np.flatnonzero(t >= epoch(f"{year}-01-01"))):
        raise ValueError("Test H4 incomplet")
    for l, r in pairwise(PARTS[:4]):
        if t[ix[l][-1]] + 40321 * 60 >= t[ix[r][0]]:
            raise ValueError("Purge insuffisante")
    labels = []
    for side in NAMES:
        y = load_labels(side, stop).iloc[i]
        np.testing.assert_array_equal(y.decision_time, t)
        lab = observed_labels(y, stop)
        # Numéro d'épisode M1 pour ne pas fragmenter une impulsion entre deux H4.
        lab["episode"] = np.where(lab["status"] == 1, y.episode.to_numpy(), -1)
        if (lab["episode"][lab["status"] == 1] < 0).any():
            raise ValueError("Impulsion sans groupe")
        for l, r in pairwise(PARTS[:4]):
            if np.any(y.label_end28.to_numpy()[ix[l]] >= t[ix[r][0]]):
                raise ValueError("Résolution postérieure à la frontière")
        labels.append(lab)
    return (
        f,
        {**ix, "t": t, "i": i, **{k: np.stack([a[k] for a in labels], axis=-1) for k in labels[0]}},
        all_rows,
    )


def multi_features(f, train):
    out = []
    norms = {}
    for pref, keys in (("", CLOSED), ("partial_", FORMING)):
        x = np.stack(
            [
                f[[pref + tf + "_" + k for k in keys]].to_numpy(float)
                if pref == "" or tf != "M1"
                else np.zeros((len(f), len(keys)))
                for tf in ALL_SCALES
            ],
            axis=1,
        )
        mask = x[:, :, -1]
        z, m, s = standard(x[:, :, :-1], train, mask.astype(bool))
        out.extend([z, mask[..., None]])
        norms[pref + "mean"] = m
        norms[pref + "std"] = s
    x = np.concatenate(out, axis=-1).astype(np.float32)
    return x, norms


def regime_scores(f, data, out):
    t, train, test = data["t"], data["train"], data["test"]
    z, m, s = standard(
        f[["H4_ret", "H4_body", "H4_trend", "H4_breakout", "H4_failed_breakout"]].to_numpy(float), train
    )
    alpha, flag, bp, trans = filtered(z[:, 0], t)
    post = descriptive_smoother(alpha[test], t[test], trans)
    state = alpha.argmax(1) - 1
    table(
        out / "retrospectif.parquet",
        pd.DataFrame(
            {
                "t": t[test],
                "filtered": state[test],
                "smoothed": post.argmax(1) - 1,
                **{f"post{j}": post[:, j] for j in range(3)},
            }
        ),
    )
    w, full = causal_windows(f.H4_close.to_numpy(), t, 4)
    c = np.where(full, np.sign(w[:, -1] - w[:, 0]), np.nan)
    data.update(regime_state=state, continuation=c, change=flag)
    structure = z[:, 1:] @ np.array([0.25, 0.25, 0.25, 0.25])
    scores = {
        "structure": expit(structure[:, None] * SIDES),
        "regime": alpha[:, [0, 2]],
        "cusum": expit((flag + (bp[:, 1] - bp[:, 0]) / 3)[:, None] * SIDES),
    }
    table(
        out / "state.parquet",
        pd.DataFrame(
            {
                "t": t[test],
                "i": data["i"][test],
                "structure": structure[test],
                "cusum_down": bp[test, 0],
                "cusum_up": bp[test, 1],
                "last_break": flag[test],
                "regime": state[test],
                "continuation": c[test],
                **{f"filtered{j}": alpha[test, j] for j in range(3)},
            }
        ),
    )
    return scores, {"state_mean": m, "state_std": s}


def nearest(data, f, out):
    t, i, train, test = (data[k] for k in ("t", "i", "train", "test"))
    z, m, s = standard(
        f[["H4_ret", "H4_body", "H4_upper", "H4_lower", "H4_compression", "H4_rel_range"]].to_numpy(
            float
        ),
        train,
    )
    windows, full = causal_windows(z, t)
    scores = {}
    estimates = {}
    details = []
    query = np.r_[data["cal"], data["tune"], test]
    keep = query[full[query]]
    for j, side in enumerate(SIDES):
        status = data["status"][:, j]
        ok = full[train] & np.isin(status[train], [0, 1, 2])
        known = np.maximum(data["known_at"][:, j], data["amp_known_at"][:, j])
        bank, grp = train_bank(known, data["episode"][:, j], t, train[ok], t[data["valid"][0]])
        estimates["bank" + str(side)] = bank
        for name in ("euclidean", "dtw"):
            q = windows[keep]
            b = windows[bank]
            dist = (
                cdist(q.reshape(len(q), -1), b.reshape(len(b), -1))
                if name == "euclidean"
                else matrix_dtw(q, b)
            )
            ix = np.argsort(dist, axis=1, kind="stable")[:, :7]
            ids = bank[ix]
            k = ids.shape[1]
            scores.setdefault(name, np.full((len(t), 2), np.nan))[keep, j] = (
                (status[ids] == 1).sum(1) + 1
            ) / (k + 2)
            inc = aj_neighbors(ids, data["duration28"][:, j], data["status40320"][:, j], np.asarray(H))
            check_mass(inc)
            estimates.setdefault(name + "_risk", np.full((len(t), 2, len(H), 3), np.nan))[keep, j] = inc
            for h, field in ((0, "potential"), (3, "mae")):
                v = data[field][:, j][ids]
                use = np.isfinite(v).any(1)
                estimates.setdefault(name + "_q", np.full((len(t), 2, 6), np.nan))[
                    keep[use], j, h : h + 3
                ] = np.nanquantile(v[use], [0.1, 0.5, 0.9], axis=1).T
            a = keep >= test[0]
            ref = ids[a].ravel()
            details.append(
                pd.DataFrame(
                    {
                        "t": np.repeat(t[keep[a]], k),
                        "i": np.repeat(i[keep[a]], k),
                        "side": side,
                        "method": name,
                        "rank": np.tile(np.arange(k) + 1, a.sum()),
                        "ref_i": i[ref],
                        "ref_t": t[ref],
                        "distance": np.take_along_axis(dist[a], ix[a], axis=1).ravel(),
                        "group": grp[ref],
                        "known_at": known[ref],
                        "status": status[ref],
                        "potential": data["potential"][ref, j],
                        "mae": data["mae"][ref, j],
                    }
                )
            )
    table(out / "neighbors.parquet", pd.concat(details, ignore_index=True))
    return scores, estimates | {"nn_mean": m, "nn_std": s}


def prepare(year, out):
    f, data, expected = folds(year)
    states, snorm = regime_scores(f, data, out)
    peers, estimates = nearest(data, f, out)
    x, norm = multi_features(f, data["train"])
    save_arrays(out / "bundle.npz", **data, **states, **peers, **estimates, x=x, **norm, **snorm)
    save(
        out / "meta.json",
        {
            "year": year,
            "columns_closed": CLOSED,
            "columns_partial": FORMING,
            "units": ALL_SCALES,
            "invalid_H4": expected - len(data["test"]),
            "test_grid_absent": (epoch(f"{year + 1}-01-01") - epoch(f"{year}-01-01")) // 14400
            - expected,
            "parts": {
                k: {"first": data["t"][data[k][0]], "last": data["t"][data[k][-1]], "rows": len(data[k])}
                for k in PARTS
            },
        },
    )
