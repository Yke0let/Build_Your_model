"""Sélection supervisée des shapelets, exclusivement dans deux tranches de découverte."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from V4_VOL25 import motifs as kit
from .paths import CAL, epoch

SEC = 14400
FOLLOW = 20161 * 60
SPLIT = epoch("2021-03-22")
MAX_PAIRS = 64


def candidates(z, t, y, fit, prefix):
    """Jusqu'à 64 succès répartis dans le temps et leurs échecs voisins à périodes disjointes."""
    yes = np.flatnonzero(fit & (y == 1))
    no = np.flatnonzero(fit & (y == 0))
    if len(yes) == 0 or len(no) == 0:
        raise ValueError("Deux classes requises")
    # Privilégier les candidats distincts. En cas d'effectif faible, garder moins de paires.
    count = min(MAX_PAIRS, len(yes), len(no))
    yes = yes[np.linspace(0, len(yes) - 1, count, dtype=int)]
    dist = cdist(z[yes], z[no])
    apart = np.abs(t[yes, None] - t[no]) > FOLLOW + prefix * SEC
    dist[~apart] = np.inf
    pairs = []
    for i, k in enumerate(yes):
        j = dist[i].argmin()
        if np.isfinite(dist[i, j]):
            pairs.append([k, no[j]])
            dist[:, j] = np.inf
    if not pairs:
        raise ValueError("Aucune paire disjointe")
    return np.array(pairs).ravel()


def locations(z, stamps, index, cand, prefix):
    """Distance minimale sur les sous-fenêtres. Chaque sous-fenêtre est calculée une fois."""
    length = z.shape[1]
    offsets = np.arange(prefix - length, -1, -1)
    d = cdist(z, z[cand])
    distance = np.empty((len(index), len(cand)))
    pos = np.empty((len(index), len(cand)), dtype=np.int16)
    for start in range(0, len(index), 64):
        sl = slice(start, start + 64)
        rows = index[sl, None] - offsets
        if (rows < 0).any() or (stamps[rows] != stamps[index[sl, None]] - SEC * offsets).any():
            raise ValueError("Fenêtre discontinue")
        vals = d[rows]
        distance[sl] = vals.min(1)
        pos[sl] = vals.argmin(1)
    return distance, pos


def select(dist, y, stamp, fit, valid):
    """Covariance sur seconde tranche, normalisée par fréquence de présence.

    Correction simultanée des candidats par inversion des signes des blocs chronologiques.
    C'est un diagnostic interne de sélection en développement, sans conclusion inférentielle.
    """
    assert not (fit & valid).any()
    if not fit.any() or not valid.any():
        raise ValueError("Pli vide")
    threshold = np.quantile(dist[fit], 0.25, axis=0)
    detected = (dist[valid] <= threshold).astype(float)
    centered = detected - detected.mean(0)
    stats = centered * (y[valid] - y[valid].mean())[:, None] / np.maximum(0.05, detected.std(0))
    keys = (stamp[valid] - SPLIT) // (86400 * 56)
    group = np.unique(keys)
    if len(group) > 12:
        raise ValueError("Trop de blocs")
    sums = np.stack([stats[keys == b].sum(0) for b in group]) / len(stats)
    score = sums.sum(0)
    signs = ((np.arange(1 << len(group))[:, None] >> np.arange(len(group))) & 1) * 2 - 1
    null = np.abs(signs @ sums)
    max_abs = null.max(1)
    corrected = (max_abs[:, None] >= np.abs(score) - 1e-12).mean(0)
    winner = np.argmax(np.abs(score))
    return winner, threshold, score, corrected, len(group)


def fit_shape(root, g, raw, length, side):
    name = "shape_" + ("up" if side == 1 else "down") + f"_H4_{length}"
    t = g.t.to_numpy("int64")
    prefix = min(200, 2 * length)
    close = raw[:, :, -1]
    full = close[:, -prefix] > 0
    usable = (close[:, -length] > 0) & (np.std(close[:, -length:], axis=1) > 0)
    # Écarter également tout préfixe contenant une sous-fenêtre constante.
    bad = np.r_[0, np.cumsum(~usable)]
    idx = np.flatnonzero(full)
    idx = idx[(bad[idx + 1] - bad[idx - (prefix - length)]) == 0]
    usable_idx = np.flatnonzero(usable)
    z = kit.zrows(close[usable_idx, -length:])
    mapped = np.searchsorted(usable_idx, idx)
    # Aucun chargement de cible d'une partition ultérieure.
    lab = pd.read_parquet(
        root / "events/labels.parquet",
        columns=["t", "side", "complete", "y"],
        filters=[("t", "<", CAL), ("side", "=", side), ("complete", "=", True)],
    )
    y = lab.set_index("t").y.reindex(t[idx], fill_value=-1).to_numpy()
    local = t[idx]
    allowed = (local < CAL) & g.eligible.to_numpy()[idx] & (y >= 0)
    fit = allowed & (local + FOLLOW < SPLIT)
    valid = allowed & (local - max(prefix * SEC, 10081 * 60) > SPLIT)
    picks = candidates(z[mapped], local, y, fit, prefix)
    d, pos = locations(z, t[usable_idx], mapped, mapped[picks], prefix)
    j, threshold, score, p_adj, blocks = select(d, y, local, fit, valid)
    flag = (d[:, j] <= threshold[j]).astype(int)
    refs = []
    for code in (0, 1):
        opts = np.flatnonzero(fit & (flag == code))
        k = opts[np.argmin(d[opts, j])] if code else opts[np.argsort(d[opts, j])[len(opts) // 2]]
        refs.append(local[k])
    family = np.full(len(t), -2)
    family[idx] = flag
    distance = np.full(len(t), np.nan)
    distance[idx] = d[:, j]
    ref = np.full(len(t), -1)
    ref[idx] = np.asarray(refs)[flag]
    frame = pd.DataFrame(dict(t=t, method=name, family=family, distance=distance, ref_t=ref))
    recognized = local - (prefix - length - pos[:, j].astype("int64")) * SEC
    stamps = pd.DataFrame(
        dict(
            t=local,
            method=name,
            start=recognized - length * SEC,
            window_end=recognized,
            available_at=local,
            prefix_start=local - prefix * SEC,
            distance=d[:, j],
            threshold=threshold[j],
            presence=flag,
            source=local[picks[j]],
        )
    )
    # Le minimum global n'est figé qu'à la fin du préfixe.
    for k in np.linspace(0, len(idx) - 1, 12, dtype=int):
        dist, offset = kit.shapelet_distance(close[idx[k], -prefix:], close[idx[picks[j]], -length:])
        assert offset == pos[k, j]
        np.testing.assert_allclose(dist, d[k, j], atol=1e-9)
    trace = pd.DataFrame(
        dict(
            method=name,
            prefix=prefix,
            candidate=np.arange(len(picks)),
            source=local[picks],
            source_y=y[picks],
            paired=local[picks.reshape(-1, 2)[:, ::-1].ravel()],
            threshold=threshold,
            fit_n=fit.sum(),
            valid_n=valid.sum(),
            blocks=blocks,
            score=score,
            p_max_internal=p_adj,
            selected=np.arange(len(picks)) == j,
            kit_checked=12,
        )
    )
    return frame, trace, stamps
