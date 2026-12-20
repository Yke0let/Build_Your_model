"""Profils exacts sur fenêtres chronologiques. DTW à deux lignes, bornes de Keogh."""

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist
from V4_VOL25 import motifs as kit

WIDTH = 4
BATCH = 128
LENGTHS = (5, 10, 20, 50, 100, 200)


@njit(cache=True)
def cost(x, y, width, cutoff, prev, curr):
    """Coût carré. Abandon si tous les chemins dépassent le meilleur coût."""
    m = len(y)
    prev[:] = np.inf
    prev[0] = 0.0
    for i in range(1, len(x) + 1):
        low = max(1, i - width)
        high = min(m, i + width)
        curr[low - 1] = np.inf
        curr[high + 1] = np.inf
        least = np.inf
        for j in range(low, high + 1):
            d = x[i - 1] - y[j - 1]
            curr[j] = d * d + min(prev[j], prev[j - 1], curr[j - 1])
            least = min(least, curr[j])
        if least > cutoff:
            return np.inf
        prev, curr = curr, prev
    return prev[m]


@njit(cache=True)
def ordered_dtw(queries, bank, counts, base, width=WIDTH):
    """Exact nearest neighbor under a fixed band with deterministic chronological ties."""
    n, w = queries.shape
    distance = np.full(n, np.inf)
    idx = np.full(n, -1, dtype=np.int64)
    low = np.empty(w)
    high = np.empty(w)
    prev = np.empty(w + 2)
    curr = np.empty(w + 2)
    filtered = 0
    for i in range(n):
        count = counts[i]
        if count == 0:
            continue
        x = queries[i]
        for j in range(w):
            win = x[max(0, j - width) : min(w, j + width + 1)]
            low[j] = win.min()
            high[j] = win.max()
        anchor = base[i]
        best = cost(x, bank[anchor], width, np.inf, prev, curr)
        match = anchor
        for k in range(count):
            if k == anchor:
                continue
            row = bank[k]
            # Chaque position est visitée au moins une fois dans chaque chemin admissible.
            bound = 0.0
            for j in range(w):
                d = max(0.0, row[j] - high[j], low[j] - row[j])
                bound += d * d
                if bound > best * (1.0 + 1e-12):
                    break
            if bound > best * (1.0 + 1e-12):
                filtered += 1
                continue
            val = cost(x, row, width, best, prev, curr)
            if val < best or (val == best and k < match):
                match, best = k, val
        idx[i] = match
        distance[i] = np.sqrt(best)
    return distance, idx, filtered


def compare(queries, bank, counts, block=BATCH):
    n = len(queries)
    if (
        not len(bank)
        or bank.shape[1] != queries.shape[1]
        or counts.shape != (n,)
        or np.any(counts < 0)
        or np.any(counts > len(bank))
        or not block > 0
    ):
        raise ValueError("Banque ou frontière non valide")
    eu = np.full(n, np.inf)
    idx = np.full(n, -1, dtype="int64")
    for lo in range(0, n, block):
        ix = np.arange(lo, min(lo + block, n))
        d = cdist(queries[ix], bank)
        d[np.arange(len(bank))[None, :] >= counts[ix, None]] = np.inf
        eu[ix] = d.min(1)
        idx[ix] = np.where(counts[ix] > 0, d.argmin(1), -1)
    dtw, ix, filtered = ordered_dtw(queries, bank, counts, idx)
    return (eu, idx), (dtw, ix), filtered


def verify(queries, bank, counts, eu, dtw):
    """Comparaison séquentielle H4 complète sur plusieurs lignes et kit sur sous-banque."""
    sample = np.flatnonzero(counts > 0)
    sample = sample[np.linspace(0, len(sample) - 1, min(8, len(sample)), dtype=int)]
    refd, refi = kit.past_profile(bank, np.arange(len(bank)), queries[sample], counts[sample])
    np.testing.assert_allclose(refd, eu[0][sample], atol=1e-9)
    np.testing.assert_array_equal(refi, eu[1][sample])
    for k in sample:
        one = queries[k : k + 1]
        all_costs = exhaustive(one[0], bank[: counts[k]], WIDTH)
        np.testing.assert_allclose(dtw[0][k], all_costs.min(), atol=1e-12)
        assert dtw[1][k] == all_costs.argmin()
    sub = bank[: min(len(bank), 8)]
    k = sample[-1]
    ref = np.array([kit.dtw(queries[k, :, None], v[:, None], WIDTH) for v in sub])
    np.testing.assert_allclose(ref, exhaustive(queries[k], sub, WIDTH), atol=1e-12)
    # Le même chemin de recherche, vérifié contre la version NumPy indépendante du kit.
    nn = compare(queries[k : k + 1], sub, np.array([len(sub)]))[1]
    assert nn[1][0] == ref.argmin()
    return dict(full_bank_checked=len(sample), kit_dtw=len(sub), recall_top1=1.0)


@njit(cache=True)
def exhaustive(x, bank, width):
    """Référence sans élagage, utilisée aussi pour l'affectation des formes récurrentes."""
    prev = np.empty(len(x) + 2)
    curr = np.empty(len(x) + 2)
    return np.array([np.sqrt(cost(x, row, width, np.inf, prev, curr)) for row in bank])


def recurrent(z, t, train, d, indices, warp, exclusion):
    """Dictionnaire de récidives en découverte et affectation par voisin chronologique."""
    # Sélection indépendante de toute cible. Au plus 12 ancres espacées.
    selected = []
    for i in np.argsort(d, kind="stable"):
        if train[i] and indices[i] >= 0 and all(abs(t[i] - t[j]) >= exclusion for j in selected):
            selected.append(i)
            if len(selected) == 12:
                break
    if not selected:
        raise ValueError("Aucune récurrence")
    anchors = z[selected]
    bank = z[train]
    lookup = (
        np.column_stack([exhaustive(v, bank, WIDTH) for v in anchors]) if warp else cdist(bank, anchors)
    )
    # Les formes de la banque sont codées avec les ancres figées de découverte.
    classes = lookup.argmin(1)
    codes = np.where(indices >= 0, classes[indices], -2)
    refs = np.full(len(z), -1, dtype="int64")
    centers = []
    for family, anchor in enumerate(selected):
        candidates = np.flatnonzero(train & (codes == family))
        if len(candidates):
            dist = (
                exhaustive(z[anchor], z[candidates], WIDTH)
                if warp
                else np.linalg.norm(z[candidates] - z[anchor], axis=1)
            )
            ref = candidates[dist.argmin()]
        else:
            ref = anchor
        refs[codes == family] = t[ref]
        centers.append(
            dict(
                family=family,
                anchor=t[anchor],
                representative=t[ref],
                repeats=t[train][indices[anchor]],
                distance=d[anchor],
                n=len(candidates),
            )
        )
    return codes, refs, centers
