"""Première barrière touchée, avec censure et ambiguïté des extrêmes M1."""

from operator import index

import numpy as np

CENSORED, EXPIRED, TARGET, ADVERSE, AMBIGUOUS = -1, 0, 1, 2, 3
_BATCH = 65_536
_I64 = np.iinfo(np.int64)


def _integers(a, name):
    a = np.asarray(a)
    if a.ndim != 1 or (a.size and a.dtype.kind not in "iu"):
        raise ValueError(f"{name} doit être un vecteur d'entiers")
    if a.dtype.kind == "u" and a.size and int(a.max()) > _I64.max:
        raise OverflowError(f"{name} hors plage int64")
    return a.astype(np.int64, copy=False)


def _positive(a, name):
    if isinstance(a, (bool, np.bool_)):
        raise ValueError(f"{name} doit être un entier strictement positif")
    try:
        a = index(a)
    except TypeError as exc:
        raise ValueError(f"{name} doit être un entier strictement positif") from exc
    if not 0 < a <= _I64.max:
        raise ValueError(f"{name} doit être un entier positif en int64")
    return a


def _levels(high, low, max_width):
    # Au niveau j, chaque nœud couvre 2**j barres, sauf le dernier si tronqué.
    levels = [(high, low)]
    while 1 << (len(levels) - 1) < max_width:
        n = high.size // 2
        hi = high[::2].copy()
        lo = low[::2].copy()
        np.maximum(hi[:n], high[1::2], out=hi[:n])
        np.minimum(lo[:n], low[1::2], out=lo[:n])
        levels.append((hi, lo))
        high, low = hi, lo
    return levels


def _search(levels, start, stop, upper, lower):
    """Recherche par lots sur des intervalles [start, stop[."""
    # Décomposer le suffixe en blocs alignés, du plus ancien au plus récent.
    # Un nœud pair attend son frère droit au niveau suivant. Au dernier
    # niveau, un seul bloc suffit car sa largeur atteint l'horizon.
    pos = stop.copy()
    depth = np.full(start.size, -1, dtype=np.int8)
    for j, (hi, lo) in enumerate(levels):
        node = (start + (1 << j) - 1) >> j
        wanted = (depth < 0) & ((node << j) < stop)
        if j + 1 < len(levels):
            wanted &= (node & 1) == 1
        rows = np.flatnonzero(wanted)
        k = node[rows]
        hit = (hi[k] >= upper[rows]) | (lo[k] <= lower[rows])
        rows = rows[hit]
        pos[rows] = k[hit] << j
        depth[rows] = j

    # Descendre dans le premier bloc touché, côté gauche en priorité.
    for j in range(len(levels) - 2, -1, -1):
        rows = np.flatnonzero(depth > j)
        hi, lo = levels[j]
        left = pos[rows] >> j
        advance = (hi[left] < upper[rows]) & (lo[left] > lower[rows])
        pos[rows[advance]] += 1 << j

    # Le dernier bloc peut déborder. Un contact après la limite est ignoré,
    # même s'il se trouve dans le segment qui suit une lacune de cotation.
    return np.minimum(pos, stop)


def first_passage(high, low, entry_index, entry_price, side, *,
                  horizon=20160, target=16000, adverse=8000, segment=None):
    """Retourne (durée en barres, statut) dans l'ordre des entrées.

    Tous les prix et seuils sont des entiers exprimés dans la même unité.
    Pour chaque direction, utiliser les prix de sortie réalisables appropriés
    (Bid pour un achat, Ask pour une vente) quand ils sont disponibles.
    Les vecteurs entry_index, entry_price et side (+1 ou -1) sont de même
    longueur. L'entrée précède les extrêmes de la barre entry_index incluse.
    Si l'entrée se fait en cours de barre, ne pas fournir ses extrêmes passés.

    Chaque segment est une suite de barres régulières et contiguës. Fournir
    un identifiant entier non décroissant par barre en cas de trous. Exclure
    en amont les périodes interdites, dont l'année 2025.

    Statuts : 1 cible strictement dépassée, 2 perte >= adverse, 3 les deux
    dans la même première barre sans ordre connu, 0 horizon entièrement
    observé sans contact, -1 série interrompue sans contact. La durée inclut
    la dernière barre observée. Le statut 3 ne tranche pas l'ordre des prix.
    Coût O(n + m log(min(n, horizon) + 1)) pour n barres et m entrées.
    Ajouter O(m log(s + 1)) pour s segments si fournis.
    Mémoire O(n + m), sans matrice entrées × horizon.
    """
    horizon = _positive(horizon, "horizon")
    target = _positive(target, "target")
    adverse = _positive(adverse, "adverse")
    if target == _I64.max:
        raise OverflowError("Le seuil strict dépasse la capacité int64")
    high, low = _integers(high, "high"), _integers(low, "low")
    n = high.size
    if low.size != n or np.any(high < low):
        raise ValueError("Les extrêmes de cotation sont incohérents")
    idx = _integers(entry_index, "entry_index")
    prices = _integers(entry_price, "entry_price")
    sides = _integers(side, "side")
    if idx.size != prices.size or idx.size != sides.size:
        raise ValueError("Longueurs d'entrées incompatibles")
    if np.any((idx < 0) | (idx >= n)):
        raise ValueError("Indice d'entrée hors série")
    if np.any((sides != 1) & (sides != -1)):
        raise ValueError("Le sens doit être +1 ou -1")
    bounds = None
    if segment is not None:
        seg = _integers(segment, "segment")
        if seg.size != n or np.any(seg[1:] < seg[:-1]):
            raise ValueError("Segments invalides ou non ordonnés")
        bounds = np.append(np.flatnonzero(seg[1:] != seg[:-1]) + 1, n)
    duration = np.empty(idx.size, dtype=np.int64)
    status = np.empty(idx.size, dtype=np.int8)
    if not idx.size:
        return duration, status
    levels = _levels(high, low, min(horizon, n))
    for first in range(0, idx.size, _BATCH):
        batch = slice(first, first + _BATCH)
        start, price = idx[batch], prices[batch]
        long = sides[batch] == 1
        stop = np.minimum(start + min(horizon, n), n)
        if bounds is not None:
            end = bounds[np.searchsorted(bounds, start, side="right")]
            stop = np.minimum(stop, end)
        up = np.where(long, target + 1, adverse)
        down = np.where(long, adverse, target + 1)
        if np.any(price > _I64.max - up) or np.any(price < _I64.min + down):
            raise OverflowError("Une barrière dépasse la capacité int64")
        upper, lower = price + up, price - down
        pos = _search(levels, start, stop, upper, lower)
        found = pos < stop
        duration[batch] = pos - start + found
        code = np.where(stop - start == horizon, EXPIRED, CENSORED).astype(np.int8)
        k = pos[found]
        hit_up = high[k] >= upper[found]
        hit_down = low[k] <= lower[found]
        buy = long[found]
        # Les bits 0 et 1 désignent respectivement cible et invalidation.
        code[found] = (np.where(buy, hit_up, hit_down).astype(np.int8)
                       + 2 * np.where(buy, hit_down, hit_up).astype(np.int8))
        status[batch] = code
    return duration, status
