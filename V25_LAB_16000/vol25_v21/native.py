"""Descripteurs simples calculés par unité sur des bougies natives clôturées."""
import numpy as np
from .analogues import LOCK
from .risks import integer_vector


def describe(closed_at, ohlc, decision, *, period, length):
    """Retourne (X, masque_valide) pour une branche de durée fixe en minutes.

    closed_at = minutes UTC de disponibilité effective des OHLC définitifs.
    L'appelant fournit les bonnes frontières de session et une série par unité.
    Appeler sur des lots bornés de décisions pour limiter la mémoire. Pas de
    remplissage des trous. Une branche indisponible donne des NaN et False.
    """
    t = integer_vector(closed_at, 'closed_at')
    q = integer_vector(decision, 'decision')
    if any(not isinstance(v, (int, np.integer)) or v <= 0 for v in (period, length)):
        raise ValueError("période et longueur positives requises")
    a = np.asarray(ohlc, dtype=float)
    if (a.shape != (len(t), 4) or not np.isfinite(a).all() or np.any(np.diff(t) <= 0)
            or np.any(t < 0) or np.any(t >= LOCK) or np.any(q >= LOCK) or np.any(q < 0)
            or np.any(a[:, 1] < np.maximum(a[:, 0], a[:, 3]))
            or np.any(a[:, 2] > np.minimum(a[:, 0], a[:, 3]))):
        raise ValueError("données OHLC ou dates invalides")
    last = np.searchsorted(t, q, side='right') - 1
    out = np.full((len(q), 12), np.nan)
    rows = np.flatnonzero((last >= length-1) & (q - t[last] < period))
    ids = last[rows, None] - np.arange(length-1, -1, -1)
    contiguous = np.all(np.diff(t[ids], axis=1) == period, axis=1)
    rows, ids = rows[contiguous], ids[contiguous]
    if len(rows):
        o, h, l, c = a[ids].transpose(2, 0, 1)
        amplitude = h - l
        scale = amplitude.mean(axis=1)
        scale = np.where(scale > 0., scale, 1.)
        width = np.where(amplitude > 0., amplitude, 1.)
        body = (c - o) / width
        hi, lo = h.max(axis=1), l.min(axis=1)
        out[rows] = np.column_stack([
            body[:, -1], body.mean(axis=1),
            ((h - np.maximum(o,c)) / width).mean(axis=1),
            ((np.minimum(o,c) - l) / width).mean(axis=1),
            (c[:, -1] - o[:, 0]) / scale, (hi - c[:, -1]) / scale,
            (c[:, -1] - lo) / scale, (c > o).mean(axis=1),
            (amplitude[:, -1] / scale), (c - o).std(axis=1) / scale,
            np.log1p(amplitude.mean(axis=1)), (q[rows] - t[last[rows]]) / period])
    return out, np.isfinite(out).all(axis=1)
