"""Historique de chaque unité sur une grille temporelle explicite.

Les décisions sont indexées comme les ouvertures M1 de la source. Les prédicteurs
sont disponibles 60 secondes après leur ouverture. Les lacunes gardent leur place.
"""

from collections import deque
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from vol25.core import RESERVED, array, save
from vol25.data import ALL_SCALES, MINUTES, OHLC, _bounds, _valid

LENGTHS = {k: 256 for k in ALL_SCALES}
LENGTHS.update(M1=512, H6=128, H8=128, H12=128, D1=64, W1=32, MN=12)
FIELDS = (
    "body",
    "upper",
    "lower",
    "ret",
    "accel",
    "compression",
    "breakout",
    "volatility",
    "above_low",
    "below_high",
    "drawdown",
    "drawdown_bars",
    "rebound",
    "rebound_bars",
    "trend",
    "mask",
    "age",
)
FORMING = ("body", "upper", "lower", "ret", "fraction", "mask")
ORDER = (("M1", "M5"), ("M5", "M15"), ("M15", "H1"), ("H1", "H4"), ("M1", "H4"))


def _validate(bars):
    t = bars.time.to_numpy()
    if (
        not len(t)
        or t.dtype.kind not in "iu"
        or np.any(t % 60)
        or np.any(t[1:] <= t[:-1])
        or t[-1] >= RESERVED
        or t[0] < 0
        or not _valid(bars).all()
        or not np.isfinite(bars[list(OHLC)].to_numpy()).all()
    ):
        raise ValueError("Ouvertures M1 invalides, non ordonnées ou période réservée")
    return t.astype(np.int64, copy=False)


def _calendar(t, scale):
    """Toutes les clôtures théoriques, même absentes, bornées par le dernier instant."""
    first = int(_bounds(t[:1], scale)[0][0])
    end = int(t[-1]) + 60
    if scale == "MN":
        a = np.datetime64(first, "s").astype("datetime64[M]")
        b = np.datetime64(end, "s").astype("datetime64[M]")
        return np.arange(a, b + 1).astype("datetime64[s]").astype(np.int64)
    width = MINUTES[scale] * 60
    return np.arange(first, end + 1, width, dtype=np.int64)


@njit(cache=True, nogil=True)
def _roll(t, ohlc, left, right, calendar, partial, col):
    """M1 vers OHLC natives et état incomplet. Aucun accès aux prix ultérieurs."""
    native = np.full((len(calendar) - 1, 4), np.nan)
    slot = -1
    op = hi = lo = np.nan
    for i in range(len(t)):
        if i == 0 or t[i] != t[i - 1] + 60:
            op = np.nan
        if t[i] == left[i]:
            op = ohlc[i, 0]
            hi = ohlc[i, 1]
            lo = ohlc[i, 2]
        if not np.isfinite(op):
            continue
        hi = max(hi, ohlc[i, 1])
        lo = min(lo, ohlc[i, 2])
        close = ohlc[i, 3]
        if t[i] + 60 == right[i]:
            while calendar[slot + 2] <= right[i]:
                slot += 1
                if slot == len(native) - 1:
                    break
            native[slot, 0] = op
            native[slot, 1] = hi
            native[slot, 2] = lo
            native[slot, 3] = close
        elif col >= 0:
            span = hi - lo if hi > lo else 1.0
            partial[i, col] = (close - op) / span
            partial[i, col + 1] = (hi - max(op, close)) / span
            partial[i, col + 2] = (min(op, close) - lo) / span
            partial[i, col + 3] = np.log(close / op) * 1000
            partial[i, col + 4] = (t[i] + 60 - left[i]) / (right[i] - left[i])
            partial[i, col + 5] = 1
    return native


@njit(cache=True, nogil=True)
def _patterns(a):
    z = np.zeros((len(a), 17), np.float32)
    count = 0
    top = bottom = 0.0
    for i in range(len(a)):
        op, hi, lo, cl = a[i]
        if not np.isfinite(op):
            count = 0
            top = bottom = 0.0
            continue
        count += 1
        width = hi - lo if hi > lo else 1.0
        z[i, 0] = (cl - op) / width
        z[i, 1] = (hi - max(op, cl)) / width
        z[i, 2] = (min(op, cl) - lo) / width
        z[i, 15] = 1.0
        if count < 2:
            continue
        z[i, 3] = np.log(cl / a[i - 1, 3]) * 1000
        if count > 2:
            z[i, 4] = z[i, 3] - z[i - 1, 3]
        n = min(count - 1, 20)
        h = l = i - 1
        span = r = r2 = 0.0
        for j in range(i - 1, i - n - 1, -1):
            if a[j, 1] > a[h, 1]:
                h = j
            if a[j, 2] < a[l, 2]:
                l = j
            span += a[j, 1] - a[j, 2]
            r += z[j, 3]
            r2 += z[j, 3] ** 2
        unit = span / n if span > 0 else 1.0
        z[i, 5] = (hi - lo) / unit
        if n == 20:
            z[i, 6] = 1 if cl > a[h, 1] else (-1 if cl < a[l, 2] else 0)
        z[i, 7] = np.sqrt(max(0.0, r2 / n - (r / n) ** 2))
        # Pivot central connu après les deux bougies de droite uniquement.
        if count >= 5:
            center = i - 2
            if (
                a[center, 1] >= a[i - 4, 1]
                and a[center, 1] >= a[i - 3, 1]
                and a[center, 1] > a[i - 1, 1]
                and a[center, 1] > hi
            ):
                top = a[center, 1]
            if (
                a[center, 2] <= a[i - 4, 2]
                and a[center, 2] <= a[i - 3, 2]
                and a[center, 2] < a[i - 1, 2]
                and a[center, 2] < lo
            ):
                bottom = a[center, 2]
        if bottom > 0:
            z[i, 8] = (cl - bottom) / unit
        if top > 0:
            z[i, 9] = (top - cl) / unit
        z[i, 10] = max(a[h, 1] - cl, 0.0) / unit
        z[i, 11] = (i - h) if z[i, 10] > 0 else 0.0
        z[i, 12] = max(cl - a[l, 2], 0.0) / unit
        z[i, 13] = (i - l) if z[i, 12] > 0 else 0.0
        z[i, 14] = (cl - a[i - n, 0]) / unit
    return z


@njit(cache=True, nogil=True)
def _align(t, calendar, z, result, col, depth):
    """Diffusion de descripteurs à disponibilité. Les bougies restent compactes."""
    j = -1
    stamps = np.zeros(len(t), np.int64)
    origin = 0
    valid = 0
    coverage = full = present = 0
    for i in range(len(t)):
        if i > 0 and t[i] > t[i - 1] + 60:
            origin = 0
        while j + 2 < len(calendar) and calendar[j + 2] <= t[i] + 60:
            j += 1
            if j >= depth:
                valid -= int(z[j - depth, 15])
            valid += int(z[j, 15])
            if z[j, 6] != 0:
                origin = calendar[j + 1]
            if z[j, 15] == 0:
                origin = 0
        if j >= 0 and z[j, 15]:
            result[i, col : col + 16] = z[j, :16]
            result[i, col + 16] = (t[i] + 60 - calendar[j + 1]) / (calendar[j + 1] - calendar[j])
            present += 1
            stamps[i] = origin
        coverage += valid
        if valid == depth:
            full += 1
    return stamps, coverage / (depth * len(t)), full / len(t), present / len(t)


def build(bars, out):
    """Écrit un magasin de bougies et une matrice par mode. Un seul passage par unité."""
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t = _validate(bars)
    data = np.ascontiguousarray(bars[list(OHLC)].to_numpy(float))
    names = [f"{s}_{k}" for s in LENGTHS for k in FIELDS] + [f"{s}_before_{b}" for s, b in ORDER]
    forms = [f"{s}_{k}" for s in LENGTHS if s != "M1" for k in FORMING]
    descriptors = np.zeros((len(t), len(names)), np.float32)
    partial = np.zeros((len(t), len(forms)), np.float32)
    stats = {}
    stamp = {}
    for j, (s, depth) in enumerate(LENGTHS.items()):
        edges = _calendar(t, s)
        roll = _roll(t, data, *_bounds(t, s), edges, partial, (j - 1) * len(FORMING))
        array(out / f"{s}_edges.npy", edges)
        array(out / f"{s}_ohlc.npy", roll)
        z = _patterns(roll)
        origin, coverage, full, latest = _align(t, edges, z, descriptors, j * len(FIELDS), depth)
        if any(s in pair for pair in ORDER):
            stamp[s] = origin
        stats[s] = {
            "length": depth,
            "observed": int(z[:, 15].sum()),
            "slots": len(roll),
            "complete_fraction": full,
            "latest_fraction": latest,
            "coverage": coverage,
        }
    for j, (a, b) in enumerate(ORDER):
        # 1 si la dernière cassure courte précède la longue, -1 si elle la suit.
        descriptors[:, len(names) - len(ORDER) + j] = np.where(
            (stamp[a] > 0) & (stamp[b] > 0), np.sign(stamp[b] - stamp[a]), 0
        )
    if not np.isfinite(descriptors).all() or not np.isfinite(partial).all():
        raise ValueError("Descripteur non fini")
    array(out / "times.npy", t + 60)
    array(out / "descriptors.npy", descriptors)
    array(out / "partial.npy", partial)
    save(out / "descriptor_names.json", names)
    save(out / "partial_names.json", forms)
    info = {
        "rows": len(t),
        "start": int(t[0]),
        "stop": int(t[-1] + 60),
        "seconds": perf_counter() - start,
        "scales": stats,
        "descriptors": len(names),
        "partial": len(forms),
        "bytes": sum(p.stat().st_size for p in out.glob("*.npy")),
    }
    save(out / "coverage.json", info)
    return info


def _encode(ohlc, closed, decision, depth, seconds):
    """(B, L, 7) en float32. Le dernier cours valide centre chaque séquence."""
    mask = np.isfinite(ohlc[:, :, 0])
    previous = ohlc[:, :-1, 3]
    current = ohlc[:, 1:, 3]
    final = np.max(np.where(mask, np.arange(depth), -1), axis=1).clip(min=0)
    reference = ohlc[np.arange(len(final)), final, 3]
    res = np.zeros((*mask.shape, 7), np.float32)
    res[:, :, :4] = (ohlc - reference[:, None, None]) / 16000.0
    res[:, 1:, 4] = np.where(mask[:, 1:] & mask[:, :-1], np.log(current / previous) * 1000.0, 0.0)
    res[:, :, 5] = mask
    res[:, :, 6] = (decision[:, None] - closed) / (depth * seconds)
    res[~mask] = 0.0
    return res


class Store:
    def __init__(self, out, scales=None):
        path = Path(out)
        self.t = np.load(path / "times.npy", mmap_mode="r")
        self.branches = {}
        for s in LENGTHS if scales is None else scales:
            if s not in LENGTHS:
                raise ValueError(f"Branche inconnue {s}")
            edges, ohlc = [np.load(path / f"{s}_{n}.npy", mmap_mode="r") for n in ("edges", "ohlc")]
            if len(edges) != len(ohlc) + 1 or edges[-1] > RESERVED:
                raise ValueError("Calendrier incohérent")
            self.branches[s] = (edges, ohlc)

    def batch(self, indices):
        idx = np.asarray(indices)
        if idx.ndim != 1 or idx.dtype.kind not in "iu" or (idx < 0).any() or (idx >= len(self.t)).any():
            raise ValueError("Indices de décision invalides")
        decision = self.t[idx]
        if (decision >= RESERVED).any():
            raise ValueError("Instant de décision réservé")
        output = {}
        for s, (edges, ohlc) in self.branches.items():
            depth = LENGTHS[s]
            if len(ohlc) == 0:
                output[s] = np.zeros((len(idx), depth, 7), np.float32)
                continue
            last = np.searchsorted(edges[1:], decision, side="right") - 1
            rows = last[:, None] - np.arange(depth - 1, -1, -1)
            missing = rows < 0
            rows[missing] = 0
            prices = ohlc[rows]
            prices[missing] = np.nan
            output[s] = _encode(prices, edges[rows + 1], decision, depth, (MINUTES[s] or 30 * 1440) * 60)
        return output


def batch(out, indices, scales=None):
    """Un Store persistant évite la réouverture des fichiers à chaque lot."""
    return Store(out, scales).batch(indices)


class Replay:
    """Calcul incrémental indépendant avec anneaux bornés par la profondeur."""

    def __init__(self, scales=ALL_SCALES):
        self.queue = {s: deque(maxlen=LENGTHS[s]) for s in scales}
        self.pending = {}
        self.seen = None

    def update(self, chunk):
        time = _validate(chunk)
        if self.seen is not None and time[0] < self.seen:
            raise ValueError("Partition recouvrante")
        prices = chunk[list(OHLC)].to_numpy(float)
        for s, q in self.queue.items():
            left, right = _bounds(time, s)
            last = self.seen
            current = self.pending.get(s)
            for i, t in enumerate(time):
                if last is not None and t != last:
                    current = None
                    # Une lacune conserve chaque créneau absent.
                    last_end = last
                    while last_end < t:
                        _, edge = _bounds(np.array([last_end]), s)
                        if edge[0] <= t:
                            q.append((edge[0], np.full(4, np.nan)))
                        last_end = edge[0]
                if t == left[i]:
                    current = prices[i].copy()
                elif current is not None:
                    current[1] = max(current[1], prices[i, 1])
                    current[2] = min(current[2], prices[i, 2])
                    current[3] = prices[i, 3]
                last = t + 60
                if last == right[i]:
                    q.append((last, current if current is not None else np.full(4, np.nan)))
                    current = None
            self.pending[s] = current
        self.seen = time[-1] + 60

    def latest(self):
        if self.seen is None or self.seen >= RESERVED:
            raise ValueError("Instant hors développement")
        result = {}
        for s, q in self.queue.items():
            depth = LENGTHS[s]
            raw = np.full((1, depth, 4), np.nan)
            t = np.zeros((1, depth), np.int64)
            if q:
                times, prices = zip(*q, strict=True)
                raw[0, -len(q) :] = prices
                t[0, -len(q) :] = times
            result[s] = _encode(raw, t, np.array([self.seen]), depth, (MINUTES[s] or 30 * 1440) * 60)[0]
        return result
