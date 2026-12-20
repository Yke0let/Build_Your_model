"""Inférence conditionnelle par blocs calendaires appariés, sans réapprentissage."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from vol25.v3.stats_blocks import holm as holm_ordered

from .paths import RESERVED, TEST, A, read

DAY = 86400
DRAWS = 2000
LENGTHS = (56, 28, 84)
SEED = 42
NA = float("nan")


def holm(p):
    """Un seul univers de tests exploratoires évaluables, sans la question primaire."""
    z = np.asarray(p, float)
    ok = np.isfinite(z)
    if np.any((z[ok] < 0) | (z[ok] > 1)):
        raise ValueError("Probabilité hors domaine")
    out = np.full_like(z, np.nan)
    out[ok] = holm_ordered(z[ok])
    return out


@lru_cache(None)
def signs(n):
    return 2.0 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1.0


def paired_p(sums):
    """Test bilatéral exact sous symétrie de signe par bloc, en deux demi-listes.

    Une permutation globale de tous les signes conserve la valeur absolue.
    On fixe donc le premier signe et on dénombre les deux queues exactement.
    """
    z = np.asarray(sums, float)
    if not np.isfinite(z).all() or len(z) > 30:
        raise ValueError("Nombre de blocs ou contributions non valides")
    z = z[z != 0]
    if len(z) < 2:
        return 1.0
    eps = 64 * np.finfo(float).eps * np.abs(z).sum()
    a = abs(z.sum()) - eps
    if a <= 0:
        return 1.0
    m = 1 + (len(z) - 1) // 2
    x = signs(m - 1) @ z[1:m] + z[0]
    y = np.sort(signs(len(z) - m) @ z[m:])
    tail = np.searchsorted(y, -a - x, side="right") + len(y) - np.searchsorted(y, a - x)
    return float(tail.sum() / (len(x) * len(y)))


@lru_cache(None)
def spans(run, length):
    """Bornes [début, fin) en jours UTC. Une journée de bord reste hors inférence."""
    manifest = read(A / "quarantine.json")
    start = manifest["boundaries"][-1]["blocked"][1]
    a, b = manifest[run]["blocked"]
    return calendar(start // DAY + 1, a // DAY, b // DAY + 1, RESERVED // DAY, length)


def calendar(first, last, restart, end, length):
    if not first < last < restart < end or length <= 0:
        raise ValueError("Calendrier inconnu")
    return np.asarray(
        [
            (d, min(d + length, stop))
            for begin, stop in [(first, last), (restart, end)]
            for d in range(begin, stop, length)
        ],
        np.int64,
    )


def locate(days, dates):
    j = np.searchsorted(dates[:, 1], days, side="right")
    if np.any(j >= len(dates)) or np.any(days < dates[j, 0]):
        raise ValueError("Jour extérieur au calendrier disponible")
    return j


@lru_cache(None)
def draws(n):
    # Les journées sans mesures contribuent zéro au numérateur et au dénominateur.
    return np.random.default_rng(SEED).multinomial(n, np.ones(n) / n, DRAWS).astype(float)


def effective(weights):
    return float(weights.sum() ** 2 / (weights @ weights)) if weights.sum() > 0 else 0.0


def interval(sample):
    good = sample[np.isfinite(sample)]
    return tuple(np.quantile(good, [0.025, 0.975])) if len(good) > DRAWS / 2 else (NA, NA)


@dataclass
class Blocks:
    dates: np.ndarray
    idx: np.ndarray
    weights: np.ndarray
    bootstrap: np.ndarray

    @classmethod
    def build(cls, run, t, length):
        dates = spans(run, length)
        days = t // DAY
        if not len(t) or np.any(t < TEST) or np.any(t >= RESERVED):
            raise ValueError("Aucune date admissible")
        j = locate(days, dates)
        return cls(dates, j, np.bincount(j, minlength=len(dates)).astype(float), draws(len(dates)))

    def sum(self, x):
        return np.bincount(self.idx, weights=x, minlength=len(self.dates))

    def distribution(self, numerators, denominators):
        """Ratio issu d'un même tirage de blocs pour toutes les séries."""
        num = self.bootstrap @ numerators
        den = self.bootstrap @ denominators
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    def effect(self, x):
        values = self.sum(x)
        real = np.count_nonzero(self.weights)
        n_eff = effective(self.weights)
        simulated = self.distribution(values, self.weights)
        ci = interval(simulated) if real >= 2 else (NA, NA)
        pv = paired_p(values) if real >= 2 else NA
        return {
            "blocks": real,
            "effective": n_eff,
            "calendar_blocks": len(self.dates),
            "lo": ci[0],
            "hi": ci[1],
            "p": pv,
            "valid_draws": np.isfinite(simulated).sum(),
            "power": "faible" if n_eff < 10 else "exploratoire",
        }

    def family(self, idx, controls, y):
        """Cas et témoins sont pondérés sur leurs propres dates, y compris les réemplois."""

        def aggregate(ix):
            g = self.idx[ix]
            n = np.bincount(g, minlength=len(self.dates)).astype(float)
            h = np.bincount(g, weights=y[ix], minlength=len(self.dates))
            return n, h

        n, h = aggregate(idx)
        a, b = aggregate(controls)
        blocks = np.count_nonzero(n)
        other = np.count_nonzero(a)
        rate = self.distribution(h, n)
        lo, hi = interval(rate) if blocks >= 2 else (NA, NA)
        lift_lo = lift_hi = p = NA
        valid = 0
        if min(blocks, other) >= 2:
            base = self.distribution(b, a)
            lift_lo, lift_hi = interval(rate - base)
            valid = np.isfinite(rate - base).sum()
            pooled = (h.sum() + b.sum()) / (n.sum() + a.sum())
            # Sous l'hypothèse d'égalité, les résidus des deux séries partagent la moyenne.
            p = paired_p(h - b - pooled * (n - a))
        return {
            "blocks": blocks,
            "effective": effective(n),
            "lo": lo,
            "hi": hi,
            "control_blocks": other,
            "lift_lo": lift_lo,
            "lift_hi": lift_hi,
            "p": p,
            "valid_draws": valid,
        }
