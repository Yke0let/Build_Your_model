"""Calculs auxiliaires V3. Les états filtrés n'utilisent jamais le lissage rétrospectif."""

import numpy as np
from numba import njit
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from vol25.v2.barriers import outcome
from vol25.v2.passage import groups

H = (240, 720, 1440, 4320, 10080, 20160, 40320)
D = 86400
SIDES = (-1, 1)
N = 12


def observed_labels(lab, stop):
    """Toutes les issues sont tronquées à la dernière clôture disponible avant stop."""
    from vol25.core import RESERVED

    if stop > RESERVED:
        raise ValueError("Réserve verrouillée")
    t = lab.decision_time.to_numpy()
    fill = lab.fill_time.to_numpy()
    n = np.maximum(0, np.minimum(lab.observed.to_numpy(), (stop - 60 - fill) // 60))
    n = np.where((fill > t) & (t < stop), n, 0)
    hit, bad, priority = (
        lab[k].to_numpy(np.int64) for k in ("first_target", "first_adverse", "priority")
    )
    out = {}
    for h in H:
        dur, state = outcome(n, hit, bad, priority, h)
        if h == 40320:
            out["duration28"] = dur
        out["status" + str(h)] = state
        if h == 20160:
            end = np.where(n > 0, fill + 60 * dur, -1)
            out.update(
                status=state,
                known_at=end,
                duration=dur,
                episode=groups(fill, end, state == 1),
                observed=n,
                mae=np.where(np.isin(state, [0, 1, 2]), lab.mae, np.nan),
            )
            cap = np.where((bad > 0) & (bad <= h), bad, h)
            out["potential"] = np.where((n >= cap) & (state != 3), lab.potential, np.nan)
            out["amp_known_at"] = np.where(np.isfinite(out["potential"]), fill + 60 * cap, -1)
    return out


def causal_windows(x, t, n=N):
    """Grille UTC explicite. Zéro et masque aux trous, jamais de propagation."""
    if len(x) != len(t) or (np.diff(t) <= 0).any():
        raise ValueError("Horloge incohérente")
    want = t[:, None] - 14400 * np.arange(n - 1, -1, -1)[None, :]
    idx = np.searchsorted(t, want)
    mask = t[idx] == want
    z = x[idx]
    z[~mask] = 0
    return z, mask.all(axis=1)


def standard(x, train, seen=None):
    if seen is None:
        seen = np.ones(x.shape[:-1], bool)
    mask = seen[train, ..., None].astype(bool)
    use = x[train].astype(float)
    c = np.maximum(1, mask.sum(axis=0))
    m = np.where(mask, use, 0).sum(0) / c
    s = np.sqrt(np.where(mask, (use - m) ** 2, 0).sum(0) / c)
    s = np.where(s < 1e-6, 1, s)
    z = np.where(seen[..., None], ((x - m) / s).clip(-8, 8), 0.0)
    if not np.isfinite(z).all():
        raise ValueError("Variables non finies")
    return z, m, s


def filtered(z, t):
    """CUSUM normalisé et filtre de Markov, réinitialisés aux lacunes."""
    transition = np.full((3, 3), 0.05)
    np.fill_diagonal(transition, 0.9)
    emission = np.exp(-0.5 * (z[:, None] - np.array([-0.6, 0.0, 0.6])) ** 2)
    alpha = np.empty((len(t), 3))
    flag = np.zeros(len(t), int)
    bp = np.zeros((len(t), 2))
    restart = np.r_[True, np.diff(t) != 14400]
    for i, restart_i in enumerate(restart):
        if restart_i:
            p = np.ones(3) / 3
            lo = hi = 0.0
            last = 0
        p = emission[i] * (p @ transition)
        p = p / p.sum()
        alpha[i] = p
        lo = min(0, lo + z[i] + 0.25)
        hi = max(0, hi + z[i] - 0.25)
        bp[i] = (-lo, hi)
        if lo <= -3 or hi >= 3:
            last = -1 if lo <= -3 else 1
            lo = hi = 0.0
        flag[i] = last
    return alpha, flag, bp, transition


def descriptive_smoother(alpha, t, transition):
    s = alpha.copy()
    for j in range(len(t) - 2, -1, -1):
        if t[j + 1] - t[j] == 14400:
            s[j] = alpha[j] * (transition @ (s[j + 1] / (alpha[j] @ transition)))
            s[j] /= s[j].sum()
    return s


@njit(cache=True)
def dtw(x, y, band=2):
    """Distance quadratique cumulée puis racine, sans approximation d’index."""
    n = len(x)
    buf = np.empty((2, n + 1))
    buf[:] = np.inf
    buf[0, 0] = 0
    for i in range(1, n + 1):
        b = i % 2
        buf[b, :] = np.inf
        for j in range(max(1, i - band), min(n + 1, i + band + 1)):
            d = 0.0
            for k in range(x.shape[1]):
                v = x[i - 1, k] - y[j - 1, k]
                d += v * v
            buf[b, j] = d + min(buf[b - 1, j - 1], buf[b - 1, j], buf[b, j - 1])
    return np.sqrt(buf[n % 2, n])


@njit(cache=True)
def matrix_dtw(query, bank):
    a = np.empty((len(query), len(bank)))
    for i in range(len(query)):
        for j in range(len(bank)):
            a[i, j] = dtw(query[i], bank[j])
    return a


def train_bank(known, episodes, t, train, cutoff):
    """Une référence par épisode positif et par tranche négative de 14 jours."""
    if any(known[train] <= t[train]) or any(known[train] >= cutoff) or not len(train):
        raise ValueError("Référence non résolue")
    grp = np.where(episodes >= 0, episodes, -1 - t // (14 * D))
    bank = np.sort([m[len(m) // 2] for g in np.unique(grp[train]) if len(m := train[grp[train] == g])])
    assert len(np.unique(grp[bank])) == len(bank)
    return bank, grp


def calibrate(raw, state, cal, tune):
    """Séparation stricte des cibles de cal et des scores de tune."""
    p = np.full(len(raw), np.nan)
    valid = cal[np.isin(state[cal], [0, 1, 2]) & np.isfinite(raw[cal])]
    y = (state[valid] == 1).astype(int)
    info = {"cal": len(valid), "wins": int(y.sum()), "tune": int(np.isfinite(raw[tune]).sum())}
    if len(valid) < 20 or len(np.unique(y)) != 2:
        return p, np.nan, info | {"missing": "moins de 20 lignes ou une seule classe"}
    x = logit(np.clip(raw, 1e-6, 1 - 1e-6))
    model = LogisticRegression(C=0.05, max_iter=300).fit(x[valid, None], y)
    a, b = float(model.intercept_[0]), float(model.coef_[0, 0])
    p = expit(a + b * x)
    threshold = float(np.nanquantile(p[tune], 0.9)) if info["tune"] >= 20 else np.nan
    return (
        p,
        threshold,
        info | {"intercept": a, "slope": b, "threshold": threshold if np.isfinite(threshold) else None},
    )


def transform(raw, pars):
    if "intercept" not in pars:
        return np.full_like(raw, np.nan, dtype=float)
    return expit(pars["intercept"] + pars["slope"] * logit(np.clip(raw, 1e-6, 1 - 1e-6)))


def decide(p, threshold):
    """Le manque d'estimation ne peut pas déclencher d'entrée."""
    active = np.where(p > threshold, p, 0.0)
    return np.sign(active[:, 1] - active[:, 0]).astype("i1")


def pava_holm(values):
    p = np.array(values, float)
    out = np.full(len(p), np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    idx = idx[np.argsort(p[idx])]
    out[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(idx), 0, -1)))
    return out


def bootstrap(samples, dates, block, years, r=2000):
    """Brier par ligne, ratio des sommes sur blocs de jours UTC communs."""
    days = (dates // D).astype(int)
    idx = days - days.min()
    n = idx.max() + 1
    if n < 2 * block:
        return {"effect": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    valid = np.isfinite(samples)
    count = np.bincount(idx, weights=valid, minlength=n)
    score = np.bincount(idx, weights=np.where(valid, samples, 0.0), minlength=n)
    if count.sum() < 20:
        return {"effect": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    effect = score.sum() / count.sum()

    def totals(d, start, length):
        c = np.r_[0.0, np.cumsum(np.r_[d, d])]
        return (c[start + length] - c[start]).sum(1)

    k, tail = divmod(n, block)
    rng = np.random.default_rng([301, years, block])
    a = rng.integers(n, size=(r, k))
    b = rng.integers(n, size=(r, 1))
    den = totals(count, a, block) + totals(count, b, tail)
    num = totals(score, a, block) + totals(score, b, tail)
    z = num[den > 0] / den[den > 0]
    p = (
        (1 + np.sum(np.abs(z - effect) >= abs(effect))) / (1 + len(z))
        if (samples[valid] != 0).any()
        else np.nan
    )
    return {
        "effect": effect,
        "lo": np.quantile(z, 0.025),
        "hi": np.quantile(z, 0.975),
        "p": p,
        "draws": len(z),
    }
