"""Garde-fous temporels et inférence appariée, indices de classe 0/1/2."""

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, precision_recall_curve, roc_auc_score


def check_time(available, decision, fill=None, resolved=None, cutoff=None):
    def require(x, msg):
        if not np.all(x):
            raise ValueError(msg)

    d = np.asarray(decision)
    require(np.asarray(available) <= d, "Source postérieure à la décision")
    if fill is not None:
        require(np.asarray(fill) > d, "Exécution prématurée")
    if resolved is not None:
        require(np.asarray(resolved) < cutoff, "Cible non résolue")
        require(cutoff <= d, "Entraînement postérieur")


def split(t, resolved, episodes, start, end, embargo=241, since=0, exit_time=None):
    t, r, e = map(np.asarray, (t, resolved, episodes))
    if np.any(np.diff(t) <= 0) or start >= end:
        raise ValueError("Calendrier invalide")
    test = (t >= start) & (t < end)
    train = (t >= since) & (t < start - embargo * 60) & (r < start) & (r >= t)
    if exit_time is not None:
        train &= np.asarray(exit_time) < start
    # Only identifiers already confirmed inside the pre-boundary safety buffer.
    known = (t < start) & (r < start) & (r >= t) & (t >= start - embargo * 60) & (e >= 0)
    train &= ~np.isin(e, e[known])
    return np.flatnonzero(train), np.flatnonzero(test)


def walk(t, resolved, episodes, days=10, observe=3, expanding=False, embargo=241):
    t = np.asarray(t)
    start = t[0] + days * 86400
    while start + observe * 86400 <= t[-1] + 60:
        yield split(
            t,
            resolved,
            episodes,
            start,
            start + observe * 86400,
            embargo,
            since=t[0] if expanding else start - days * 86400,
        )
        start += observe * 86400


def witness(n=1_000_000, seed=42):
    rng = np.random.default_rng(seed)
    count = initial = decision = 0
    for i in range(0, n, 20000):
        path = rng.normal(size=(min(n - i, 20000), 60)).cumsum(axis=1)
        selected = path[:, 29] > np.maximum(0, path[:, [14, 24]].max(1))
        count += int(selected.sum())
        initial += int(np.sum(selected & (path[:, -1] > 0)))
        decision += int(np.sum(selected & (path[:, -1] > path[:, 29])))
    return {
        "n": n,
        "seed": seed,
        "count": count,
        "above_initial": initial / count,
        "above_decision": decision / count,
    }


def controls(returns=None, seed=42, n=30000):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=n) if returns is None else np.asarray(returns, float)
    r = r[: len(r) // 60 * 60]

    def score(x, y):
        cut = len(y) * 2 // 3
        x = (x - x[: cut - 1].mean(0)) / np.maximum(x[: cut - 1].std(0), 1e-12)
        m = LogisticRegression().fit(x[: cut - 1], y[: cut - 1])
        return float(roc_auc_score(y[cut:], m.predict_proba(x[cut:])[:, 1]))

    def pairs(a):
        v = np.lib.stride_tricks.sliding_window_view(a, 6)
        return v[:, :5], v[:, 5] > 0

    x, y = pairs(r)
    scores = {
        key: score(*pairs(a))
        for key, a in [
            ("original", r),
            ("permuted", rng.permutation(r)),
            ("blocks", rng.permutation(r.reshape(-1, 60)).ravel()),
        ]
    }
    scores.update(
        shift=score(x, np.roll(y, 607)),
        random=score(x, rng.integers(2, size=len(y))),
        implanted=score(x, (x[:, -1] + rng.normal(size=len(y)) * 0.3) > 0),
        leaked=score(np.c_[x, y], y),
    )
    try:
        check_time(np.arange(10) + 60, np.arange(10))
    except ValueError:
        scores["leak_rejected"] = True
    if scores["implanted"] < 0.85 or scores["leaked"] < 0.99 or not scores.get("leak_rejected"):
        raise AssertionError(scores)
    return scores


def classification(y, p, episodes, signal, days, lead=None):
    """Employer toutes les décisions pour la couverture, les cibles résolues pour la discrimination."""
    y, p, ep, signal = map(np.asarray, (y, p, episodes, signal))
    if (
        p.shape != (len(y), 3)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-5)
    ):
        raise ValueError("Probabilités invalides")
    valid = y >= 0
    metrics = {
        "n": len(y),
        "resolu": int(valid.sum()),
        "couverture": float(valid.mean()),
        "alertes": int((signal != 0).sum()),
    }
    if not valid.any():
        return metrics, {}
    p = p[valid].astype(float)
    p /= p.sum(1, keepdims=True)
    y, ep, signal = y[valid], ep[valid], signal[valid]
    metrics.update(
        logloss=float(log_loss(y, p, labels=[0, 1, 2])),
        brier=float(((np.eye(3)[y] - p) ** 2).sum(1).mean()),
    )
    curves = {}
    for label, suffix in [(0, "bas"), (2, "haut")]:
        positive = y == label
        detected = signal == label - 1
        ids = np.unique(ep[positive & (ep >= 0)])
        hits, idx = np.unique(ep[positive & detected & (ep >= 0)], return_index=True)
        m = {
            "prevalence": float(positive.mean()),
            "episodes": len(ids),
            "rappel_episode": len(hits) / len(ids) if len(ids) else None,
            "fp_jour": float((detected & ~positive).sum() / days),
            "precision": float(positive[detected].mean()) if detected.any() else None,
        }
        if lead is not None and len(hits):
            m["avance_min"] = float(
                np.nanmedian(lead[label][valid][positive & detected & (ep >= 0)][idx])
            )
        if positive.any() and not positive.all():
            m["pr_auc"] = float(average_precision_score(positive, p[:, label]))
            a, b, _ = precision_recall_curve(positive, p[:, label])
            z = np.linspace(0, len(a) - 1, min(len(a), 300), dtype=int)
            obs, pred = calibration_curve(positive, p[:, label], n_bins=10, strategy="quantile")
            curves[suffix] = {
                "recall": b[z].tolist(),
                "precision": a[z].tolist(),
                "observed": obs.tolist(),
                "predicted": pred.tolist(),
            }
        metrics.update({k + "_" + suffix: v for k, v in m.items()})
    return metrics, curves


def bootstrap(diff, block=7, seed=42, reps=2000, comparisons=1):
    """Blocs circulaires sur différences journalières consécutives."""
    a = np.asarray(diff, float)
    if block < 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Série ou bloc invalide")
    if len(a) < 2 * block:
        return {"mean": float(a.mean()), "lo": None, "hi": None, "p": None}
    starts = np.random.default_rng(seed).integers(len(a), size=(reps, (len(a) + block - 1) // block))
    n, tail = divmod(len(a), block)
    sums = np.r_[0.0, np.r_[a, a[:block]].cumsum()]
    total = (sums[starts[:, :n] + block] - sums[starts[:, :n]]).sum(1)
    if tail:
        total += sums[starts[:, -1] + tail] - sums[starts[:, -1]]
    values = total / len(a)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {
        "mean": float(a.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "lower_simultaneous": float(np.quantile(values, 0.05 / comparisons)),
        "p": float((1 + np.sum(values - a.mean() >= a.mean())) / (reps + 1)),
    }


def holm(p):
    p = np.asarray(p, float)
    ind = p.argsort()
    out = np.empty_like(p)
    out[ind] = np.minimum(1, np.maximum.accumulate(p[ind] * np.arange(len(p), 0, -1)))
    return out
