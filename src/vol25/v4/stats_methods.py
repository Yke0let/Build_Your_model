"""Contrastes Brier à poids journalier. Les effets négatifs favorisent le candidat."""

import numpy as np
import pandas as pd

from .paths import A, H
from .stats_blocks import DAY, LENGTHS, NA, Blocks

FUSION = "deep_fusion_42"


def curves(y, p):
    """Précision moyenne en présence d'ex-aequo, et fréquence à seuil 0,5."""
    if not len(y):
        return {"ap": NA, "precision": NA, "recall": NA, "ece": NA, "alerts": 0, "false": 0}
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    ps = p[order]
    cut = np.flatnonzero(np.r_[np.diff(ps) != 0, True])
    tp = ys.cumsum()[cut]
    ap = float((np.diff(np.r_[0, tp]) @ (tp / (1 + cut))) / tp[-1]) if tp[-1] else NA
    a = p >= 0.50
    calibration = np.bincount(np.minimum((10 * p).astype(int), 9), weights=p - y)
    hits = y[a].sum()
    return {
        "ap": ap,
        "precision": float(hits / a.sum()) if a.any() else NA,
        "recall": float(hits / y.sum()) if y.sum() else NA,
        "ece": np.abs(calibration).sum() / len(y),
        "alerts": a.sum(),
        "false": a.sum() - hits,
    }


def comparisons(run, method, z, target="y", minutes=20160, fusion=None):
    """Une observation par t et par sens, une ligne commune par date complète."""
    x = z.sort_values(["t", "side"])
    t = x.t.to_numpy().reshape(-1, 2)
    sides = x.side.to_numpy().reshape(-1, 2)
    if not ((sides == [-1, 1]).all() and (t[:, 0] == t[:, 1]).all() and np.all(np.diff(t[:, 0]) > 0)):
        raise ValueError("Dénominateurs directionnels distincts")
    y = x[f"{target}_{minutes}"].to_numpy().reshape(-1, 2)
    mask = ((x.observed.to_numpy() >= minutes) & x.eligible.to_numpy()).reshape(-1, 2)
    mask = (mask & np.isin(y, [0, 1, 2])).all(axis=1)
    t = t[mask, 0]
    y = (y[mask] == 1).astype(float)
    pp = {k: x[k].to_numpy().reshape(-1, 2)[mask] for k in ["p", "p_family", "p_ctx", "p_freq"]}
    tests = [("p", "p_ctx"), ("p_family", "p_ctx")]
    if method == "pilot":
        tests += [("p_ctx", "p_freq"), ("p", "p_freq"), ("p_family", "p_freq")]
    if method.startswith(FUSION + "_") and fusion is not None:
        assert np.array_equal(fusion.t.to_numpy(), x.t.to_numpy())
        pp["fusion"] = fusion.p.to_numpy().reshape(-1, 2)[mask]
        tests.append(("p", "fusion"))
    if any(not (np.isfinite(p) & (p >= 0) & (p <= 1)).all() for p in pp.values()):
        raise ValueError("Probabilité manquante ou hors domaine")
    y24 = t >= 1704067200
    for year, keep in [(0, np.ones(len(t), bool)), (2023, ~y24), (2024, y24)]:
        day, idx, counts = np.unique(t[keep] // DAY, return_inverse=True, return_counts=True)
        boots = {k: Blocks.build(run, day * DAY, k) for k in LENGTHS} if len(day) else {}
        for side in (-1, 0, 1):
            cols = [0, 1] if not side else [int(side == 1)]
            outcomes = y[keep][:, cols]

            def avg(v, idx=idx, counts=counts):
                return np.bincount(idx, weights=v.mean(1), minlength=counts.size) / counts

            score = {}
            metric = {}
            for name, v in pp.items():
                pv = v[keep][:, cols]
                score[name] = avg((pv - outcomes) ** 2)
                metric[name] = curves(outcomes.ravel(), pv.ravel())
            for candidate, reference in tests:
                first, second = score[candidate], score[reference]
                delta = first - second
                common = dict(
                    run=run,
                    method=method,
                    target=target,
                    minutes=minutes,
                    year=year,
                    side=side,
                    candidate=candidate,
                    reference=reference,
                    n=keep.sum(),
                    days=len(day),
                    hits=outcomes.sum(),
                    rate=avg(outcomes).mean() if len(day) else NA,
                    brier=first.mean() if len(day) else NA,
                    base_brier=second.mean() if len(day) else NA,
                    effect=delta.mean() if len(day) else NA,
                    **metric[candidate],
                )
                for length in LENGTHS:
                    primary = (
                        run,
                        method,
                        target,
                        minutes,
                        year,
                        side,
                        candidate,
                        reference,
                        length,
                    ) == ("main", "pilot", "y", 20160, 0, 0, "p", "p_ctx", 56)
                    info = boots[length].effect(delta) if len(day) else {"blocks": 0, "p": NA}
                    yield dict(**common, block_days=length, primary=primary, **info)


def secondary(run, pilot):
    h = pd.read_parquet(A / run / "scores/horizons.parquet")
    labels = pilot[
        ["t", "side", "observed", "eligible"] + [f"{q}_{k}" for q in ["y", "race"] for k in H]
    ]
    for q in ["y", "race"]:
        for k in H:
            a = h[(h.target == q) & (h.minutes == k)]
            x = labels.merge(a, on=["t", "side"], validate="1:1")
            if len(x) != len(labels):
                raise ValueError("Horizon incomplet")
            if q == "y" and k == 20160:
                np.testing.assert_array_equal(pilot.p, x.p)
                continue
            yield from comparisons(run, "pilot", x, q, k)


def quality(run, method, x):
    """Courbes par décile, fréquence observée et performances par sous-groupe V3."""
    sub = x[x.full]
    v3 = []
    bins = []
    for side in [-1, 1]:
        d = sub[sub.side == side]
        for group in ["all", "absent", "accepted", "refused", "silence", "oppose"]:
            if group == "all":
                s = d
            elif group in ["silence", "oppose"]:
                s = d[d.v3_reason == group]
            else:
                s = d[d.v3 == group]
            y = s.y.to_numpy(float)
            p = s.p.to_numpy(float)
            p0 = s.p_ctx.to_numpy(float)
            row = dict(
                run=run,
                method=method,
                side=side,
                group=group,
                n=len(y),
                rate=s.y.mean(),
                mean_p=s.p.mean(),
                hits=y.sum(),
                brier=np.mean((p - y) ** 2) if len(y) else NA,
                base_brier=np.mean((p0 - y) ** 2) if len(y) else NA,
                **curves(y, p),
            )
            v3.append(row)
        for name in ["p", "p_family"] + (["p_freq", "p_ctx"] if method == "pilot" else []):
            vals = d[name].to_numpy(float)
            code = np.minimum((vals * 10).astype(int), 9)
            for k in range(10):
                use = code == k
                bins.append(
                    {
                        "run": run,
                        "method": method,
                        "side": side,
                        "candidate": name,
                        "lower": k / 10,
                        "upper": (k + 1) / 10,
                        "n": use.sum(),
                        "mean_p": vals[use].mean() if use.any() else NA,
                        "rate": d.y.to_numpy()[use].mean() if use.any() else NA,
                    }
                )
    return v3, bins
