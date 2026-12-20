"""Recette de non-anticipation et témoins artificiels isolés."""

import hashlib

import numpy as np
import pandas as pd

from V4_VOL25 import pilote

from .paths import FEATURES, RUNS, TEST, A, csv, epoch, save
from .predict import FOLDS, model
from .simple import assignment
from .source import admissible, build, cuts


def assert_timing(t, available):
    if np.any(available > t):
        raise ValueError("Information future injectée")


def controls():
    # Données i.i.d. indépendantes et injection d'une configuration de trois corps.
    rng = np.random.default_rng(42)
    n = 56000
    v = rng.normal(size=(n, 5))
    pattern = np.all(v[:, :3] > 0, axis=1)
    u = rng.random(n)
    truth = (u < np.where(pattern, 0.97, 0.15)).astype(float)
    null = (u < 0.25).astype(float)
    tr = np.arange(n) < 28000
    blocks = truth[~tr].reshape(-1, 56)
    cases = {
        "null": null,
        "injected": truth,
        "permuted": np.r_[truth[tr], blocks[rng.permutation(len(blocks))].ravel()],
        "shifted": np.r_[truth[tr], np.roll(truth[~tr], 1)],
    }
    result = {}
    for k, y in cases.items():
        p, _ = model(tr, y, np.column_stack([v, pattern]), 0.1, 0.5)
        gain = np.mean((y[tr].mean() - y[~tr]) ** 2 - (p[~tr] - y[~tr]) ** 2)
        result[k] = gain
    assert result["injected"] > 0.04 and max(result[k] for k in ["null", "permuted", "shifted"]) < 0.002
    leak = np.arange(n)
    try:
        assert_timing(leak, leak + 1)
    except ValueError:
        result["leak_rejected"] = True
    else:
        raise AssertionError
    return result


def mutation():
    n = 50000
    t = epoch("2021-04-01") + np.arange(n) * 60
    intervals = [(t[20000], t[24999])]
    rng = np.random.default_rng(42)
    v = 50000000 + rng.integers(-100, 101, n).cumsum()
    p = np.column_stack([v, v + 100, v - 100, v + 5])
    allowed = admissible(t, intervals)
    altered = p.copy()
    altered[~allowed] = 10**12

    def digest(px):
        m, g = build(t[allowed], px[allowed], intervals)
        y = g[g.prefix20]
        x = np.stack([pilote.descriptor(px[allowed][i - 4799 : i + 1]) for i in y.i])
        f, scaler, km = pilote.learn(x, np.full(len(x), "decouverte"))
        return hashlib.sha256(
            b"".join(
                a.tobytes()
                for a in [
                    m[list("ohlc")].values,
                    x,
                    scaler.mean_,
                    km.cluster_centers_,
                    f,
                    g[FEATURES].values,
                ]
            )
        ).hexdigest()

    a, b = digest(p), digest(altered)
    assert a == b
    return a


def audit(run):
    root = A / run
    g = pd.read_parquet(root / "grid.parquet")
    with np.load(root / "m1.npz") as f:
        t = f["time"] * 60
        p = f["ohlc_cents"]
    assert admissible(t, cuts(run)).all()
    assert_timing(g.t.to_numpy(), t[g.i])
    for a, b in cuts(run):
        assert not ((g.eligible) & (g.context_start <= b) & (g.t + 20161 * 60 >= a)).any()
    keep = g[g.eligible & (g.t >= TEST)]
    assert not keep.empty
    sample = keep.iloc[np.linspace(0, len(keep) - 1, 6, dtype=int)]
    params = np.load(A / "pilot" / run / "parametres.npz")
    weights = [params[k] for k in ["means", "scale", "centres"]]
    # Six extraits réels. Sonde d'un changement violent de la première barre future.
    for row in sample.itertuples():
        idx = row.i
        lo = idx - 10080
        obs = t[lo : idx + 500]
        hist = p[lo : idx + 500].copy()
        alt = hist.copy()
        alt[10081:] += 10**9
        values = []
        for tx, px in [(obs, hist), (obs, alt), (obs[:10081], hist[:10081])]:
            _, z = build(tx, px, cuts(run))
            z = z[z.t == row.t]
            np.testing.assert_allclose(
                z[FEATURES].values, g.loc[g.t == row.t, FEATURES].values, rtol=1e-14
            )
            desc = pilote.descriptor(px[10081 - 4800 : 10081])
            f, _ = assignment(
                desc[None, :], np.array([row.t]), np.array([True]), np.array([False]), "pilot", weights
            )
            values.append((int(f.family.iloc[0]), float(f.distance.iloc[0])))
        assert len(set(values)) == 1
    oof = pd.read_parquet(root / "scores/oof.parquet")
    assert (oof.t - 10081 * 60 >= oof.start).all() and (oof.t + 20161 * 60 < oof.end).all()
    assert (oof.last_train + 20161 * 60 < oof.start).all()
    ep = (
        pd.read_parquet("artifacts/v3_vol25/stats/episodes.parquet")
        .groupby("cluster")
        .agg({"episode": "min", "last": "max"})
    )
    for cut in FOLDS[:-1]:
        assert not ((ep.episode <= cut) & (ep["last"] >= cut)).any()
    return {
        "allowed": len(t),
        "earliest": t[0],
        "latest": t[-1],
        "truncated_and_altered": sample.t.tolist(),
        "folds": int(oof.start.nunique()),
        "oof_dates": int(oof.t.nunique()),
    }


def calendar_controls(root):
    f = pd.read_parquet(root / "evaluation.parquet", filters=[("method", "=", "pilot")])
    f = f.loc[f.eligible & f.complete].sort_values(["t", "side"]).copy()
    f["day"] = f.t // 86400
    rows = []
    for d in [-1, 1]:
        j = f[f.side == d].copy()
        for gap in [1, 6, 84]:
            shifted = j.set_index("t").p.reindex(j.t.to_numpy() - 14400 * gap).to_numpy()
            prev = j.set_index("t").segment.reindex(j.t.to_numpy() - 14400 * gap).to_numpy()
            use = np.isfinite(shifted) & (prev == j.segment.to_numpy())
            if use.any():
                rows.append(
                    {
                        "side": d,
                        "delay_h4": gap,
                        "n": use.sum(),
                        "original": ((j.y[use] - j.p[use]) ** 2).mean(),
                        "delayed": ((j.y[use] - shifted[use]) ** 2).mean(),
                    }
                )
    return rows


def main():
    save(A / "synthetic/controls.json", {"cases": controls(), "quarantine_hash": mutation()})
    save(A / "checks/temporal.json", {r: audit(r) for r in RUNS})
    csv(
        A / "checks/delay.csv",
        pd.DataFrame([dict(run=r, **s) for r in RUNS for s in calendar_controls(A / r)]),
    )


if __name__ == "__main__":
    main()
