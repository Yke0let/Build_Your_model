"""Relecture autonome des archives K8 et classiques. Ne dépend pas du code de calcul V4."""

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit

A = Path("artifacts/v4_motifs")
W = Path("reports/v4_motifs")
DAY = 86400
CAL = 1640995200
TEST = 1672531200
LOCK = 1735689600


def load(path):
    return json.loads(path.read_text())


def descriptor(p):
    parts = []
    for width in [5, 60, 240]:
        z = p[-20 * width :].reshape(20, width, 4)
        o, h, l, c = z[:, 0, 0], z[:, :, 1].max(1), z[:, :, 2].min(1), z[:, -1, 3]
        parts.extend(
            np.array([c - o, h - np.maximum(o, c), np.minimum(o, c) - l, (c - o[0]) / np.sqrt(20)])
            / max(1, np.sum(h - l) / 20)
        )
    return np.asarray(parts).ravel()


def probability(v, d):
    a = d["train"]
    b = d["cal"]
    score = (v - a["mean"]) / a["scale"] @ a["beta"] + a["intercept"]
    return expit(score * b["beta"] + b["intercept"])


def recompute(run):
    r = A / run
    q = load(A / "quarantine.json")
    start = q["boundaries"][1]["blocked"][1]
    low, high = q[run]["blocked"]
    m = pd.read_parquet(r / "m1.parquet", filters=[("t", ">=", TEST), ("t", "<", LOCK)])
    t = m.t.to_numpy()
    prices = m[["o", "h", "l", "c"]].to_numpy()
    assert np.all((t > start) & ((t < low) | (t > high)))
    params = next(
        p for f in (r / "scores/shards/simple").glob("*.json") if "pilot_y_20160_1" in (p := load(f))
    )
    with np.load(A / "pilot" / run / "parametres.npz") as f:
        means, std, centres = f["means"], f["scale"], f["centres"]
    rows = []
    for j in np.flatnonzero(t % 14400 == 0):
        if j < 10080 or j + 20161 >= len(t):
            continue
        if t[j + 20161] - t[j - 10080] != 30241 * 60:
            continue
        past = prices[j - 10080 : j + 1, :]
        future = prices[j + 2 : j + 20162, :]
        standardized = (descriptor(past) - means) / std
        family = ((centres - standardized) ** 2).sum(1).argmin()
        v = np.diff(np.log(past[:, 3]))
        x = np.array(
            [
                1600000 / past[-1, 3],
                np.sqrt(np.sum(v[-1440:] ** 2)),
                np.sqrt(np.sum(v**2)),
                np.log(past[-1, 3] / past[-1441, 3]),
            ]
        )
        for d in [-1, 1]:
            base = probability(x, params[f"ctx_y_20160_{d}"])
            mod = params[f"pilot_y_20160_{d}"]
            z = np.r_[x, np.equal(mod["classes"], family)]
            pred = probability(z, mod["model"])
            favorable = (future[:, 1 if d > 0 else 2] - future[0, 0]) * d
            y = int(favorable.max() > 1600000)
            rows.append([t[j], d, y, family, base, pred, (pred - y) ** 2 - (base - y) ** 2])
    rebuilt = pd.DataFrame(rows, columns=["t", "side", "y", "family", "p_ctx", "p", "delta"])
    baseline = pd.read_parquet(
        r / "evaluation.parquet",
        filters=[("method", "=", "pilot"), ("complete", "=", True), ("eligible", "=", True)],
        columns=["t", "side", "y", "family", "p_ctx", "p"],
    )
    x = rebuilt.merge(baseline, on=["t", "side", "family", "y"], validate="1:1")
    assert len(x) == len(rebuilt) == len(baseline)
    gap = max(abs(x.p_x - x.p_y).max(), abs(x.p_ctx_x - x.p_ctx_y).max())
    assert gap < 1.0e-12
    daily = rebuilt.groupby(rebuilt.t // DAY).delta.mean()
    expected = pd.read_csv(W / "validation.csv")
    expected = expected.query(
        "year==0 and side==0 and run==@run and minutes==20160 and target=='y' and method=='pilot' and candidate=='p' and reference=='p_ctx'"
    )
    checks = {}
    for row in expected.itertuples():
        span = row.block_days
        blocks = []
        for a, b in [(start // DAY + 1, low // DAY), (high // DAY + 1, LOCK // DAY)]:
            for lt in range(a, b, span):
                blocks.append(daily.loc[lt : min(b, lt + span) - 1].to_numpy())
        rng = np.random.default_rng(42)
        draws = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), 2000)
        values = np.asarray([v.sum() for v in blocks])
        n = np.array([len(v) for v in blocks])
        sims = [math.fsum(w * values) / (w @ n) for w in draws if w @ n]
        lo, hi = np.percentile(sims, [2.5, 97.5])
        sums = values[n > 0]
        p = np.mean(
            [
                abs(sign @ sums) >= abs(sums.sum()) - 1.0e-14
                for sign in itertools.product([1, -1], repeat=len(sums))
            ]
        )
        np.testing.assert_allclose(
            [daily.mean(), lo, hi, p], [row.effect, row.lo, row.hi, row.p], atol=1e-12, rtol=0
        )
        checks[span] = {"lo": lo, "hi": hi, "p": p}
    assert len(checks) == 3
    return {
        "dates": len(x) // 2,
        "days": len(daily),
        "max_gap": float(gap),
        "effect": daily.mean(),
        "blocks": checks,
    }


@njit(cache=True)
def exact_window(x, bank):
    """Programmation dynamique indépendante. Aucun abandon ou borne."""
    width = len(x)
    cost = np.empty((width + 1, width + 1))
    cost[:] = np.inf
    cost[0, 0] = 0.0
    dist = np.zeros(len(bank))
    for k in range(len(bank)):
        for i in range(width):
            for j in range(max(0, i - 4), min(width, i + 5)):
                cost[i + 1, j + 1] = (bank[k, j] - x[i]) ** 2 + min(
                    cost[i + 1, j], cost[i, j + 1], cost[i, j]
                )
        dist[k] = np.sqrt(cost[width, width])
    return dist


def classic_audit(run):
    root = A / run
    data = root / "classic"
    raw = np.load(root / "scales/H4.npy", mmap_mode="r")[:, :, -1]
    grid = pd.read_parquet(root / "grid.parquet")
    stamps = grid.t.to_numpy()
    assigns = pd.read_parquet(data / "assign.parquet")
    assert assigns.method.nunique() == 30 and len(assigns) == len(grid) * 30
    assert (assigns.ref_t < CAL).all() and not assigns.duplicated(["method", "t"]).any()
    candidates = pd.read_csv(data / "candidates.csv")
    assert (candidates.paired + 20161 * 60 < 1616371200).all()
    assert (candidates.source + 20161 * 60 < 1616371200).all()
    assert ((candidates.source - candidates.paired).abs() > 20161 * 60 + candidates.prefix * 14400).all()
    assert candidates.groupby("method").size().max() <= 128 and candidates.selected.sum() == 12
    loc = pd.read_parquet(data / "locations.parquet")
    assert (loc.window_end <= loc.t).all() and (loc.start >= loc.prefix_start).all()
    assert (loc.source < CAL).all() and (loc.available_at == loc.t).all()
    counts = {"dtw": 0, "matrix": 0, "density": 0, "shapelets": 0, "candidates": len(candidates)}
    for length in [5, 10, 20, 50, 100, 200]:
        profiles = pd.read_parquet(data / str(length) / "profiles.parquet")
        known = profiles[profiles.n > 0]
        for column in ["dtw_t", "matrix_t"]:
            assert (known[column] < CAL).all()
            assert (known[column] + 20161 * 60 < known.start).all()
        valid = raw[:, -length] > 0
        choices = raw[valid, -length:].astype(float)
        z = (choices - choices.mean(1, keepdims=True)) / choices.std(1, keepdims=True)
        ts = stamps[valid]
        bank = z[ts < CAL]
        test = z[ts >= TEST]
        assert np.array_equal(profiles.t, ts)
        for j in np.linspace(len(z) - len(test), len(z) - 1, 6, dtype=int):
            row = profiles.iloc[j]
            # Évaluation ultérieure. Tous les préfixes de découverte ont mûri.
            scores = np.linalg.norm(bank - z[j], axis=1)
            dtw = exact_window(z[j], bank)
            assert row.matrix_t == ts[scores.argmin()] and row.dtw_t == ts[dtw.argmin()]
            np.testing.assert_allclose(
                [scores.min(), dtw.min()], [row.matrix_distance, row.dtw_distance], atol=1.0e-10
            )
            counts["dtw"] += 1
            counts["matrix"] += 1
        med = pd.read_csv(data / str(length) / "density.csv")
        code = np.full(len(test), -1)
        best = np.full(len(test), np.inf)
        for m in med[med.code >= 0].itertuples():
            assert m.ref_t < CAL
            distances = np.linalg.norm(test - z[np.searchsorted(ts, m.ref_t)], axis=1)
            hit = (distances <= m.radius) & (distances < best)
            code[hit] = m.code
            best[hit] = distances[hit]
        expected = assigns[
            (assigns.method == f"hdbscan_H4_{length}") & (assigns.t >= TEST) & (assigns.family != -2)
        ]
        np.testing.assert_array_equal(expected.family, code)
        counts["density"] += len(code)
        for side in ["up", "down"]:
            method = f"shape_{side}_H4_{length}"
            cand = candidates[(candidates.method == method) & candidates.selected].iloc[0]
            origin = z[np.searchsorted(ts, cand.source)]
            sample = loc[(loc.method == method) & (loc.t >= TEST)].iloc[::157]
            for example in sample.itertuples():
                j = np.searchsorted(stamps, example.t)
                windows = np.lib.stride_tricks.sliding_window_view(raw[j, -int(cand.prefix) :], length)
                windows = (windows - windows.mean(1, keepdims=True)) / windows.std(1, keepdims=True)
                d = np.linalg.norm(windows - origin, axis=1)
                expected = example.prefix_start + int(d.argmin()) * 14400
                assert expected == example.start and example.presence == (d.min() <= cand.threshold)
                counts["shapelets"] += 1
    return counts


if __name__ == "__main__":
    from vol25.core import save

    result = {r: {"contrast": recompute(r), "classic": classic_audit(r)} for r in ["main", "wide"]}
    save(A / "stats/reproduction.json", result)
    print(result)
