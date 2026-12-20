"""Revue externe du lot 5 depuis les tables V4. Aucun import de production ni réajustement."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

A = Path("artifacts/v4_motifs")
W = Path("reports/v4_motifs")
END = 1735689600
DAY = 86400
GAP = 14 * DAY


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0, equal_nan=True)


def multiplicity(val):
    table = pd.read_csv(W / "stats_intervalles.csv")
    z = pd.concat([val[~val.primary], table], ignore_index=True)
    assert val.primary.sum() == 1 and val.loc[val.primary, "p_holm"].isna().all()
    assert z.loc[z.p.isna(), "p_holm"].isna().all()
    valid = z[z.p.notna()].sort_values("p")
    m = len(valid)
    prev = 0.0
    expected = []
    for rank, p in enumerate(valid.p):
        prev = max(prev, min(1, (m - rank) * p))
        expected.append(prev)
    equal(expected, valid.p_holm)
    assert (z.tests == m).all() and (z.significant == (z.p_holm <= 0.05)).all()
    print("Holm", m, "indisponibles", len(z) - m, "rejets", int(z.significant.sum()))


def summarize(run, rows):
    fam = pd.read_csv(W / "familles.csv")
    key = ["method", "side", "family"]
    expected = fam[fam.run == run].set_index(key)
    total = rows.groupby(key).size().reindex(expected.index, fill_value=0)
    equal(total, expected.total)
    f = rows[rows.full].copy()
    f["paired"] = f.match_t >= 0
    f["pairdiff"] = (f.y - f.match_y).where(f.paired)
    f["false_uniq"] = f.alert_unique & (f.y == 0)
    actual = f.groupby(key).agg(
        n=("t", "size"),
        hits=("y", "sum"),
        matched=("paired", "sum"),
        lift=("pairdiff", "mean"),
        false_unique=("false_uniq", "sum"),
    )
    for col in ("n", "hits", "matched", "false_unique"):
        equal(actual[col].reindex(expected.index, fill_value=0), expected[col])
    equal(actual.lift.reindex(expected.index), expected.lift)
    print(
        run,
        "lignes",
        len(rows),
        "suivis",
        len(f),
        "témoins",
        int(f.paired.sum()),
        "sans témoin",
        int((~f.paired).sum()),
        "familles directionnelles",
        len(expected),
    )


def verify_links(run, rows, grid):
    g = grid[(grid.part == "test") & grid.eligible]
    past = grid[(grid.part == "train") & grid.eligible]
    reg = np.zeros(len(g), int)
    for name in ("price", "vol7"):
        lo, hi = past[name].quantile([1 / 3, 2 / 3])
        reg = 3 * reg + (g[name].to_numpy() >= lo) + (g[name].to_numpy() >= hi)
    variables = ["ratio", "vol24", "vol7", "trend24"]
    z = ((g[variables] - past[variables].mean()) / past[variables].std(ddof=0)).to_numpy()
    t = g.t.to_numpy()
    cost = squareform(pdist(z))
    cost[(abs(t[:, None] - t) < GAP) | (reg[:, None] != reg)] = np.inf
    subset = rows[rows.eligible].sort_values(["method", "side", "t"])
    assert (rows.full == (rows.eligible & rows.complete)).all()
    assert (rows.loc[~rows.full, ["match_t", "opposite_t"]] == -1).all().all()
    assert (rows.loc[~rows.eligible, "risk_t"] == -1).all()
    valid = subset.full.to_numpy()[: len(g)]
    dist = cost[np.ix_(valid, valid)]
    times = t[valid]
    candles = np.load(A / run / "scales/H4.npy", mmap_mode="r")[g.index[valid], -20:, :].astype(float)
    scale = np.maximum(1, (candles[:, :, 1] - candles[:, :, 2]).mean(1))
    shape = ((candles - candles[:, 0:1, 0:1]) / scale[:, None, None]).reshape(len(times), -1)
    visual = squareform(pdist(shape))
    visual[abs(times[:, None] - times) < GAP] = np.inf
    risk_count = 0
    for (method, side), x in subset.groupby(["method", "side"]):
        assert np.array_equal(x.t, t) and np.array_equal(x.regime, reg)
        assert np.array_equal(x.full, valid)
        allfam = x.family.to_numpy()
        if method == "pilot":
            pre = np.where(
                (allfam[:, None] != allfam) & (allfam[:, None] != -2) & (allfam != -2), cost, np.inf
            )
            assert np.array_equal(x.risk_t, np.where(np.isfinite(pre.min(1)), t[pre.argmin(1)], -1))
            risk_count += len(x)
        b = x.loc[valid]
        f = allfam[valid]
        y = b.y.to_numpy()
        exists = (f[:, None] != -2) & (f != -2)
        candidate = np.where(exists & (f[:, None] != f), dist, np.inf)
        j = candidate.argmin(1)
        defined = np.isfinite(candidate.min(1))
        assert np.array_equal(b.match_t, np.where(defined, times[j], -1))
        assert np.array_equal(b.match_y, np.where(defined, y[j], -1))
        equal(b.match_distance, np.where(defined, candidate.min(1), np.nan))
        pedagogical = np.where(exists & (f[:, None] == f) & (y[:, None] != y), visual, np.inf)
        j = pedagogical.argmin(1)
        assert np.array_equal(b.opposite_t, np.where(np.isfinite(pedagogical.min(1)), times[j], -1))
    print(
        run,
        "contrôles K8 avant censure",
        risk_count,
        "voisins opposés",
        int((subset.opposite_t >= 0).sum()),
    )


def calendar(run, rows, validation):
    q = json.loads((A / "quarantine.json").read_text())
    info = json.loads((A / "stats/summary.json").read_text())
    low, high = q[run]["blocked"]
    start = q["boundaries"][-1]["blocked"][1]
    d = rows[rows.full].copy()
    d["delta"] = (d.p - d.y) ** 2 - (d.p_ctx - d.y) ** 2
    daily = d.groupby([d.t // DAY, "method"]).delta.mean().unstack()
    assert daily.notna().all().all()
    draws = info["draws"]
    table = validation[
        (validation.run == run)
        & (validation.year == 0)
        & (validation.side == 0)
        & (validation.target == "y")
        & (validation.minutes == 20160)
        & (validation.candidate == "p")
        & (validation.reference == "p_ctx")
    ]
    for length in (28, 56, 84):
        blocks = info["blocks"][run][str(length)]
        counts = []
        sums = []
        seen = np.zeros(len(daily), int)
        for a, b in blocks:
            assert start < a * DAY < b * DAY <= END and (a * DAY > high or b * DAY <= low)
            assert b - a <= length
            keep = (daily.index >= a) & (daily.index < b)
            seen += keep
            counts.append(keep.sum())
            sums.append(daily.loc[keep].sum().values)
        assert (seen == 1).all()
        n = len(counts)
        sample = np.random.default_rng(42).multinomial(n, [1 / n] * n, draws)
        support = sample @ counts
        nz = support > 0
        effect = (sample[nz] @ sums) / support[nz, None]
        expected = table[table.block_days == length].set_index("method").loc[daily.columns]
        equal(expected.effect, daily.mean())
        equal(expected.blocks, np.count_nonzero(counts))
        equal(expected.effective, sum(counts) ** 2 / np.dot(counts, counts))
        equal(expected.valid_draws, nz.sum())
        equal(expected[["lo", "hi"]].values, np.percentile(effect, [2.5, 97.5], axis=0).T)
        print(
            run,
            length,
            len(expected),
            "contrastes",
            len(daily),
            "jours",
            np.count_nonzero(counts),
            "blocs",
            "effectif",
            round(sum(counts) ** 2 / np.dot(counts, counts), 3),
        )


def main():
    val = pd.read_csv(W / "validation.csv")
    multiplicity(val)
    for run in ("main", "wide"):
        columns = ["method", "side", "t", "eligible", "complete", "full", "y", "p", "p_ctx", "family", "match_t", "match_y", "match_distance", "opposite_t", "risk_t", "regime", "alert_unique"]
        rows = pd.read_parquet(
            W / "occurrences.parquet", columns=columns, filters=[("run", "=", run), ("t", "<", END)]
        )
        grid = pd.read_parquet(A / run / "grid.parquet", filters=[("t", "<", END)])
        assert len(rows) == grid.part.eq("test").sum() * 2 * rows.method.nunique()
        assert not rows.duplicated(["method", "side", "t"]).any()
        summarize(run, rows)
        verify_links(run, rows, grid)
        calendar(run, rows, val)


if __name__ == "__main__":
    main()
