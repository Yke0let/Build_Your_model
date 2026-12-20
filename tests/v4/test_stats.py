"""Tests unitaires et de cohérence des preuves statistiques."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from vol25.v4.paths import RUNS, A, W, read
from vol25.v4.stats_blocks import (
    DAY,
    DRAWS,
    Blocks,
    calendar,
    draws,
    effective,
    holm,
    locate,
    paired_p,
    spans,
)
from vol25.v4.stats_methods import comparisons, curves
from vol25.v4.stats_pairs import gross_match, nearest, separated


@pytest.mark.parametrize("n", [2, 3, 6, 7, 9, 12])
def test_signs(n):
    v = np.random.default_rng(n).integers(-3, 4, n)
    expected = np.mean([abs(s @ v) >= abs(v.sum()) for s in product([-1, 1], repeat=n)])
    assert expected == paired_p(v)
    assert paired_p(np.ones(n)) == 2 ** (1 - n)


def test_missing():
    assert paired_p([0, 0]) == 1
    with pytest.raises(ValueError):
        paired_p([np.nan, 0])
    with pytest.raises(ValueError):
        holm([1.1])
    np.testing.assert_allclose(holm([0.02, 0.08, 0.01, np.nan]), [0.04, 0.08, 0.03, np.nan])


def test_blocks():
    b = calendar(10, 22, 35, 50, 7)
    np.testing.assert_array_equal(b, [(10, 17), (17, 22), (35, 42), (42, 49), (49, 50)])
    np.testing.assert_array_equal(locate([10, 16, 17, 21, 35, 49], b), [0, 0, 1, 1, 2, 4])
    for bad in [[9], [23], [32], [50]]:
        with pytest.raises(ValueError):
            locate(bad, b)
    assert effective(np.ones(3)) == 3 and effective(np.array([1, 9])) < 2
    assert np.all(draws(5).sum(axis=1) == 5) and len(draws(5)) == DRAWS


@pytest.mark.parametrize("run", RUNS)
def test_quarantine(run):
    lower, upper = read(A / "quarantine.json")[run]["blocked"]
    for k in [28, 56, 84]:
        windows = spans(run, k)
        assert ((windows[:, 1] * DAY <= lower) | (windows[:, 0] * DAY > upper)).all()
    days = spans(run, 56)[:4, 0]
    blocks = Blocks.build(run, days * DAY, 56)
    row = blocks.effect(np.array([0.04, 0.04, 0.04, 0.04]))
    assert row["lo"] == pytest.approx(0.04) and row["hi"] == pytest.approx(0.04)
    assert row["p"] == 0.125
    xx = blocks.family(np.array([0, 1]), np.array([3, 3]), np.array([0, 1, 0, 1]))
    assert xx["control_blocks"] == 1 and np.isnan(xx["lift_lo"])


def test_matching():
    d = np.array([[np.inf, 5, 2, 3], [5, np.inf, 1, 9], [2, 1, np.inf, 8], [3, 9, 8, np.inf]])
    f = np.array([1, 2, 1, -2])
    y = np.array([1, 0, 0, 1])
    indices, cost = nearest(d, f)
    np.testing.assert_array_equal(indices, [1, 2, 1, -1])
    np.testing.assert_array_equal(cost, [5, 1, 1, np.nan])
    opp, _ = nearest(d, f, y)
    np.testing.assert_array_equal(opp, [2, -1, 0, -1])
    np.testing.assert_array_equal(gross_match({"dist": d, "order": np.argsort(d)}, f), indices)
    assert np.all(nearest(d, np.ones(4))[0] == -1)


def test_matching_batches():
    rng = np.random.default_rng(17)
    d = rng.random((80, 80))
    d[:, ::3] = np.inf
    for k in [0, 1, 40, 80]:
        f = np.ones(80)
        f[:k] = 0
        idx = gross_match({"dist": d, "order": np.argsort(d)}, f)
        np.testing.assert_array_equal(idx, nearest(d, f)[0])


def test_alert():
    t = np.array([0, 1, 14 * DAY - 1, 14 * DAY, 14 * DAY + 1, 29 * DAY])
    np.testing.assert_array_equal(separated(t, np.ones(6, bool)), [1, 0, 0, 1, 0, 1])
    with pytest.raises(ValueError):
        separated(t[::-1], np.zeros(6, bool))


def test_pr():
    y = np.array([1, 0, 1, 0, 1, 0])
    p = np.array([0.5, 0.3, 0.5, 0.6, 0.2, 0.3])
    row = curves(y, p)
    assert row["ap"] == pytest.approx(average_precision_score(y, p))
    assert row["precision"] == row["recall"] == 2 / 3
    assert np.isnan(curves(np.zeros_like(y), p)["ap"])


def test_paired_days():
    first = spans("main", 56)[0, 0]
    frame = pd.DataFrame(
        {
            "t": np.repeat((first + np.array([0, 0, 1])) * DAY + [0, 14400, 0], 2),
            "side": [-1, 1] * 3,
            "y_20160": [1, 1, 1, 1, 1, 0],
            "p": [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            "eligible": True,
            "observed": 20160,
            "p_ctx": 1.0,
            "p_freq": 0.5,
            "p_family": 0.7,
        }
    )
    primary = lambda f: next(r for r in comparisons("main", "pilot", f) if r["primary"])
    assert primary(frame)["effect"] == pytest.approx(0.0)
    frame.loc[5, "y_20160"] = 1
    assert primary(frame)["effect"] == pytest.approx(0.5)
    frame.loc[5, "observed"] = 20159
    assert primary(frame)["effect"] == pytest.approx(0.0)
    assert primary(frame)["n"] == 2
    with pytest.raises(ValueError):
        primary(pd.concat([frame, frame]))


@pytest.mark.skipif(
    not (W / "familles.csv").exists(), reason="Nécessite les résultats historiques locaux"
)
def test_artifacts():
    fam = pd.read_csv(W / "familles.csv")
    val = pd.read_csv(W / "validation.csv")
    blocks = pd.read_csv(W / "stats_intervalles.csv")
    assert (fam.hits + fam.failures == fam.n).all()
    assert (fam.matched + fam.unmatched == fam.n).all()
    assert (fam.lower.dropna() <= fam.upper.dropna()).all()
    assert (fam.n <= fam.denom).all()
    assert val.primary.sum() == 1 and val[val.primary].p_holm.isna().all()
    assert val.tests.nunique() == 1 and val.tests.iloc[0] == len(val.p.dropna()) - 1 + len(
        blocks.p.dropna()
    )
    assert not (val.significant & ~val.primary & (val.p_holm > 0.05)).any()
    assert ((val.effect - (val.brier - val.base_brier)).abs().dropna() < 1e-12).all()
    assert val.method.nunique() == 213
    for run in RUNS:
        x = pd.read_parquet(
            W / "occurrences.parquet", filters=[("run", "=", run), ("method", "=", "pilot")]
        )
        for side, q in x.groupby("side"):
            assert len(q) == fam.query('method=="pilot" and run==@run and side==@side').total.sum()
            z = q[q.match_t >= 0]
            copied = q.set_index("t").loc[z.match_t]
            assert (copied.family.to_numpy() != z.family.to_numpy()).all()
            assert (copied.y.to_numpy() == z.match_y.to_numpy()).all()
            assert (copied.regime.to_numpy() == z.regime.to_numpy()).all()
            assert (abs(z.t - z.match_t) >= 14 * DAY).all()
            opp = q[q.opposite_t >= 0]
            copied = q.set_index("t").loc[opp.opposite_t]
            assert (copied.family.to_numpy() == opp.family.to_numpy()).all()
            assert (copied.y.to_numpy() != opp.y.to_numpy()).all()
