"""Contrôles indépendants de la chaîne tabulaire, sans historique ni GPU."""

import numpy as np
import pandas as pd
import pytest

from V25_LAB_16000.vol25_v21.risks import incidence
from vol25.core import RESERVED
from vol25.data import ALL_SCALES
from vol25.v2 import native, tab
from vol25.v2 import tab_risk as risk


def test_columns_omit_dependencies():
    names = [f"{s}_{f}" for s in ALL_SCALES for f in native.FIELDS]
    names += [f"{s}_before_{e}" for s, e in native.ORDER]
    assert len(tab.columns(names, order=False)) == len(ALL_SCALES) * len(native.FIELDS)
    assert len(tab.columns(names, short=True)) == len(ALL_SCALES) * 6
    for scale in ALL_SCALES:
        cols = tab.columns(names, omit=scale)
        assert all(scale not in names[i].split("_") for i in cols)
        assert len(names) - len(cols) == len(native.FIELDS) + sum(scale in pair for pair in native.ORDER)


def test_mass_and_sampling():
    labels = np.array([1, 1, 1, 1, 0, 0, 0])
    groups = np.array([4, 4, 4, 5, -3, -3, -4])
    w = risk.weights(labels, groups)
    assert w[:3].sum() == w[3] == 2
    assert w[4:6].sum() == w[6] == 1.5
    np.testing.assert_equal(risk.sample_bank(groups), [1, 3, 5, 6])
    np.testing.assert_equal(risk.limited(np.arange(10), 3), [0, 4, 9])
    np.testing.assert_equal(
        tab.resolved(pd.DataFrame({"status": [0, 1, 2, -1, 3]}), np.arange(5), 5), [0, 1, 2]
    )


def test_regularized_model():
    x = np.column_stack([np.arange(8), np.ones(8)])
    y = np.arange(len(x)) > 4
    w = np.ones(len(y))
    _, fit, history = tab.select_linear(x, y, w, x, y)
    assert len(history) == 3
    assert np.all(np.diff(tab.linear_predict(fit, x)) > 0)
    model = tab.fit_linear(x, y & False, w)
    np.testing.assert_allclose(tab.linear_predict(model, x), 0.5 / 9)
    with pytest.raises(ValueError):
        tab.fit_linear(x[:0], y[:0], w[:0])


def test_rolling_cut_excludes_embargo_unresolved_and_groups():
    cutoff = 200 * tab.DAY
    t = cutoff + 60 * np.array([-50000, -46000, -45000, -42800, -41600, -40321, -40320, -900, -20, 0, 1])
    f = pd.DataFrame(
        {
            "label_end": t + 120,
            "status": np.array([0, 1, 0, -1, 2, 1, 1, 0, 0, 1, 1]),
            "episode": [-1, 71, -1, -1, -1, 66, 71, -1, -1, 96, 97],
        }
    )
    f.loc[2, "label_end"] = cutoff
    ix = tab.updating_rows(t, f, cutoff)
    np.testing.assert_equal(ix, [0, 4])
    f.loc[9:, ["label_end", "status", "episode"]] = [cutoff + 10, 1, 71]
    np.testing.assert_equal(tab.updating_rows(t, f, cutoff), ix)


def test_validate_fold_strict_boundaries():
    fold = {
        "train": np.array([0]),
        "valid": np.array([1]),
        "cal": np.array([2]),
        "tune": np.array([3]),
        "infer": np.arange(2, 6),
    }
    t = tab.DAY * (1 + np.arange(6) * 30)
    f = pd.DataFrame({"decision_time": t, "fill_time": t + 60, "label_end28": t + 120})
    tab.validate_fold(t, f, fold, 2023)
    with pytest.raises(ValueError, match="réservée"):
        tab.validate_fold(t + RESERVED, f, fold, 2023)
    with pytest.raises(ValueError, match="contiguë"):
        tab.validate_fold(t, f, dict(fold, infer=np.array([2, 3, 5])), 2023)
    f.loc[0, "label_end28"] = t[1]
    with pytest.raises(ValueError, match="Purge"):
        tab.validate_fold(t, f, fold, 2023)
    f.loc[0, "label_end28"] = t[0] + 120
    f.loc[1, "fill_time"] = t[1]
    with pytest.raises(ValueError, match="Purge"):
        tab.validate_fold(t, f, fold, 2023)


def test_aj_ties_censoring_and_mass_against_kit():
    rng = np.random.default_rng(30)
    grid = np.asarray(risk.HORIZONS)
    d = rng.choice(grid, 200)
    s = rng.choice(np.array([-1, 1, 2, 3]), len(d))
    s[d == grid[-1]] = 0
    ix = np.vstack([rng.choice(len(d), 12, replace=False) for _ in range(80)])
    actual = risk.aj_neighbors(ix, d, s, grid)
    risk.check_mass(actual)
    for ids, p in zip(ix, actual, strict=True):
        ref = incidence(d[ids], s[ids], grid, horizon=grid[-1])
        np.testing.assert_allclose(
            p, np.column_stack([ref.target_lower, ref.adverse_upper, ref.survival]), atol=1e-6
        )
    unsupported = risk.aj_neighbors(
        np.arange(3)[None], np.array([60, 60, 60]), np.array([1, 3, -1]), np.array([60, 61])
    )
    np.testing.assert_allclose(unsupported[0, 0], 1 / 3)
    assert np.isnan(unsupported[0, 1]).all()
    with pytest.raises(AssertionError):
        risk.check_mass(np.array([[[0.2, 0.7, 0.2]]]))
    with pytest.raises(AssertionError):
        risk.check_mass(np.array([[[0.5, 0.3, 0.2], [0.4, 0.5, 0.1]]]))


def fixture():
    x = np.random.default_rng(31).normal(size=(64, 6))
    t = np.arange(len(x)) * tab.DAY
    s = np.resize([0, 1, 2, 1, -1, 3, 2, 1], len(t))
    ep = np.where(s == 1, t, -1)
    d = np.resize([40320, 4000, 770, 900, 80, 9000, 900, 60], len(t))
    f = pd.DataFrame(
        {"decision_time": t, "status": s, "status28": s, "episode": ep, "episode28": ep, "duration28": d}
    )
    return x, f


@pytest.mark.parametrize("kind", ["knn", "kit_pair", "hazard"])
def test_previsions_unchanged_when_mutating_future(kind, tmp_path):
    x, f = fixture()
    ix, infer, cols = np.arange(40), np.arange(40, 64), np.arange(6)

    def run():
        if kind == "hazard":
            estimates, counts = risk.competing(x, infer, f, ix, cols, tmp_path, {})
            assert len(counts) == 7
            return estimates[:4], None
        estimates, audit = risk.neighbor(x, infer, f, ix, cols, kind, 56, 2, tmp_path, {})
        ids = np.load(tmp_path / f"{kind}_indices.npy")
        assert np.isin(ids, ix).all()
        assert audit["different_scores"] == 0 and audit["different_flags_at_half"] == 0
        assert audit["recall"] == 1
        return estimates[:4], ids[:4]

    p, ids = run()
    f.loc[40:, :] = 999
    x[44:] *= -100
    q, j = run()
    np.testing.assert_allclose(p, q)
    np.testing.assert_equal(ids, j)
    assert p.shape == (4, 7, 3)


def test_insufficient_bank_and_records(tmp_path):
    x, f = fixture()
    estimates, why = risk.neighbor(
        x, np.arange(40, 64), f, np.arange(2), np.arange(6), "kit_pair", 56, 2, tmp_path, {}
    )
    assert estimates is None and "groupes" in why["status"]
    stats, cal = risk.records(np.array([0.25, 0.75, 1.0, np.nan]), np.array([0, 1, 1, 0]))
    assert stats["n"] == 3 and stats["ap"] == 1
    assert stats["brier"] == pytest.approx(0.125 / 3)
    assert cal[-1]["bin"] == 9


def test_horizon_diagnostics_common_support_and_calendar(tmp_path):
    lab = pd.DataFrame(
        {
            "duration28": [240, 240, 120, 240, 40320, 40320],
            "status28": [1, 3, -1, 2, 0, 0],
            "fill_time": [60, 60, 60, 60, 60, 10**8],
            "episode28": [1, -1, -1, -1, -1, -1],
            "decision_time": [0, 1, 2, 3, 4, 5],
        }
    )
    preds = np.full((6, 7, 3), 1 / 3)
    other = preds.copy()
    other[0] = np.nan
    risk.evaluate_risks(
        lab, np.arange(6), np.arange(6), {"a": preds, "b": other}, tmp_path, 60 + 40320 * 60
    )
    scores = pd.read_parquet(tmp_path / "horizons.parquet")
    assert len(scores) == 42
    assert (scores.resolved == 3).all()
    assert (scores.common_n == 2).all()
    assert (scores.loc[scores.method == "a", "observed"] == 1 / 3).all()
