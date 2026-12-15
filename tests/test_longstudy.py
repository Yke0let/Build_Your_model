import itertools

import numpy as np
import pytest

from vol25.longstudy import DAY, RESERVED, _calendar, _measure, _predict, _proba, epoch, jobs


def test_coverage_and_boundary():
    schedules = list(jobs([42, 137]))
    assert len(schedules) == len(set(schedules))
    assert all((n, k) in [(s[0], s[1]) for s in schedules] for n, k in ((10, 3), (30, 5), (45, 5)))
    first = epoch("2024-01-01")
    folds = list(_calendar(first, RESERVED, 5))
    assert sum((stop - start) // DAY for start, stop in folds) == 366
    assert folds[-1][1] == RESERVED
    with pytest.raises(ValueError):
        list(_calendar(first, RESERVED + 1, 3))


def test_expanding_future_invariance():
    # Hourly synthetic features. All targets resolve before entering the next training window.
    t = np.arange(epoch("2022-01-01"), RESERVED, 3600)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((len(t), 5))
    y = rng.integers(0, 3, len(t))
    resolution = t + 3600
    ep = np.full(len(t), -1)
    plan = (None, 30, "resume", ("M1",), "atr", False, 42)
    cfg = {"embargo_minutes": 241, "alert_quantile": 0.99}
    ix, p, s, ids, folds = _predict(t, x, y, resolution, ep, plan, cfg)
    changed = t >= epoch("2024-01-01")
    y[changed] = 0
    x[changed] += 10
    _, q, b, _, _ = _predict(t, x, y, resolution, ep, plan, cfg)
    np.testing.assert_array_equal(p[~changed[ix]], q[~changed[ix]])
    np.testing.assert_array_equal(s[~changed[ix]], b[~changed[ix]])
    assert all(f["max_label_end"] < f["cutoff"] < f["start"] for f in folds)
    assert all(curr["first_train"] > prev["last_train"] for prev, curr in itertools.pairwise(folds))
    m = folds[0]
    np.testing.assert_allclose(
        _proba(x[ix[ids == 0]], np.array(m["weights"]), np.array(m["intercept"])), p[ids == 0]
    )
    assert len(np.unique(ix)) == len(ix) == int((t >= epoch("2023-01-01")).sum())


def test_denominators():
    p = np.full((6, 3), 1 / 3)
    result = _measure(np.array([0, 0, 1, 2, -1, -1]), p, np.array([2, 2, -1, 4, -1, -1]), np.ones(6), 1)
    assert result["n"] == 6 and result["resolved"] == 4
    assert result["episodes_down"] == 1 and result["fp_day_up"] == 3
    assert result["alerts"] == 6
