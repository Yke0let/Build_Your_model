import numpy as np
import pytest

from vol25.validation import bootstrap, check_time, classification, controls, holm, split, walk, witness


def test_leaks():
    for args in [(2, 1), (1, 1, 1), (1, 2, 3, 2, 2), (1, 2, 3, 1, 3)]:
        with pytest.raises(ValueError):
            check_time(*args)
    t = np.arange(10) * 60
    train, test = split(
        t, t + 60, np.array([-1, -1, 3, 5, 5, 5, 8, 8, 8, 8]), 300, 420, 0, exit_time=t + 200
    )
    assert list(train) == [0, 1] and list(test) == [5, 6]
    t = np.arange(20 * 1440) * 60
    folds = list(walk(t, t + 3600, np.full(len(t), -1)))
    assert len(folds) == 3
    assert all(t[i[-1]] + 241 * 60 < t[j[0]] for i, j in folds)


def test_witness_and_controls():
    w = witness(50000)
    assert 0.76 < w["above_initial"] < 0.82 and 0.48 < w["above_decision"] < 0.52
    c = controls()
    assert c["leak_rejected"] and 0.45 < c["permuted"] < 0.55 and c["implanted"] > 0.9


def test_bootstrap_holm_metrics():
    assert bootstrap([1, 2])["p"] is None
    assert bootstrap(np.ones(30))["lo"] == 1
    np.testing.assert_allclose(holm([0.01, 0.05, 0.03]), [0.03, 0.06, 0.06])
    m, _ = classification([0, 0, 2, -1], np.ones((4, 3)) / 3, [1, 1, 4, -1], [-1, -1, 0, 1], 1)
    assert m["episodes_bas"] == 1 and m["rappel_episode_bas"] == 1 and m["resolu"] == 3
