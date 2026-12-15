import numpy as np
import pytest

from scripts import controle_annuel as review


def test_reserved_year_rejected_before_data_loading():
    for year in (2022, 2025):
        with pytest.raises(ValueError, match="Année"):
            review.calendar(year)


@pytest.mark.parametrize("days", [14, 365, 366])
def test_circular_bootstrap_weights_against_explicit_draws(days):
    block, reps = 7, 13
    weights = review.weights(days, 42, reps, block)
    starts = np.random.default_rng(42).integers(days, size=(reps, (days + block - 1) // block))
    draws = ((starts[:, :, None] + np.arange(block)) % days).reshape(reps, -1)[:, :days]
    scores = np.random.default_rng(137).normal(size=days)
    np.testing.assert_allclose(weights @ scores, scores[draws].mean(1), atol=1e-12)


def test_holm_separate_ties_and_cap():
    np.testing.assert_allclose(review.holm(np.array([0.9, 0.01, 0.9, 0.02])), [1, 0.04, 1, 0.06])


def test_daily_shift_fails():
    days = 15
    matrix = review.weights(days, 42, 32, 7)
    zero = np.zeros((1, days))
    rows = {key: np.array([0.0]) for key in ("mean", "lo", "hi", "lower_simultaneous")}
    rows["p"] = np.array([1.0])
    assert review.statistics(zero, matrix, 1, rows) == 1.0
    with pytest.raises(AssertionError):
        review.statistics(zero + 1, matrix, 1, rows)
