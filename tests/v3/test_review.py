"""Tests adverses des contrôles indépendants V3, exclusivement sur séries artificielles."""

import numpy as np
import pytest

from vol25.v3.review_ledger import ledger
from vol25.v3.review_market import bounds, check_time, classify, scan, shape
from vol25.v3.review_market import test_prefix_guard as prefix_guard


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("delta,success", [(-1, False), (0, False), (1, True)])
def test_exclusive(direction, delta, success):
    prices = np.full((4, 4), 5000000, dtype=np.int64)
    prices[2, 1 if direction == 1 else 2] += direction * (1600000 + delta)
    raw = scan(np.arange(4) * 60, prices, np.array([0]), direction)
    dt, st = classify(raw, 2)
    assert dt[0] == (1 if success else 2)
    assert st[0] == int(success)


@pytest.mark.parametrize("direction", [-1, 1])
def test_conflict_and_gap(direction):
    prices = np.full((5, 4), 5000000, dtype=np.int64)
    prices[3, 1] += 1700000
    prices[3, 2] -= 1700000
    t = np.arange(5) * 60
    raw = scan(t, prices, np.array([0]), direction)
    assert classify(raw, 2)[1][0] == 3
    prices[3, 0] += direction * 1600001
    assert classify(scan(t, prices, np.array([0]), direction), 2)[1][0] == 1
    t[3:] += 60
    assert classify(scan(t, prices, np.array([0]), direction), 2)[1][0] == -1


def test_no_future():
    stream = np.arange(12.0)
    prefix_guard(lambda x, k: x[k - 1], stream, 6)
    with pytest.raises(AssertionError):
        prefix_guard(lambda x, k: x[k], stream, 6)
    with pytest.raises(AssertionError):
        check_time(1000, 1000, strict=True)
    with pytest.raises(AssertionError):
        check_time(1735689600, 0)


def test_calendar_partial():
    t = np.array([86400 * 3])
    assert bounds(t, "W1")[1][0] == t[0]
    assert bounds(t, "MN")[1][0] == 0
    p = np.full((240, 4), 12.0)
    times = np.arange(240) * 60
    end = np.array([14400])
    start = np.array([0])
    assert shape(times, p, start, end)[0, 8] == 1
    assert shape(times[:-1], p[:-1], start, end)[0, 8] == 0
    assert shape(times[:-1], p[:-1], start, end - 60)[0, 8] == 1


def test_underwater_even_if_inactive():
    ts = np.array([86280, 86340, 86400, 86460])
    prices = np.full((4, 4), 200.0)
    lines = np.array([[86280.0, 86340.0, 1.0, 0.25, 200.0]])
    daily, snapshots, _ = ledger(ts, prices, ts + 60, lines, np.array([0, 86400]), 100.0, 0.0)
    np.testing.assert_allclose(daily[:, 5], [-25.0, -25.0])
    np.testing.assert_allclose(daily[:, 7], [25.0, 25.0])
    np.testing.assert_allclose(daily[:, 2], [25.0, 0.0])
    np.testing.assert_allclose(snapshots[:, 2], [-25.0, 0.0, 0.0, 0.0])


def test_double_side_rejected():
    t = np.arange(4) * 60
    lines = np.array([[0.0, 180.0, 1.0, 0.25, 100.0], [60.0, 180.0, -1.0, 0.25, 100.0]])
    with pytest.raises(ValueError, match="opposés"):
        ledger(t, np.full((4, 4), 100.0), t + 60, lines, np.array([0]), 100.0, 0.0)
