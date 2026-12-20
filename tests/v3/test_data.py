"""V3. Origine des prix, mutation du futur, disponibilités et erreurs d'horloge."""

import numpy as np
import pandas as pd
import pytest

from vol25.core import RESERVED, epoch
from vol25.data import OHLC, _bounds
from vol25.v2.native import FIELDS, _patterns
from vol25.v2.units import Grid
from vol25.v3.data import archive, extra, grid
from vol25.v3.data_audit import openings, recompute, temporal, validate
from vol25.v3.data_marks import H4, R, h4_window, marks, verify_file


def synthetic(t):
    return pd.DataFrame({"time": t, "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0})


@pytest.mark.parametrize("bad", [[60, 60], [120, 60], [0, 61], [RESERVED - 60], [-60], []])
def test_invalid_clock(bad):
    with pytest.raises(ValueError):
        validate(synthetic(bad))


def test_boundary():
    assert not len(grid(np.array([RESERVED - 60])))
    with pytest.raises(ValueError):
        archive("H4", RESERVED)
    with pytest.raises(ValueError):
        verify_file(R / "audit/audit.json", {})


@pytest.mark.parametrize("price", [0.0, 9.999, 11.0, np.nan])
def test_invalid_price(price):
    data = synthetic([0])
    data["low"] = price
    with pytest.raises(ValueError):
        validate(data)


@pytest.mark.parametrize("side", [-1, 1])
def test_grid_threshold(side):
    g = Grid()
    assert g.point is None and g.trade_tick_size is None
    for amount in (15999.99, 16000.0, 16000.01):
        assert g.eligible(400000, 400000 + amount * side, side) == (amount > 16000)


def test_utc_week_and_leap():
    now = epoch("2024-02-29 23:59")
    for u, lo, hi in [("MN", "2024-02-01", "2024-03-01"), ("W1", "2024-02-25", "2024-03-03")]:
        start, end = _bounds(np.array([now]), u)
        assert (start[0], end[0]) == (epoch(lo), epoch(hi))


def test_hole_creates_no_fake_prefix_or_fill():
    times = np.delete(np.arange(2 * 240) * 60, 100)
    t, p = validate(synthetic(times))
    bars, prefix, count = recompute(t, p, *_bounds(t, "H4"), np.array([0, H4, 2 * H4]))
    assert count.tolist() == [239, 240]
    assert np.isnan(bars[0]).all() and np.isfinite(bars[1]).all()
    assert prefix[:100, -1].all() and not prefix[100:239].any() and prefix[239:-1, -1].all()
    assert prefix[239, 4] == np.float32(1 / 240)
    checks = openings(pd.DataFrame([{"id": "a", "pointed": 99 * 60, "closed": H4}]), t, p)
    assert pd.isna(checks.possible_fill.iloc[0])
    assert checks.possible_fill.iloc[1] == H4 + 60


def test_time_shift_detected():
    decision = np.array([H4])
    edges = np.array([0, H4])
    bar = np.array([[10.0, 12.0, 9.0, 11.0]])
    z = _patterns(bar)
    assert temporal(decision, edges, bar, z) == 1
    with pytest.raises(ValueError):
        temporal(decision - 60, edges, bar, z)


def test_historical_future_changes():
    cases = marks(h4_window())
    if not (R / "bars.parquet").exists():
        pytest.skip("Vue locale absente")
    start = int(cases.pointed.min()) - H4
    stop = min(int(cases.closed.max()) + H4, RESERVED - 60)
    data = pd.read_parquet(
        R / "bars.parquet", columns=["time", *OHLC], filters=[("time", ">=", start), ("time", "<", stop)]
    )
    t, p = validate(data)
    for now in np.union1d(cases.pointed, cases.closed):
        use = (t >= now - H4) & (t < now + H4)
        v = t[use]
        q = p[use].copy()
        edges = np.array([now - H4, now, now + H4])
        assert len(v) == 480

        def calc(quotes, stamp=v, bounds=edges):
            bars, prefix, _ = recompute(stamp, quotes, *_bounds(stamp, "H4"), bounds)
            z = _patterns(bars)
            base = {"H4_" + k: r[:1] for k, r in zip(FIELDS, z.T, strict=True)}
            return bars, prefix, extra(bounds, bars, np.array([bounds[1]]), "H4", base)

        bars, before, variables = calc(q)
        q[240:] = q[:239:-1, [3, 1, 2, 0]] * 2
        after, partial, altered = calc(q)
        short, pref, truncated = calc(q[:240], v[:240], edges[:2])
        np.testing.assert_array_equal(after[:1], bars[:1])
        np.testing.assert_array_equal(short, bars[:1])
        assert np.sign(after[1, 3] - after[1, 0]) == -np.sign(bars[1, 3] - bars[1, 0])
        np.testing.assert_array_equal(before[:240], partial[:240])
        np.testing.assert_array_equal(pref, partial[:240])
        for k in variables:
            np.testing.assert_array_equal(variables[k], altered[k])
            np.testing.assert_array_equal(variables[k], truncated[k])
