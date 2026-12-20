"""Contrôles synthétiques des préfixes, sans lecture des archives."""

from dataclasses import fields

import numpy as np
import pytest

from V4_VOL25.pilote import bars as pilot_bars
from vol25.core import RESERVED, epoch
from vol25.data import ALL_SCALES, MINUTES
from vol25.v4 import scales as s


def minutes(start="2020-02-01", size=3 * 1440):
    t = epoch(start) + 60 * np.arange(1, size + 1, dtype=np.int64)
    rng = np.random.default_rng(305)
    c = 50_000_000 + np.cumsum(rng.integers(-2_000, 2_000, size))
    o = np.r_[c[0], c[:-1]]
    p = np.column_stack((o, np.maximum(o, c) + 50, np.minimum(o, c) - 30, c))
    return t, p, np.ones(len(t), dtype=np.int64)


@pytest.mark.parametrize("unit", ALL_SCALES)
def test_ohlc_and_cut(unit):
    t, p, seg = minutes("2020-02-01", 32 * 1440)
    # Coupure dès le dimanche 1er mars 2020, à 02 h 18 UTC.
    seg[-2 * 1440 + 138 :] = 2
    idx = np.flatnonzero(t % 14400 == 0)
    native, x, b = s.extract(t, p, seg, idx, unit)
    assert np.all(b.end <= t[idx])
    assert np.all(b.start[b.mask] < np.broadcast_to(b.end[:, None], b.mask.shape)[b.mask])
    assert not b.descriptors[~b.mask].any()
    assert np.isfinite(b.descriptors).all()
    assert np.all((x[..., 0] > 0).sum(axis=1) == np.minimum(200, b.available))
    assert np.all(
        np.searchsorted(t, b.start[-1, b.mask[-1]], side="right") >= np.flatnonzero(seg == 2)[0]
    )
    assert not np.any(b.partial_start[b.partial[:, -1] == 0])
    if unit == "MN":
        assert len(native) == 1
        assert native[0, 0] == epoch("2020-02-01")
        assert native[0, 1] == epoch("2020-03-01")
        assert b.available[-1] == 0
        assert b.partial[-1, -1] == 0
    elif unit == "W1":
        assert len(native) == 4
        assert native[0, 0] == epoch("2020-02-02")
        assert native[-1, 1] == epoch("2020-03-01")
    else:
        w = MINUTES[unit]
        sample = np.arange(29 * 1440 // w)
        np.testing.assert_array_equal(native[sample, 2:6], pilot_bars(p[: 29 * 1440], w, len(sample)))
    s.audit(t, p, seg, idx, unit, x, b)
    # Comparaison à une lecture séquentielle des dernières M1 de chaque segment.
    for j in (0, 9, -14, -12, -3, -1):
        end = idx[j]
        k = np.flatnonzero(seg == seg[end])[0]
        part = b.partial_start[j]
        if part:
            i = np.searchsorted(t, part, side="right")
            assert k <= i <= end
            expected = (p[i, 0], p[i : end + 1, 1].max(), p[i : end + 1, 2].min(), p[end, 3])
            np.testing.assert_array_equal(b.partial_ohlc[j], expected)
            assert 0 < b.partial[j, 4] < 1
        for level, depth in enumerate(s.DEPTHS):
            if b.mask[j, level]:
                i = np.searchsorted(t, b.start[j, level], side="right")
                z = np.searchsorted(t, b.end[j], side="right")
                assert k <= i < z <= end + 1
                np.testing.assert_array_equal(x[j, -depth:], pilot_bars(p[i:z], MINUTES[unit], depth))


def test_gap_and_prior_segment_mutation():
    t, p, seg = minutes()
    i = np.r_[0:1234, 1240 : len(t)]
    t, p, seg = t[i], p[i], seg[i]
    idx = np.flatnonzero(t % 14400 == 0)
    with pytest.raises(ValueError):
        s.check_time(t, seg, idx, "main")
    seg[1234:] = 2
    s.check_time(t, seg, idx, "main")
    idx = idx[seg[idx] == 2]
    for unit in ALL_SCALES:
        _, x, b = s.extract(t, p, seg, idx, unit)
        _, y, c = s.extract(t[1234:], p[1234:], seg[1234:], idx - 1234, unit)
        np.testing.assert_array_equal(x, y)
        for field in fields(b):
            np.testing.assert_array_equal(getattr(b, field.name), getattr(c, field.name))


@pytest.mark.parametrize("date", ["2022-01-01", "2023-01-01", "2023-12-28", "2024-02-06", RESERVED])
def test_forbidden(date):
    with pytest.raises(ValueError):
        s.check_time(np.array([epoch(date)]), np.array([1]), np.array([0]), "main")


def test_invalid_inputs():
    t, p, seg = minutes("2024-03-01")
    idx = np.flatnonzero(t % 14400 == 0)
    with pytest.raises(ValueError):
        s.check_time(t, seg, idx, "wide")
    s.check_time(t, seg, idx, "main")
    s.check_price(p)
    with pytest.raises(ValueError):
        s.check_price(p.astype(float))
    p[0, 1] = p[0, 0] - 1
    with pytest.raises(ValueError):
        s.check_price(p)


def test_lag_and_flat():
    turn = np.array([[[14400, 0], [43200, 43200], [14400, 28800]]])
    x = np.zeros((*turn.shape, len(s.DESCRIPTORS)), dtype=np.float32)
    s.attach_lags(turn, x)
    np.testing.assert_array_equal(x[0, ..., -2], [[0, 0], [2, 0], [-2, -1]])
    np.testing.assert_array_equal(x[0, ..., -1], [[0, 0], [1, 0], [1, 1]])
    descriptors, turns = s.describe(np.ones((1, 5, 4)), np.arange(5)[None, :])
    assert np.isfinite(descriptors).all()
    assert not turns.any()


def test_retrospective_only_uses_closed(monkeypatch):
    import pandas as pd

    from vol25.v4 import scales_events as e

    t, p, seg = minutes()
    when = t[599]
    legs = pd.DataFrame(
        [
            {
                "movement_id": 123,
                "parent_id": 4,
                "part": "train",
                "segment": 1,
                "mode": "hl",
                "side": 1,
                "level": "4000",
                "large": True,
                "relation": "reprise",
                "parent_large": True,
                "start_time": when,
                "confirm_time": when + 240,
                "end_time": when + 86400,
            }
        ]
    )
    windows = pd.DataFrame(
        [
            {
                "movement_id": 123,
                "t": t[719],
                "phase": "tardif",
                "segment": 1,
                "side": 1,
                "complete": True,
                "timely": True,
                "remaining": 18000,
                "eligible": True,
            }
        ]
    )
    frame = e.anchors(legs, windows)
    assert set(frame.phase) == {"depart", "pivot_confirme", "reprise", "h4_tardif"}
    assert len(e.distinct(frame)[0]) == 3
    monkeypatch.setattr(s, "mapped", lambda root, key: s.native(t, p, seg, key.removeprefix("bars_")))
    pointer, summary = e.measure(None, frame)
    assert pointer[0, 0].tolist() == [600, 600]
    assert pointer[-1, ALL_SCALES.index("H4")].tolist() == [3, 3]
    assert not summary[summary.unit == "H4"].n_observed.any()
    assert summary[summary.unit == "M1"].n_observed.eq(1).all()
