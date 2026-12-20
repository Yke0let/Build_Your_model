import numpy as np
import pytest

from vol25.v4.events_labels import H, compare_reference, scan


@pytest.mark.parametrize("d", [-1, 1])
@pytest.mark.parametrize("delta, success", [(1599999, 0), (1600000, 0), (1600001, 1)])
def test_threshold(d, delta, success):
    t = np.arange(H + 2, dtype=np.int64) * 60
    p = np.full((len(t), 4), 10000000, dtype=np.int64)
    j = 1 if d == 1 else 2
    p[1, j] += d * 2000000  # Extrême de latence à exclure.
    p[-1, j] += d * delta
    stop = np.array([len(t)])
    df = scan(t, p, stop, np.array([0]), d)
    assert compare_reference(df, p, stop) == 7
    assert df.y.iloc[0] == df.race.iloc[0] == success
    assert df.hit.iloc[0] == H * success
    assert df.fill_t.iloc[0] == 60


@pytest.mark.parametrize("d", [-1, 1])
@pytest.mark.parametrize("opening, code", [(1600001, 1), (1600000, 3), (-800000, 2), (0, 3)])
def test_order_and_censoring(d, opening, code):
    t = np.arange(8, dtype=np.int64) * 60
    p = np.full((len(t), 4), 5000000, dtype=np.int64)
    p[3, 0] += opening * d
    p[3, 1:3] += [1600001, -1600001]
    stops = np.array([4, 8])
    df = scan(t, p, stops, np.arange(len(t)), d)
    assert compare_reference(df, p, stops) == 56
    assert df.y.tolist() == [1, 1 if opening <= 0 else -1] + [-1] * 6
    assert df.race.iloc[0] == code
    assert df.observed.tolist() == [2, 1, 0, 0, 2, 1, 0, 0]
    assert not df.complete.any()
    assert np.isnan(df.entry.iloc[2])


def test_adverse_then_both_favorable_and_time_breaks():
    t = np.arange(50, dtype=np.int64) * 60
    p = np.full((len(t), 4), 9000000, dtype=np.int64)
    p[2, 2] -= 1600001
    p[3, 1] += 1600001
    t[35:] += 60
    for d in (-1, 1):
        stops = np.array([2, 35, 50])
        assert scan(t, p, stops, np.array([0]), d).y.iloc[0] == -1
        stops = stops[1:]
        df = scan(t, p, stops, np.arange(len(t)), d)
        assert df.y.iloc[0] == 1
        assert df.race.iloc[0] == (2 if d == 1 else 1)
        assert df.fill_t.iloc[33] == -1
        assert compare_reference(df, p, stops) == 7 * len(t)
