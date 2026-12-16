"""Parité indépendante des unités, calendriers, signaux et entrées au seuil."""

import json
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from V25_LAB_16000.vol25_v21.native import describe
from vol25.core import RESERVED, epoch
from vol25.data import OHLC, SYMBOL, aggregate, features
from vol25.v2.native import LENGTHS, Replay, Store, batch, build
from vol25.v2.units import Grid, exact, ticks


@pytest.mark.parametrize("side", [1, -1])
def test_strict_16000(side):
    grid = Grid()
    start = Decimal("900000.00") if side > 0 else Decimal(920000)
    end = start + side * 20000
    assert grid.eligible(start, end, side)
    assert grid.statistics(start, end, side, atr=1000)["atr"] == 20
    assert grid.statistics(start, end, side)["mt5_points"] is None
    for delta in [4000, 5000]:
        assert not grid.eligible(start + side * delta, end, side)
    for gap, ok in zip(["15999.99", "16000", "16000.01"], [False, False, True], strict=True):
        assert grid.eligible(start, start + side * Decimal(gap), side) == ok


def test_contract_is_not_inferred_from_storage():
    with pytest.raises(ValueError):
        Grid(unit="mt5_points", trade_tick_size=0.01)
    g = Grid(unit="mt5_points", point=0.01, trade_tick_size=0.05)
    assert g.level() == 16000
    assert not g.eligible(100, 260)
    assert g.eligible(100, 260.05)
    assert g.statistics(100, 260.05)["mt5_points"] == 16005
    with pytest.raises(ValueError):
        g.eligible(100, 260.01)
    with pytest.raises(ValueError):
        Grid("mt5_points", point=0.001)
    with pytest.raises(ValueError):
        exact([259.001])
    np.testing.assert_array_equal(exact([399903.80, 400216.32]), [39990380, 40021632])


def bars(n=2200, start="2023-01-01"):
    t = np.arange(n, dtype="int64")
    x = 600000.0 + np.sin(t / 8) * 300 + t * 0.01
    return pd.DataFrame(
        {"time": epoch(start) + t * 60, "open": x, "high": x + 100, "low": x - 1, "close": x + 80}
    )


def test_ticks_filtered_before_validation(tmp_path):
    p = tmp_path / "quote.parquet"
    q = pd.DataFrame(
        {
            "symbol": SYMBOL,
            "time_msc": [RESERVED * 1000 - 2, RESERVED * 1000],
            "bid": [1, 1],
            "ask": [2.0, 0.0],
        }
    )
    q.to_parquet(p, index=False)
    assert len(ticks(p)) == 1
    with pytest.raises(ValueError):
        ticks(p, end=RESERVED + 1)
    q.loc[0, "ask"] = 0.99
    q.to_parquet(p, index=False)
    with pytest.raises(ValueError):
        ticks(p)


def test_depth_edges_and_kit(tmp_path):
    frame = bars()
    report = build(frame, tmp_path)
    assert report["scales"]["H4"]["observed"] == 9
    assert report["scales"]["MN"]["observed"] == 0
    ids = [0, 59, 239, 240, 2000]
    got = batch(tmp_path, ids)
    assert set(got) == set(LENGTHS)
    for scale, depth in LENGTHS.items():
        assert got[scale].shape == (len(ids), depth, 7)
        assert np.isfinite(got[scale]).all()
        assert got[scale].dtype == np.float32
    np.testing.assert_array_equal(got["H4"][:, :, 5].sum(1), [0, 0, 1, 1, 8])
    np.testing.assert_array_equal(got["H1"][:, :, 5].sum(1), [0, 1, 4, 4, 33])
    assert got["H4"][2, -1, 6] == 0 and got["H4"][3, -1, 6] > 0
    assert got["MN"].sum() == 0
    native = aggregate(frame, "H4")
    np.testing.assert_array_equal(native[list(OHLC)].to_numpy(), np.load(tmp_path / "H4_ohlc.npy"))
    decision = frame.time.iloc[ids].to_numpy() // 60 + 1
    x, mask = describe(
        native.available_at.to_numpy() // 60,
        native[list(OHLC)].to_numpy(),
        decision,
        period=240,
        length=4,
    )
    columns = json.loads((tmp_path / "descriptor_names.json").read_text())
    tab = np.load(tmp_path / "descriptors.npy")[ids]
    np.testing.assert_allclose(tab[mask, columns.index("H4_body")], x[mask, 0], atol=1e-6)
    np.testing.assert_allclose(tab[mask, columns.index("H4_age")], x[mask, 11], atol=1e-6)


def test_future_invariance_and_partial(tmp_path):
    base = bars()
    shifted = base.copy()
    shifted.loc[617:, list(OHLC)] += 100000
    ids = [239, 240, 599, 600, 616]
    for j, x in enumerate([base, shifted, base.iloc[:617]]):
        build(x, tmp_path / str(j))
    for j in (1, 2):
        for f in ("descriptors.npy", "partial.npy"):
            np.testing.assert_array_equal(
                np.load(tmp_path / "0" / f)[:617], np.load(tmp_path / str(j) / f)[:617]
            )
        a = batch(tmp_path / "0", ids)
        b = batch(tmp_path / str(j), ids)
        for s in LENGTHS:
            np.testing.assert_array_equal(a[s], b[s])
    partial = np.load(tmp_path / "0" / "partial.npy")
    cols = json.loads((tmp_path / "0" / "partial_names.json").read_text())
    assert partial[616, cols.index("H4_fraction")] == pytest.approx(137 / 240)
    assert partial[616, cols.index("H1_fraction")] == pytest.approx(17 / 60)
    manual = features(base.iloc[:617], scales=["H4"], partial=True)
    assert partial[616, cols.index("H4_body")] == pytest.approx(manual.H4_body.iloc[-1])
    assert partial[479, cols.index("H4_mask")] == 0


def test_replay_holes_and_civil_month(tmp_path):
    x = bars(1660, start="2024-02-29").drop([65, 66, 243, 450, 451, 452, 1455]).reset_index(drop=True)
    build(x, tmp_path)
    stream = Replay()
    view = Store(tmp_path)
    for j in range(0, len(x), 53):
        chunk = x.iloc[j : j + 53]
        stream.update(chunk)
        end = j + len(chunk) - 1
        expected = view.batch([end])
        for s, arr in stream.latest().items():
            np.testing.assert_array_equal(arr, expected[s][0])
    np.testing.assert_array_equal(view.batch([177])["H1"][0, -3:, 5], [1, 0, 1])
    assert view.batch([len(x) - 1])["MN"].sum() == 0
    with pytest.raises(ValueError):
        stream.update(chunk)


def test_reserved_cutoff(tmp_path):
    x = bars(3, start="2024-12-31 23:58")
    with pytest.raises(ValueError):
        build(x, tmp_path)
    build(x.iloc[:2], tmp_path)
    with pytest.raises(ValueError):
        batch(tmp_path, [1])
    with pytest.raises(ValueError):
        batch(tmp_path, [-1])
    with pytest.raises(ValueError):
        batch(tmp_path, [0], ["S1"])


def test_time_and_ohlc_faults(tmp_path):
    x = bars(6)
    with pytest.raises(ValueError):
        build(x.iloc[::-1], tmp_path)
    x.loc[0, "high"] = x.loc[0, "open"] - 10
    with pytest.raises(ValueError):
        build(x, tmp_path)
