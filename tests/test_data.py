import json

import numpy as np
import pandas as pd
import pytest

from vol25.data import ALL_SCALES, FeatureStream, aggregate, audit, features, load_m1


def bars(n=1700):
    t = np.arange(n) * 60 + int(pd.Timestamp("2023-12-31", tz="UTC").timestamp())
    prices = np.arange(n, dtype=float) + 100
    return pd.DataFrame(
        {
            "time": t,
            "open": prices,
            "high": prices + 2,
            "low": prices - 1,
            "close": prices + 1,
            "tick_volume": 60,
            "spread": 2,
            "real_volume": 0,
        }
    )


@pytest.mark.parametrize("partial", [False, True])
def test_future_and_stream(partial):
    source = bars()
    stream = FeatureStream(ALL_SCALES, partial)
    ref = features(source, ALL_SCALES, partial)
    outputs = []
    prev = 0
    for stop in (1, 59, 60, 61, 1439, 1440, 1441, len(source)):
        outputs.append(stream.update(source.iloc[prev:stop]))
        prev = stop
    pd.testing.assert_frame_equal(pd.concat(outputs, ignore_index=True), ref, check_exact=True)
    for pos in (59, 60, 61, 1439, 1440, 1441):
        mutated = source.copy()
        mutated.loc[pos:, ["open", "high", "low", "close"]] *= 10
        for data in (source.iloc[:pos], mutated):
            pd.testing.assert_frame_equal(
                features(data, ALL_SCALES, partial).iloc[:pos], ref.iloc[:pos], check_exact=True
            )


def test_closes_and_partial():
    df = bars()
    a = features(df, ["H1", 15, 1])
    b = features(df, [60, 15], True)
    i = 10 * 60 + 16
    assert a.H1_close[i] == df.close.iloc[599]
    assert a.H1_age[i] == 17 * 60
    assert b.H1_high[i] == df.high.iloc[i]
    assert b.H1_open[i] == df.open.iloc[600]
    assert b.H1_close[i] == df.close.iloc[i]
    assert a.H1_mask[58] == 0 and a.H1_mask[59] == 1
    assert np.isnan(a.M15_atr14[208]) and a.M15_atr14[209] == 17.0
    np.testing.assert_array_equal(a.M15_atr14, b.M15_atr14)
    assert a.M1_ret.iloc[-1] == pytest.approx(np.log(df.close.iloc[-1] / df.close.iloc[-2]))


def test_gap_and_calendar():
    df = bars().drop(index=105)
    for partial in [True, False]:
        vals = features(df, [15, 60], partial)
        assert vals.H1_mask[105] == 0 and vals.M15_mask[105] == 0
        assert np.isnan(vals.M15_atr14[106])
        assert vals.H1_mask[119 if partial else 178] == 1
    assert aggregate(df, 60).iloc[1].time == df.time.iloc[119]
    calendar = bars(1440 * 32)
    assert aggregate(calendar, "W1").time.iloc[0] == calendar.time.iloc[0]
    january = aggregate(calendar, "MN")
    assert january.time.iloc[0] == calendar.time.iloc[1440]
    assert january.close.iloc[0] == calendar.close.iloc[-1]
    with pytest.raises(ValueError):
        features(df.iloc[::-1])
    stream = FeatureStream()
    stream.update(df)
    with pytest.raises(ValueError):
        stream.update(df)


def test_quality_and_symbol(tmp_path):
    source = tmp_path / "raw"
    source.mkdir()
    df = bars(30)
    df["datetime"] = pd.to_datetime(df.time, unit="s", utc=True)
    df.loc[2, "low"] = 500
    df.loc[3, "datetime"] = df.datetime.iloc[4]
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    m1 = source / "Volatility_25_1s_Index_M1_202312.parquet"
    df.to_parquet(m1)
    before = m1.read_bytes()
    df.to_parquet(source / "Volatility_25_Index_M1_202312.parquet")
    native = aggregate(bars(30), 5)
    native.loc[2, "high"] += 1
    native.to_parquet(source / "Volatility_25_1s_Index_M5_202312.parquet")
    result = audit(source, tmp_path / "out")
    assert result == json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert result["m1_rows"] == 27 and len(result["ignored"]) == 1
    assert result["comparisons"]["M5"]["ohlc_different"] == 1
    assert len(load_m1(source, start="2023-12-31", end="2023-12-31T00:06:00Z")) == 3
    assert m1.read_bytes() == before
    with pytest.raises(FileNotFoundError):
        load_m1(source / "absent")
