"""Exemples géométriques sans inférence de dates pour le graphique absent."""

import numpy as np
import pandas as pd
import pytest

from vol25.v2 import pivots as p


def bars(prices):
    n = len(prices)
    return pd.DataFrame(
        {"time": np.arange(n) * 60, **{col: prices for col in ("open", "high", "low", "close")}}
    )


def catalog(frame, reversal=8000):
    t, o, h, l, _c = p._prices(frame)
    legs = p._timing(p._frame(p._legs(t, h, l, np.full(len(t), reversal * 100))), t, h, l)
    return legs, (t, o, h, l)


@pytest.mark.parametrize("side", [1, -1])
def test_one_two_early_late_mirror(side):
    data = bars(900000 + side * np.array([0, 4000, 5000, 8000, 12000, 20000, 11000]))
    df, arrays = catalog(data)
    assert df.large.sum() == 1 and df.iloc[0].amplitude == 20000
    assert df.iloc[0].side == side and df.iloc[0].confirm_time == 240
    for delay, remaining in [(1, 16000), (2, 15000)]:
        record = p._diagnose(*arrays, df[df.large], delay)[0]
        assert record[7] == remaining and record[8] == "late"


@pytest.mark.parametrize(("height", "large"), [(15999.99, False), (16000, False), (16000.01, True)])
def test_strict(height, large):
    df, _ = catalog(bars([900000, 900000 + height]))
    assert bool(df.iloc[0].large) == large


def test_two_three_four_confirmation_not_reversal_at_peak():
    df, _ = catalog(bars([900000, 920000, 920000, 910000, 920000, 911000]))
    assert df.b.tolist()[:3] == [1, 3, 4]
    assert df.iloc[0].end_confirm_time == 240
    assert df.iloc[1].confirm_time > df.iloc[0].end_time + 60
    assert df.iloc[1].side == -1


def test_four_five_confirmations():
    data = bars([920000, 912000, 911000, 910000, 909000, 906000, 900000, 890000, 900000])
    df, arrays = catalog(data)
    leg = df.iloc[:1]
    requested = [
        p._diagnose(*arrays, leg, j, "H4", {-1: np.array([120, 180, 240, 300])})[0][5] for j in (1, 2, 3)
    ]
    assert requested == [240, 300, 360]


def test_eighteen_twenty_two_descendants(tmp_path):
    data = bars([900000, 910000, 921000, 912000, 920000, 930000, 940000, 920000])
    p.build(data, tmp_path)
    x = pd.read_parquet(tmp_path / "catalogue.parquet")
    fine = x[(x.level == "8000") & (x["mode"] == "hl")]
    assert fine.side.tolist()[:3] == [1, -1, 1]
    ids = fine.parent_id.iloc[:3].unique()
    assert len(ids) == 1 and ids[0] >= 0
    leg = x.loc[x.movement_id == ids[0]].iloc[0]
    assert leg.amplitude == 40000 and leg.max_recoil_lower == 9000


def test_gap_and_no_entry_at_exclusive_end():
    data = bars([900000, 920000, 910000, 900000])
    data.loc[2:, "time"] += 60
    df, arrays = catalog(data)
    assert df.iloc[0].gap_end
    assert p._diagnose(*arrays, df.iloc[:1], 2)[0][8] == "unobservable"
    assert (df.end_confirm_time < 0).all()


def test_reserved_and_flat(tmp_path):
    data = bars([900000] * 10)
    info = p.build(data, tmp_path)
    assert info["primary"]["large"] == 0
    data.time += p.RESERVED
    with pytest.raises(ValueError):
        p.build(data, tmp_path)
