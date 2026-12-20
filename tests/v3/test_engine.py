"""Contrôles synthétiques indépendants des cours et des fichiers historiques."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vol25.v3 import engine as e

START = 1609459200
H4 = e.H4
DAY = e.DAY


def sample(n=9, side=1, start=START):
    t = np.arange(start, start + n * H4, 60)
    bars = pd.DataFrame({"time": t, "open": 50000.0, "high": 50000.0, "low": 50000.0, "close": 50000.0})
    stops = start + (np.arange(1, n) * H4)[:, None] + np.asarray([0, 120, 180, 360])
    signals = pd.DataFrame(
        {
            "t": stops.ravel(),
            "signal": 0,
            "local": 0,
            "continuation": 0,
            "lower": 0,
            "trend": 0,
            "fold": 2021,
            "resume": 0,
            "regime": "simulé",
            "motif": "test",
            "p_up": 0.4,
            "p_down": 0.4,
            "edge_up": 1000.0,
            "edge_down": 1000.0,
        }
    )
    signals.loc[0, "signal"] = side
    return bars, signals


def change(signals, h, dt=0, **obs):
    mask = signals.t == START + h * H4 + dt
    assert mask.sum() == 1
    for key, v in obs.items():
        signals.loc[mask, key] = v


def level(b, h, price, dt=0):
    b.loc[b.time >= START + h * H4 + dt, ["open", "high", "low", "close"]] = price


def at(result, h, dt=0):
    rows = result["decisions"].loc[result["decisions"].t == START + h * H4 + dt]
    assert len(rows) == 1
    return rows.iloc[0]


def registry():
    return json.loads(Path("docs/v3_vol25/PLAN_EXPERIENCES.json").read_text())


def test_registry():
    x = registry()
    assert set(e.validate_registry(x)) == set(e.POLICIES)
    for k in ("primary", "controls"):
        x = registry()
        x[k][1] = x[k][0]
        with pytest.raises(ValueError):
            e.validate_registry(x)
    x = registry()
    x["primary_contrasts"]["interaction"]["FM"] = 1
    with pytest.raises(ValueError):
        e.validate_registry(x)


@pytest.mark.parametrize("d", [-1, 1])
def test_threshold(d):
    assert not e.crossed(50000, 50000 + d * 16000, d)
    assert e.crossed(50000, 50000 + d * 16000.01, d)
    assert not e.crossed(50000, 50000 - d * 16000.01, d)
    with pytest.raises(ValueError):
        e.crossed(50000, 50000 + d * 16000.001, d)
    b, s = sample(side=d)
    level(b, 2, 50000 + 16000 * d)
    r = e.simulate(b, s, "FM")
    assert not r["lines"].crossed.iloc[0]
    level(b, 3, 50000 + 16000.01 * d)
    assert e.simulate(b, s, "FM")["lines"].crossed.iloc[0]


@pytest.mark.parametrize("d", [-1, 1])
@pytest.mark.parametrize(
    "p,expected", [(0.33, "below_threshold"), (0.33000001, "continuation"), (np.nan, "no_probability")]
)
def test_filters_and_observation(d, p, expected):
    b, s = sample(side=d)
    change(s, 3, continuation=d, p_up=p, p_down=p)
    change(s, 4, continuation=d)
    r = {a: e.simulate(b, s, a + "I") for a in "SFN"}
    assert at(r["S"], 3).reason == expected
    assert at(r["F"], 3).action == ("ADD_BUY" if d == 1 else "ADD_SELL")
    assert at(r["N"], 3).reason == "no_add"
    for scenario in r.values():
        assert at(scenario, 4).reason == "no_new_continuation"
    change(s, 1, p_up=p, p_down=p)
    assert bool(len(e.simulate(b, s, "FI")["lines"])) == bool(p > 0.33)


@pytest.mark.parametrize("edge,reason", [(0, "nonpositive_edge"), (np.nan, "no_edge")])
def test_common_filters(edge, reason):
    b, s = sample()
    change(s, 3, continuation=1, edge_up=edge)
    for policy in ("SI", "FI"):
        assert at(e.simulate(b, s, policy), 3).reason == reason


@pytest.mark.parametrize("d", (-1, 1))
@pytest.mark.parametrize("latency", (1, 2, 5))
def test_reassess(d, latency):
    b, s = sample(side=d)
    change(s, 2, local=-d)
    for delay in (120, 180, 360):
        change(s, 2, dt=delay, signal=-d)
    change(s, 3, signal=-d)
    change(s, 5, signal=d)
    r = e.simulate(b, s, "FI", latency=latency)
    closed = r["baskets"].iloc[0]
    reverse = r["transitions"].iloc[0]
    assert closed.exit_time == START + 2 * H4 + latency * 60
    assert reverse.action == "REVERSE" and reverse.new_side == -d
    assert reverse.decision_time == closed.exit_time + 60
    assert reverse.fill_time == reverse.decision_time + latency * 60
    assert r["orders"].execution.iloc[1] == r["orders"].execution.iloc[2]
    assert reverse.next_basket_id == closed.basket_id + 1
    assert r["lines"].side.tolist() == [d, -d]
    assert r["lines"].iloc[0].exit_time < r["lines"].iloc[1].fill_time
    wait = e.simulate(b, s, "FE", latency=latency)
    assert wait["transitions"].iloc[0].reason == "wait_ordinary"
    assert at(wait, 3).reason == "not_rearmed"
    assert wait["lines"].side.tolist() == [d, d]
    hold = e.simulate(b, s, "FM", latency=latency)
    assert at(hold, 2).action == "HOLD" and at(hold, 3).suspended
    assert hold["lines"].side.tolist() == [d]


@pytest.mark.parametrize("d", [-1, 1])
def test_wait_recover_and_hard_stop(d):
    b, s = sample(side=d)
    change(s, 2, local=-d)
    change(s, 3, continuation=d)
    change(s, 4, resume=d)
    assert at(e.simulate(b, s, "FI"), 2, 120).reason == "no_opposite"
    hold = e.simulate(b, s, "FM")
    assert at(hold, 3).reason == "suspended"
    assert at(hold, 4).reason == "resumption"
    change(s, 2, 120, signal=-d, p_up=np.nan, p_down=np.nan)
    assert at(e.simulate(b, s, "FI"), 2, 120).reason == "no_probability"
    assert at(e.simulate(b, s, "FI", mode="unfiltered"), 2, 120).action == "REVERSE"
    change(s, 4, trend=-d, local=-d)
    change(s, 4, 120, signal=-d)
    level(b, 3, 50000 - d * 2000)
    r = e.simulate(b, s, "FM")
    assert at(r, 4).reason == "trend_break" and not at(r, 4).alert
    assert r["baskets"].iloc[0].net < 0
    assert at(r, 4, 120).action == "REVERSE"
    level(b, 3, 50000 - d * 32000)
    r = e.simulate(b, s, "FM")
    assert at(r, 4).reason == "loss" and not at(r, 4).alert
    assert (r["decisions"].event == "ordinary").all()
    assert r["lines"].side.tolist() == [d]


def test_budget_and_order_priority():
    b, s = sample()
    change(s, 2, continuation=1)
    change(s, 4, continuation=1)
    level(b, 3, 34000)
    r = e.simulate(b, s, "SI")
    assert at(r, 2).reason == "spacing"
    assert at(r, 4).reason == "budget"
    assert at(r, 4).risk == 8025
    assert at(e.simulate(b, s, "SI", max_loss=1999), 1).reason == "budget"
    b, s = sample(n=14)
    for h in [3, 5, 7, 9]:
        change(s, h, continuation=1)
    level(b, 2, 52000)
    assert at(e.simulate(b, s, "SI"), 9).reason == "max_lines"
    assert at(e.simulate(b, s, "SI", qty=0.6), 3).reason == "exposure"
    assert at(e.simulate(b, s, "SI"), 3).exposure == 0.25
    run = e.Engine(e.prepare(b, s), e.Config("SI"))
    run.run(START + 5 * H4, final=False)
    assert len(run.s.positions) == 2 and run.s.pending["action"] == "ADD_BUY"
    assert run.s.avg == 51000
    run._request(START + 5 * H4, "REDUCE", "partial", 1)
    run.run(START + 5 * H4 + 120, final=False)
    assert len(run.s.positions) == 1 and not run.s.pending
    assert run.out["orders"][2]["status"] == "cancelled"
    assert run.s.avg == 50000
    run.run()
    assert not run.s.side and not run.s.pending and not run.s.positions


def test_studies():
    b, s = sample(n=72)
    change(s, 3, continuation=1, p_up=0.2)
    change(s, 4, local=-1)
    change(s, 4, 120, signal=-1)
    change(s, 4, 360, signal=-1)
    change(s, 6, trend=1)
    level(b, 3, 51000, 120)
    z = e.studies(b, s, "FI")
    rows = z["divergences"]
    assert set(rows.kind) == {"add", "alert", "trend"}
    assert rows[rows.kind == "alert"].equity.nunique() == 1
    assert rows.loc[(rows.kind == "alert") & (rows.branch == "I"), "reverse"].all()
    assert (
        rows.loc[(rows.kind == "alert") & (rows.branch == "confirm"), "reanalysis_reason"].iloc[0]
        == "need_lower"
    )
    assert z["ablations"].effect_fixed.iloc[0] == 225
    assert not rows.censored.any()
    assert not rows.gap.any()
    omitted = e.simulate(b, s, "FI", skip_add=START + 3 * H4)
    assert z["ablations"].without_replay.iloc[0] == omitted["daily"].net.sum()
    assert (
        z["ablations"].without_replay.iloc[0]
        == e.studies(b, s, "FI", full_replay=True)["ablations"].without_replay.iloc[0]
    )


def equivalent(a, b):
    assert a.keys() == b.keys()
    for key in a:
        pd.testing.assert_frame_equal(a[key], b[key], check_exact=False, rtol=1e-10, atol=1e-8)


def varied(n=40):
    rng = np.random.default_rng(42)
    b, s = sample(n=n)
    mid = 5_000_000 + rng.integers(-1000, 1001, len(b)).cumsum()
    b["open"] = np.r_[mid[0], mid[:-1]] / 100
    b["close"] = mid / 100
    b["high"] = b[["open", "close"]].max(axis=1) + 0.07
    b["low"] = b[["open", "close"]].min(axis=1) - 0.05
    s.signal = rng.choice([-1, 0, 1], len(s))
    s.continuation = rng.choice([-1, 0, 1], len(s))
    s["local"] = rng.choice([-1, 0, 1], len(s))
    s.trend = rng.choice([-1, 0, 1], len(s), p=[0.12, 0.76, 0.12])
    s.resume = rng.choice([-1, 0, 1], len(s))
    s.p_up = rng.uniform(0.2, 0.9, len(s))
    return b, s


@pytest.mark.parametrize("policy", e.POLICIES)
def test_parity_and_conservation(policy):
    b, s = varied()
    tape = e.prepare(b, s)
    r = e.simulate(tape, None, policy, carry=5, slippage=25, commission=3)
    slow = e.simulate(tape, None, policy, carry=5, slippage=25, commission=3, fast=False)
    equivalent(r, slow)
    d = r["daily"]
    q = r["baskets"]
    lines = r["lines"]
    o = r["orders"]
    assert d.net.sum() == pytest.approx(d.end_value.iloc[-1])
    assert d.net.sum() == pytest.approx(q.net.sum()) == pytest.approx(lines.net.sum())
    assert d.realized.sum() == pytest.approx(lines.net.sum())
    assert d.latent.sum() == pytest.approx(0, abs=1e-6)
    assert np.allclose(d.realized + d.latent, d.net)
    assert d.exposure.sum() == pytest.approx(q.exposure.sum())
    assert d.exposure.sum() == pytest.approx(
        (lines.qty * (lines.exit_time - lines.fill_time) / 60).sum()
    )
    assert d.fees.sum() == pytest.approx(lines.fees.sum())
    assert lines.fees.sum() == pytest.approx(
        (lines.qty * (153 + 5 * (lines.exit_time - lines.fill_time) / DAY)).sum()
    )
    assert np.allclose(lines.gross - lines.fees, lines.net)
    assert np.allclose(r["decisions"].equity, r["decisions"].realized + r["decisions"].latent)
    assert o.order_id.is_unique and o.status.isin(["filled", "cancelled"]).all()
    assert all(i < j for i, j in zip(q.exit_time.iloc[:-1], q.fill_time.iloc[1:], strict=True))


def test_flat_missing_day_and_partial():
    b, s = sample(n=20)
    b = b.loc[~b.time.between(START + DAY, START + 2 * DAY - 1)]
    s = s[s.t.isin(b.time + 60)]
    r = e.simulate(b, s, "FI", mode="flat")
    assert len(r["daily"]) == 3
    assert not r["daily"].traded.any() and r["daily"].net.eq(0).all()
    assert r["daily"].complete.tolist() == [True, True, False]
    assert r["lines"].empty and not r["decisions"].empty
    q = e.simulate(b, s, "FI", carry=2)
    assert q["baskets"].reason.iloc[0] == "gap"
    assert q["lines"].exit_time.iloc[0] == START + 2 * DAY
    assert q["daily"].net.sum() == pytest.approx(q["baskets"].net.sum())
    assert q["daily"].fees.sum() == pytest.approx(q["lines"].fees.sum())


def test_checkpoint(tmp_path):
    start = START - DAY
    b, s = sample(n=30, start=start)
    s.loc[s.t == start + 5 * H4, "continuation"] = 1
    s.loc[s.t == start + 9 * H4, "local"] = -1
    s.loc[s.t == start + 9 * H4 + 120, "signal"] = -1
    tape = e.prepare(b, s)
    path = tmp_path / "reprise.json"
    e.simulate(tape, None, "FI", checkpoint=path, until=start + 5 * H4)
    snap = json.loads(path.read_text())
    assert snap["state"]["pending"]["action"] == "ADD_BUY"
    assert snap["state"]["side"] == 1
    assert len(snap["state"]["positions"]) == 1
    pre = e.simulate(tape, None, "FI", checkpoint=path, until=START + 17 * 60, resume=True)
    assert len(pre["daily"]) == 1
    assert pre["daily"].fold.iloc[0] == 2020
    resumed = e.simulate(tape, None, "FI", checkpoint=path, resume=True)
    assert resumed["lines"].basket_id.tolist() == [1, 1, 2]
    direct = e.simulate(tape, None, "FI")
    for k, v in direct.items():
        pd.testing.assert_frame_equal(v, resumed[k], check_exact=True)
    equivalent(resumed, e.simulate(tape, None, "FI", checkpoint=path, resume=True))
    with pytest.raises(ValueError):
        e.simulate(tape, None, "SI", checkpoint=path, resume=True)
    b.loc[b.index[-1], "high"] += 0.01
    with pytest.raises(ValueError):
        e.simulate(b, s, "FI", checkpoint=path, resume=True)


def test_causality():
    b, s = varied()
    cutoff = START + 11 * H4
    r = e.simulate(b, s, "FI", until=cutoff)
    sub = e.simulate(b[b.time < cutoff], s[s.t <= cutoff], "FI", until=cutoff)
    equivalent(r, sub)
    b.loc[b.time >= cutoff, ["open", "high", "low", "close"]] = 1000.0
    s.loc[s.t > cutoff, "signal"] = 0
    equivalent(r, e.simulate(b, s, "FI", until=cutoff))
    with pytest.raises(AssertionError):
        dangerous = s.copy()
        dangerous.loc[dangerous.t == cutoff, "p_up"] = float(b.close.iloc[-1] < 5000)
        equivalent(r, e.simulate(b, dangerous, "FI", until=cutoff))


def test_missing_fill_and_horizon():
    b, s = sample()
    change(s, 3, continuation=1)
    b = b[b.time != START + 3 * H4]
    r = e.simulate(b, s, "FI")
    assert r["orders"].status.iloc[1] == "cancelled"
    assert r["baskets"].reason.iloc[0] == "gap"
    assert r["lines"].iloc[0].post_minutes == 0
    b, s = sample()
    b = b.loc[b.time <= START + 3 * H4]
    s = s[s.t.isin(b.time + 60)]
    change(s, 3, continuation=1)
    r = e.simulate(b, s, "FI")
    assert r["orders"].status.iloc[1] == "cancelled"
    assert r["baskets"].reason.iloc[0] == "boundary"
    assert len(r["lines"]) == 1
    assert e.studies(b, s, "FI")["divergences"].censored.all()


def test_timing_and_price_guards():
    b, s = sample()
    # Jeu artificiel exclusivement, la borne n’est jamais chargée.
    broken = b.iloc[-1:].copy()
    broken["time"] = e.RESERVED - 60
    with pytest.raises(ValueError):
        e.prepare(broken, s.iloc[:0])
    broken = b.copy()
    broken.loc[3, "time"] += 1
    with pytest.raises(ValueError):
        e.prepare(broken, s)
    with pytest.raises(ValueError):
        e.prepare(b, s.iloc[[0, 0]])
    broken = b.copy()
    broken.loc[3, "low"] += 0.01
    with pytest.raises(ValueError):
        e.prepare(broken, s)
    s.loc[2, "t"] += 15
    with pytest.raises(ValueError):
        e.prepare(b, s)


def test_extensions():
    b, s = sample(n=12)
    change(s, 3, continuation=1)
    change(s, 4, resume=1)
    assert at(e.simulate(b, s, "SI", mode="winning"), 3).reason == "not_winning"
    assert at(e.simulate(b, s, "SI", mode="resume"), 4).action == "ADD_BUY"
    assert at(e.simulate(b, s, "SI", mode="calendar"), 7).action == "ADD_BUY"
    change(s, 5, local=-1)
    change(s, 6, local=-1, lower=-1)
    for mode in ["lower", "h4"]:
        r = e.simulate(b, s, "SI", mode=mode)
        assert at(r, 5).action == "HOLD"
        assert at(r, 6).action == "CLOSE_ALL"
    r = e.simulate(b, s, "SI", mode="reduce")
    assert at(r, 5).action == "REDUCE"
    assert at(r, 6).lines == 1
    assert r["lines"].line_id.to_list() == [2, 1]
    assert at(e.simulate(b, s, "SI", mode="delay"), 5, 360).reason == "no_opposite"
    assert at(e.simulate(b, s, "SI", callback=lambda *args: "HOLD"), 5).action == "HOLD"
    with pytest.raises(ValueError):
        e.simulate(b, s, "SI", callback=lambda *args: "BUY")
    level(b, 3, 72000, 120)
    level(b, 4, 53500)
    r = e.simulate(b, s, "SI", mode="trailing")
    assert at(r, 5).reason == "trailing"
    level(b, 4, 45000)
    assert at(e.simulate(b, s, "SI"), 5).reason == "drawdown"
    assert at(e.simulate(b, s, "SI", max_days=0.25), 3).reason == "deadline"


def test_intervention():
    b, s = sample()
    t = START + 3 * H4
    assert at(e.simulate(b, s, "SI"), 3).action == "HOLD"
    r = e.simulate(b, s, "SI", force_add=t)
    assert at(r, 3).reason == "manual"
    assert len(r["lines"]) == 2
    with pytest.raises(ValueError):
        e.studies(b, s, "SI", force_add=t)


def test_nontrivial_removal():
    b, s = sample(n=21)
    change(s, 3, continuation=1)
    level(b, 3, 31000, 120)
    change(s, 5, trend=-1)
    level(b, 4, 54000, 120)
    change(s, 6, signal=1)
    measure = e.studies(b, s, "FI")
    row = measure["ablations"].iloc[0]
    assert row.rejoined == START + 6 * H4
    assert row.effect_fixed != row.effect_replay
    assert row.without_replay == e.simulate(b, s, "FI", skip_add=START + 3 * H4)["daily"].net.sum()


def test_schedule(tmp_path):
    b, s = sample(n=24, start=START - DAY)
    s.loc[s.t == START + H4, "trend"] = -1
    s.loc[s.t == START + 2 * H4, "signal"] = 1
    cfg = {2020: 0.4, 2021: 0.7}
    path = tmp_path / "dimension.json"
    e.simulate(b, s, "NI", qty_by_year=cfg, checkpoint=path, until=START)
    result = e.simulate(b, s, "NI", qty_by_year=cfg, checkpoint=path, resume=True)
    assert result["lines"].qty.tolist() == [0.4, 0.7]
    assert at(result, 1).exposure == 0.4
    assert at(result, 2).risk == pytest.approx(5600)
    with pytest.raises(ValueError):
        e.simulate(b, s, "FI", qty_by_year=cfg)
