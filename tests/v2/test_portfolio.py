"""V2.1. Contrôle des prix, de l'horloge, des politiques et de la collecte sans futur."""

import json
import tempfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from V25_LAB_16000.vol25_v21.exits import ExitPolicy
from V25_LAB_16000.vol25_v21.irl import CausalExitIRL, ExitDemo
from vol25.core import RESERVED
from vol25.v2.portfolio import matched, report, shifted
from vol25.v2.portfolio_engine import CADENCE, FEE, STOP, TARGET, Tape, confirm, simulate
from vol25.v2.portfolio_irl import collect, recovery
from vol25.v2.portfolio_rl import DelayedExit, Replay, fit_policy, transition


@pytest.fixture
def folder():
    path = Path("artifacts/v2_16000/portfolio_tests")
    path.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path) as d:
        yield Path(d)


def market(n=12, d=1):
    t = np.arange(n) * 60 + 1640995200
    signal = np.zeros(n, np.int8)
    signal[0] = d
    return Tape(t, np.full((n, 4), 90000000, np.int64), np.full((n, 2), 0.5), signal, np.full(n, 100.0))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("incr", [-1, 0, 1])
def test_strict_and_entry_latency(side, incr):
    tape = market(d=side)
    tape.p[:2] += side * 3000000
    tape.p[2, 1 if side == 1 else 2] += side * (TARGET + incr)
    tr, rejected = simulate(tape, tape.signal, "target")
    row = tr.iloc[0]
    assert rejected == 0 and len(tr) == 1
    assert row.entry_price == 900000 and row.fill_time - row.decision_time == 60
    assert row.reason == ("target" if incr > 0 else "boundary")
    assert row.net == pytest.approx(15900.01 if incr > 0 else -100)
    assert row.net_atr == pytest.approx(row.net / 100)
    assert (row.first_target > 0) == (incr > 0)
    assert row.exit_time >= row.first_target


@pytest.mark.parametrize("side", [-1, 1])
def test_ambiguous_and_open_first(side):
    tape = market(d=side)
    j = 3
    tape.p[j, 1 if side == 1 else 2] += side * (TARGET + 1)
    tape.p[j, 2 if side == 1 else 1] -= side * STOP
    lo, _ = simulate(tape, tape.signal, "target")
    hi, _ = simulate(tape, tape.signal, "target_high")
    assert lo.ambiguous.item() and hi.ambiguous.item()
    assert lo.gross.item() == -8000 and hi.gross.item() == 16000.01
    tape.p[j, 0] += side * (TARGET + 1)
    tr, _ = simulate(tape, tape.signal, "target")
    assert tr.first_target.item() == tr.exit_time.item() == tape.t[j]
    assert not tr.ambiguous.item() and not tr.post_target.item()
    hold, _ = simulate(tape, tape.signal, "hold")
    assert not hold.ambiguous.item() and hold.first_target.item() == tape.t[j]
    tape.p[j, 0] = tape.p[2, 0] - side * STOP
    tr, _ = simulate(tape, tape.signal, "target_high")
    assert not tr.ambiguous.item() and tr.reason.item() == "stop"


def test_hold_after_target_correction_reentry_and_flip():
    t = market(n=24)
    t.p[3] += TARGET + 1
    t.p[4] += 1000000
    t.p[5:] += 2500000
    t.signal[[1, 4, 7, 13]] = [-1, -1, 1, -1]
    base, _ = simulate(t, t.signal, horizon=4)
    target, _ = simulate(t, t.signal, "target", horizon=4)
    assert base.side.tolist() == [1, 1, -1]
    assert base.reentry.tolist() == [False, True, False]
    assert base.unnecessary_flip.tolist() == [False, False, True]
    assert base.iloc[0].post_target and base.iloc[0].drawdown == 6000.01
    assert base.iloc[0].net == 24900 and target.iloc[0].net == 15900.01
    tr, _ = simulate(t, t.signal, "trailing")
    assert tr.iloc[0].reason == "boundary"


def test_trailing_only_finalized_extreme():
    market_data = market()
    market_data.p[2, 1] += 1000000
    market_data.p[2, 3] += 500000
    market_data.p[3, :] += 100000
    tr, _ = simulate(market_data, market_data.signal, "trailing")
    assert tr.reason.item() == "trailing" and tr.exit_time.item() == market_data.t[3]
    assert tr.gross.item() == 1000


def test_entry_rejected_gap_and_exit_gap():
    t = market()
    t.t[2:] += 60
    tr, rejected = simulate(t, t.signal)
    assert tr.empty and rejected == 1
    t.t[2] -= 60
    t.p[3] -= 1500000
    tr, _ = simulate(t, t.signal)
    assert tr.reason.item() == "gap" and tr.gross.item() == -15000
    assert tr.exit_time.item() == t.t[3]


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("nth", [1, 2, 3])
def test_closed_h4_and_m1(side, nth):
    t = market(n=1200, d=side)
    t.p[:, 3] += side * 10000
    for width, index in [(1, nth), (240, (nth + 1) * 240 - 1)]:
        signal, origin = confirm(t.t, t.p, t.signal, width, nth)
        assert np.flatnonzero(signal).tolist() == [index]
        assert signal[index] == side and origin[index] == 0
        tr, _ = simulate(t, signal, triggers=origin)
        assert tr.trigger_time.item() == t.t[0] + 60
        assert tr.delay_minutes.item() == index + 1
    t.p[1, 3] -= side * 200000
    signal, _ = confirm(t.t, t.p, t.signal, 0, 1)
    assert np.flatnonzero(signal).tolist() == [2]


def test_shift_respects_wall_clock_and_abstention():
    t = market(n=2890)
    t.t[2:] += 60
    assert np.flatnonzero(shifted(t.t, t.signal, 1)).tolist() == [1439]
    tr, _ = simulate(t, t.signal * 0)
    metrics, daily, excess = report(t, tr, 42)
    assert not daily.any() and not excess.any() and metrics["days"] == 3
    assert np.isnan(metrics["expectancy"]) and metrics["net_per_day"] == 0


def test_matched_exposure_and_daily_accounting():
    t = market(n=4000)
    t.p += np.arange(len(t.t))[:, None] * 100
    t.signal[[1500, 3200]] = [-1, 1]
    tr, _ = simulate(t, t.signal, horizon=11)
    ref, fallback, _, measured = matched(t, tr, 42)
    assert not fallback and measured == 0
    np.testing.assert_allclose(ref.sum(1), 10 - 300)
    metrics, daily, delta = report(t, tr, 42)
    np.testing.assert_allclose(daily, [-90, -110, -90])
    assert not delta.sum() and metrics["mean"] == 0
    assert metrics["random_exposure_delta"] == 0 and metrics["post_target"] == 0


def test_orders_observe_current_state_only_and_two_decisions():
    t = market()
    t.signal[2:6] = -1
    t.probs[3] = [0.9, 0.1]
    t.p[3, 3] -= 1
    t.p[5] += 12300
    tr, _ = simulate(t, t.signal, "reverse")
    assert tr.order.item() == 3 and tr.exit_time.item() == tr.exit_decision_time.item() + 60
    assert tr.net.item() == 23
    t.p[5:] += 50000
    t.probs[4:] = [0.2, 0.8]
    t.signal[6] = -1
    again, _ = simulate(t, t.signal, "reverse")
    assert again.iloc[0].order == 3 and again.iloc[0].net == 523
    assert again.side.tolist() == [1, -1] and again.iloc[1].decision_time > again.iloc[0].exit_time


def test_kit_parity_and_delayed_fill_distinct(folder):
    x = np.random.default_rng(42).normal(size=(50, 12, 4))
    core = ExitPolicy().fit(x, x[:, :, 0])
    adapted = DelayedExit().fit(x, x[:, :, 0])
    np.testing.assert_array_equal(core.predict_exit(x), adapted.predict_exit(x))
    t = market(n=5500)
    t.p[CADENCE + 3] += 5000
    fit_policy(t, folder)
    with np.load(folder / "exit_policy.npz") as data:
        assert data["X"][0, 0, 0] == -FEE / TARGET
        assert data["gains"][0, 0] == (5000 - FEE) / TARGET
        assert np.all(data["entry"][1:] > data["end"][:-1])
    params = np.zeros((1, 5))
    params[0, 4] = -1
    tr, _ = simulate(t, t.signal, "policy", policy=params)
    assert tr.order.item() == CADENCE + 1 and tr.reason.item() == "policy" and tr.net.item() == -50


def test_replay_incremental_rewards_and_grand_total():
    t = market(n=1500)
    t.p += np.arange(len(t.t))[:, None] * 100
    env = Replay(t)
    _, _ = env.reset()
    r = 0.0
    for a in [2, 2, 0, 0, 1, 1]:
        x, reward, done, _, info = env.step(a)
        r += reward
        assert r * 16000 == pytest.approx(info["net"])
    assert done and not x.any()
    trades, _ = simulate(t, env.sig, "model", commands=env.cmd)
    assert trades.side.tolist() == [1, -1]
    assert trades.net.sum() == pytest.approx(r * 16000)
    assert trades.gross.sum() - trades.net.sum() == 200


def test_markov_recovery_provenance_and_likelihood(folder):
    stats = recovery(folder)
    assert all(m["converged"] for m in stats["irls"])
    assert stats["irls"][0]["max_weight_error"] < 0.03
    assert stats["irls"][0]["mae_to_policy"] < stats["direct"]["mae_to_policy"]
    demo = ExitDemo([0], [1], [1], [1], "synthetic_test", False)
    with pytest.raises(ValueError, match="provenance"):
        CausalExitIRL(2).fit([[1]], np.zeros((1, 2, 1)), [demo], cutoff=10, model_available_at=1)


def test_masked_collection_logs_abstentions_errors_and_early_exits():
    t = market(n=40)
    action = iter(["bad", "n", "v", "c", "s"])
    stream = StringIO()
    seen = []

    def ask(prompt):
        seen.append(prompt)
        return next(action)

    t.p[12] += 123456
    collect(t, stream, ask, step=3)
    rows = [json.loads(x) for x in stream.getvalue().splitlines()]
    assert [row["action"] for row in rows] == ["invalid", "abstain", "sell", "keep", "leave", "executed"]
    assert all(row["provenance"] == "synthetic_test" for row in rows)
    assert all(row["decided_at"] >= row["available_at"] for row in rows[:-1])
    assert rows[-1]["time"] == rows[-2]["decided_at"] + 60 and rows[-1]["early"]
    assert "901234.56" not in str(seen) and rows[-1]["net"] == -1334.56


@pytest.mark.parametrize(("bars", "forced", "expected"), [(5, False, "incomplete"), (9, True, "forced")])
def test_masked_collection_rejects_terminal_substitute(bars, forced, expected):
    tape = market(n=bars)
    action = iter(["a", "s"])
    stream = StringIO()
    if forced:
        tape.p[5, 2] -= STOP
    collect(tape, stream, lambda _: next(action), step=3)
    row = json.loads(stream.getvalue().splitlines()[-1])
    assert row["action"] == expected and not row["early"]


def test_transition_predictions_invariant_to_later_prices(folder):
    t = market(n=12000)
    rng = np.random.default_rng(789)
    t.p += np.cumsum(rng.integers(-30000, 30000, len(t.t)))[:, None]
    h = t.part(0, 9000)
    test = t.part(9000, None)
    transition(h, test, folder)
    first = pd.read_parquet(folder / "transition.parquet")
    test.p[1500:] += 100000
    test.probs[1500:] = [0.0, 1.0]
    transition(h, test, folder)
    later = pd.read_parquet(folder / "transition.parquet")
    past = first.decision_time <= test.t[1500]
    pd.testing.assert_frame_equal(first[past], later[past])
    np.testing.assert_allclose(first[["reverse", "correction", "flat", "continue"]].sum(axis=1), 1.0)
    assert json.loads((folder / "transition.json").read_text())["train_last"] < test.t[0] + 60


def test_lock_rejects_decision_past_development_period():
    bars = pd.DataFrame({"time": [RESERVED - 180, RESERVED - 120, RESERVED - 60]})
    with pytest.raises(ValueError, match="Grille"):
        Tape.from_data(bars, None, None)


def audit(profile):
    """Contrôle de résultats locaux déjà produits, sans relancer les entraînements."""
    import torch
    from stable_baselines3 import DQN, PPO

    from vol25.v2.portfolio_rl import actions, anchors

    torch.set_num_threads(1)
    base = Path("artifacts/v2_16000") / profile
    root = base / "portfolio"
    metrics = pd.read_csv(root / "results.csv")
    costs = pd.read_csv(root / "costs.csv")
    bars = pd.read_parquet(base / "bars.parquet", columns=["time", "open", "high", "low", "close"])
    for (year, seed), rows in metrics.groupby(["year", "seed"]):
        folder = root / str(year) / str(seed)
        src = base / "scores" / str(year) / str(seed)
        calendar = pd.read_parquet(folder / "daily.parquet")
        paired = pd.read_parquet(folder / "paired_daily.parquet")
        tr = pd.read_parquet(folder / "trades.parquet")
        with np.load(folder / "exit_policy.npz") as policy:
            assert np.all(policy["entry"][1:] > policy["end"][:-1])
            last = policy["end"][-1]
        df = pd.read_parquet(src / "decisions.parquet")
        tape = Tape.from_data(bars.iloc[df.i], df, np.ones(len(df)))
        assert last < tape.t[0] + 60
        np.testing.assert_array_equal(tr.fill_time, tr.decision_time + 60)
        np.testing.assert_array_equal(tr.fill_time, tape.t[tr.a])
        np.testing.assert_allclose(tr.entry_price, tape.p[tr.a, 0] / 100)
        np.testing.assert_allclose(tr.net, tr.gross - 100, atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            tr.gross, tr.side * (tr.exit_price - tr.entry_price), atol=1e-7, rtol=0
        )
        assert (tr.first_target <= tr.exit_time).all()
        assert (tr.exit_time < RESERVED).all()
        ref = tr.loc[tr.name.eq("consensus"), ["fill_time", "side"]]
        check = costs[(costs.year == year) & (costs.seed == seed)]
        assert {0, 50, 100, 200} == set(check.cost)
        for row in rows.itertuples(index=False):
            lot = tr[tr.name.eq(row.name)]
            assert len(lot) == row.trades
            np.testing.assert_allclose(calendar[row.name].sum(), row.net, atol=1e-7, rtol=0)
            np.testing.assert_allclose(paired[row.name].mean(), row.mean, atol=1e-7, rtol=0)
            c = check[check.name.eq(row.name)]
            np.testing.assert_allclose(row.gross - row.trades * c.cost, c.net, atol=1e-7, rtol=0)
            np.testing.assert_allclose(row.exposure, lot.bars.sum() / (1440 * len(calendar)))
            assert (lot.fill_time.to_numpy()[1:] > lot.exit_time.to_numpy()[:-1]).all()
            if row.name.startswith("fixed_"):
                np.testing.assert_array_equal(lot[["fill_time", "side"]], ref)
        act = pd.read_parquet(folder / "rl_actions.parquet")
        np.testing.assert_array_equal(act.decision_time, tape.t[anchors(tape)] + 60)
        history = pd.read_parquet(src / "history.parquet")
        assert history.decision_time.max() < df.decision_time.min()
        for name, algo in [("dqn", DQN), ("ppo", PPO)]:
            # Poids locaux produits par la présente campagne.
            model = algo.load(folder / f"{name}.zip", device="cpu")
            sig, cmd, expected = actions(model, tape)
            np.testing.assert_array_equal(
                expected, act[[f"{name}_{s}" for s in ["short", "flat", "long"]]]
            )
            replay, _ = simulate(tape, sig, "model", commands=cmd)
            actual = tr[tr.name.eq(f"portfolio_{name}")]
            cols = ["side", "fill_time", "exit_time", "net", "order"]
            np.testing.assert_array_equal(replay[cols], actual[cols])
            trace = pd.read_parquet(folder / f"{name}_rewards.parquet")
            np.testing.assert_allclose(trace.reward.cumsum() * 16000, trace.net, atol=1e-7, rtol=0)
        compare = pd.read_parquet(folder / "transition.parquet")
        p = compare[["continue", "correction", "reverse", "flat"]].to_numpy()
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        beyond = json.loads((folder / "same_exits.json").read_text())
        print(
            f"OK {profile} {year} {seed} / {len(rows)} scénarios / {len(tr)} lignes / "
            f"{len(calendar)} jours / {len(ref)} entrées communes / {beyond['hit_target']} franchissements / "
            f"maintien contre objectif {beyond['gain_beyond']['hold']:.2f} unités"
        )
    print(
        "IRL synthétique",
        [x["converged"] for x in json.loads((root / "irl_recovery.json").read_text())["irls"]],
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Audit des sorties figées du portefeuille")
    parser.add_argument("--profile", required=True, choices=["smoke", "research"])
    audit(parser.parse_args().profile)
