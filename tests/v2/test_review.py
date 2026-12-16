"""Contre-épreuves CPU indépendantes. Tous les cours et résultats sont synthétiques."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from vol25.core import epoch, table
from vol25.v2 import native, scoring
from vol25.v2.neural import bank
from vol25.v2.portfolio import matched
from vol25.v2.portfolio_engine import Tape, confirm, simulate
from vol25.v2.portfolio_rl import Replay, fit_policy
from vol25.v2.splits import DAY, split
from vol25.v2.tab import fit_linear, linear_predict

START = epoch("2022-01-01")
N, TEST, CUT = 6000, 3400, 4973


@pytest.fixture
def workspace():
    top = Path(__file__).resolve().parents[2] / "artifacts/v2_16000/controle"
    top.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="revue-", dir=top) as name:
        yield Path(name)


def candles(n, flat=False):
    rng = np.random.default_rng(812)
    t = START + 60 * (np.arange(n) - TEST - 1)
    x = np.full(n + 1, 900000.0) if flat else 900000.0 + np.cumsum(rng.integers(-400, 401, n + 1))
    return pd.DataFrame(
        {
            "time": t,
            "open": x[:-1],
            "high": np.maximum(x[:-1], x[1:]),
            "low": np.minimum(x[:-1], x[1:]),
            "close": x[1:],
        }
    )


def pair():
    a = candles(N)
    a.loc[:800, "time"] -= 120
    b = a.copy()
    for k in ("open", "high", "low", "close"):
        b.loc[CUT:, k] += 42000.0 + 100 * np.arange(N - CUT)
    return a, b


def tape_from(bars, direction):
    data = pd.DataFrame({"decision_time": bars.time + 60, "signal": direction, "up": 0.5, "down": 0.5})
    return Tape.from_data(bars, data, np.ones(len(bars)))


def test_split_known_groups_only():
    stop = START + 30 * DAY
    t = np.arange(START - 380 * DAY, stop, 6 * 3600)
    cfg = {
        "horizons": [20160, 40320],
        "latency_minutes": 1,
        "embargo_minutes": 40321,
        "calibration_days": 90,
    }
    lab = pd.DataFrame({"label_end": t + DAY, "label_end28": t + DAY, "status": 2, "status28": 2})
    gap = cfg["embargo_minutes"] * 60
    right = START - 150 * DAY - gap
    k = np.searchsorted(t, right - gap)
    lab.loc[k - 1 : k, ["status", "status28"]] = 1
    x, info = split(t, [lab], 2022, stop, cfg)
    assert k - 2 in x["train"] and k - 1 not in x["train"]
    assert info["train"]["purged_unavailable_or_groups"] == 1
    for section in ("train", "valid", "cal"):
        assert info[section]["latest_resolution"] < info[section]["cutoff"]
        assert t[x[section][-1]] < info[section]["cutoff"] - gap
    lab.loc[t >= START, ["status", "status28"]] = 1
    y, info2 = split(t, [lab], 2022, stop, cfg)
    assert info == info2
    for key in x:
        np.testing.assert_array_equal(x[key], y[key])
    with pytest.raises(ValueError, match="Marge"):
        split(t, [lab], 2022, stop, dict(cfg, embargo_minutes=40320))


def test_scales_and_neighbors_are_causal(workspace):
    roots = workspace / "a", workspace / "b"
    for bars, root in zip(pair(), roots, strict=True):
        native.build(bars, root)
    for file in ["descriptors.npy", "partial.npy"]:
        a, b = [np.load(root / file) for root in roots]
        np.testing.assert_array_equal(a[:CUT], b[:CUT])
        assert (a[CUT:] != b[CUT:]).any()
    st = [native.Store(root).batch(np.array([801, TEST, CUT - 2, CUT - 1])) for root in roots]
    for branch in native.LENGTHS:
        np.testing.assert_array_equal(st[0][branch], st[1][branch])
    train = np.arange(180, 1380)
    groups = np.column_stack((train // 3, train // 4))
    votes = ((groups % 2) == 0).astype(int)
    outputs = []
    for root in roots:
        z = np.load(root / "descriptors.npy")[
            :, [0, 1, 2, 3, 4, 8, 9, 10, 12, 14, 17, 18, 20, 21]
        ].astype(float)
        z = (z - z[train].mean(0)) / np.maximum(1e-5, z[train].std(0))
        score, ids, distance, _ = bank(z[train], z[TEST::17], groups, votes, train)
        assert np.isin(ids, train).all()
        for side in (0, 1):
            episodes = groups[ids[:, side] - train[0], side]
            assert (np.diff(np.sort(episodes, axis=1), axis=1) > 0).all()
        outputs.append((score, ids, distance))
    before = np.arange(TEST, N, 17) < CUT
    for a, b in zip(*outputs, strict=True):
        np.testing.assert_array_equal(a[before], b[before])
    assert (outputs[0][1][~before] != outputs[1][1][~before]).any()


def synthetic_fold(root, bars):
    # Cibles de calibration seulement. Le lecteur ne peut obtenir aucune cible de test.
    table(root / "bars.parquet", bars)
    (root / "splits").mkdir()
    cal = np.arange(1400, 2100)
    infer = np.arange(1400, N)
    np.savez(
        root / "splits/2022.npz",
        cal=cal,
        tune=np.arange(2200, TEST),
        test=np.arange(TEST, N),
        infer=infer,
    )
    x = np.column_stack((bars.close - bars.open, bars.high - bars.low, bars.close.diff().fillna(0)))
    raw = []
    for side, sign in (("down", -1), ("up", 1)):
        outcome = (sign * x[:, 0] > 0).astype(int)
        known = np.arange(cal[-1] + 1)
        labels = pd.DataFrame(
            {"decision_time": bars.time + 60, "status": outcome, "label_end": bars.time + 180}
        )
        table(root / f"labels/{side}.parquet", labels.iloc[known])
        model = fit_linear(x[:1200], outcome[:1200], np.ones(1200))
        raw.append(linear_predict(model, x[infer]))
    # Un même logit remplace chaque tête pour contrôler l'intégration du scoreur.
    src = root / "tab/2022/42"
    src.mkdir(parents=True)
    for member in scoring.MEMBERS + scoring.NEIGHBORS:
        np.save(src / f"{member}.npy", np.column_stack(raw))
    scoring.worker((root, 2022, 42))
    folder = root / "scores/2022/42"
    d = pd.read_parquet(folder / "decisions.parquet")
    signals = pd.read_parquet(folder / "signals.parquet")
    history = pd.read_parquet(folder / "history.parquet")
    return Tape.from_data(bars.iloc[TEST:], d, np.ones(len(d))), d, signals, history


def test_predictions_alerts_confirmations_and_orders(workspace):
    a, b = [synthetic_fold(workspace / key, bars) for key, bars in zip("ab", pair(), strict=True)]
    n = CUT - TEST
    assert not a[1].iloc[n:].equals(b[1].iloc[n:])
    for i in (1, 2, 3):
        pd.testing.assert_frame_equal(a[i].iloc[:n], b[i].iloc[:n])
    ta, tb = a[0], b[0]
    assert ta.signal[:n].any()
    for width in (0, 1, 5, 15):
        ca, cb = [confirm(t.t, t.p, t.signal, width=width) for t in (ta, tb)]
        for u, v in zip(ca, cb, strict=True):
            np.testing.assert_array_equal(u[:n], v[:n])
    for kind in ("hold", "target", "reverse", "trailing", "policy", "model"):
        orders = []
        issued = []
        exits = []
        closed = []
        for tape in (ta, tb):
            commands = np.zeros((len(tape.t), 3), np.int8)
            commands[::37, :] = 1
            tr, _ = simulate(tape, tape.signal, kind, commands=commands, horizon=151)
            boundary = tape.t[n]
            issued.append(tr.loc[tr.decision_time <= boundary, ["decision_time", "side"]])
            exits.append(
                tr.loc[
                    (tr.exit_decision_time > 0) & (tr.exit_decision_time <= boundary),
                    ["exit_decision_time", "side"],
                ]
            )
            orders.append(
                tr.loc[tr.fill_time < boundary, ["decision_time", "fill_time", "side", "entry_price"]]
            )
            closed.append(tr.loc[tr.exit_time < boundary])
        assert len(orders[0]) and len(closed[0])
        pd.testing.assert_frame_equal(*issued)
        pd.testing.assert_frame_equal(*exits)
        pd.testing.assert_frame_equal(*orders)
        pd.testing.assert_frame_equal(*closed)


@pytest.mark.parametrize("d", [-1, 1])
def test_open_crossing_and_latency(d):
    bars = candles(8, flat=True)
    bars.loc[3:, ["open", "high", "low", "close"]] += d * 16000.01
    tape = tape_from(bars, [d] + [0] * 7)
    tr, _ = simulate(tape, tape.signal, "target")
    row = tr.iloc[0]
    assert row.fill_time == row.decision_time + 60 == tape.t[2]
    assert row.exit_time == row.first_target == tape.t[3]
    assert row.net == 15900.01
    bars.loc[2:, "time"] += 60
    broken = tape_from(bars, tape.signal)
    tr, rejected = simulate(broken, broken.signal, "target")
    assert tr.empty and rejected == 1


def test_replay_and_matched_fee():
    bars = candles(1750, flat=True)
    tape = tape_from(bars, np.zeros(len(bars), dtype=np.int8))
    replay = Replay(tape)
    rewards = []
    for i in range(len(replay.q)):
        _, r, done, _, summary = replay.step((2, 1, 0, 1)[i % 4])
        rewards.append(r)
    assert done
    tr, _ = simulate(tape, replay.sig, "model", commands=replay.cmd)
    assert len(tr) >= 2 and (tr.net == -100).all()
    assert summary["net"] == tr.net.sum() == pytest.approx(16000 * sum(rewards))
    sent = tr.reason == "model"
    assert sent.any() and (tr.exit_time[sent] - tr.exit_decision_time[sent] == 60).all()
    daily, bad, _, delta = matched(tape, tr, 42)
    assert bad == 0 and delta == 0
    np.testing.assert_array_equal(daily.sum(1), np.full(32, tr.net.sum()))


def test_delayed_exit_separates_mark_and_fill(workspace):
    bars = candles(4500, flat=True)
    changed = bars.copy()
    # Entrée en 2, état à la clôture de 121, exécution à l'ouverture de 123.
    changed.loc[123, ["open", "high", "low", "close"]] += 1000.0
    panels = []
    for key, frame in zip("ab", (bars, changed), strict=True):
        tape = tape_from(frame, np.zeros(len(frame), dtype=np.int8))
        fit_policy(tape, workspace / key)
        with np.load(workspace / key / "exit_policy.npz") as panel:
            panels.append((panel["X"][0, 0], panel["gains"][0, 0]))
    np.testing.assert_array_equal(panels[0][0], panels[1][0])
    assert panels[0][1] == -100 / 16000
    assert panels[1][1] == 900 / 16000


def test_future_read_is_caught_by_the_comparison():
    a, b = pair()
    # Témoin positif volontairement erroné, la clôture suivante est injectée.
    xa, xb = (frame.close.shift(-1).to_numpy() for frame in (a, b))
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(xa[:CUT], xb[:CUT])
    np.testing.assert_array_equal(np.flatnonzero(xa[:CUT] != xb[:CUT]), [CUT - 1])
