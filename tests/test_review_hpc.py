"""Independent invariants for the simulation, reinforcement and discovery implementations."""

import numpy as np
import pandas as pd
import pytest
import torch

from vol25 import discovery, rl, sim
from vol25.discovery_families import spaced
from vol25.discovery_models import Tokens


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _bars(n=100):
    return pd.DataFrame(
        {"time": np.arange(n) * 60, "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0}
    )


@pytest.mark.parametrize("side", [1, -1])
def test_limit_never_paid_through(side):
    frame = _bars()
    frame.loc[2, "low"] = 99.0
    frame.loc[2, "high"] = 101.0
    sig = np.zeros(len(frame))
    sig[0] = side
    order = sim.simulate(frame, sig, np.ones(len(frame)), entry="pullback", tick=0.2, pullback=0.25)
    assert len(order) == 1
    limit = 100 - side * 0.25
    assert side * (order.entry_price.iloc[0] - limit) <= 1.0e-8
    assert order.fill_time.iloc[0] > order.decision_time.iloc[0]


def test_chronology_and_execution_ambiguity():
    frame = _bars()
    frame.loc[2, ["low", "high"]] = [98.0, 103.0]
    signal = np.zeros(len(frame))
    signal[0] = 1
    args = frame, signal, np.ones(len(frame))
    trades = sim.simulate(*args)
    assert trades.ambiguous.iloc[0] and trades.net.iloc[0] == pytest.approx(-1.1)
    # Duplicate tick timestamps preserve within-second order.
    t = pd.DataFrame({"time": [120, 120, 120], "bid": [100.0, 103.0, 98.0], "ask": [100.0, 103.0, 98.0]})
    known = sim.simulate(*args, ticks=t)
    assert not known.ambiguous.iloc[0]
    assert known.net.iloc[0] == pytest.approx(1.9)
    pd.testing.assert_frame_equal(known, sim.simulate(*args, ticks=t, fast=False))


def test_continuous_position_must_age_despite_additions():
    frame = _bars()
    env = rl.Market(
        frame,
        np.tile([0.2, 0.6, 0.2], (len(frame), 1)),
        np.ones(len(frame)),
        continuous=True,
        random_start=False,
        risk_penalty=0.0,
    )
    env.reset(seed=42)
    dates = []
    for k in range(61):
        *_, detail = env.step([0.2 + k * 0.001, 1.0])
        if detail["execution_time"] is not None:
            dates.append(detail["execution_time"] - detail["executed_signal_time"])
    assert detail["reason"] == "timeout"
    assert dates == [60] * 60
    assert env.pos == 0.0


def test_rl_decision_cannot_see_next_bar():
    original = _bars()
    changed = original.copy()
    changed.loc[2:, ["open", "close", "low", "high"]] += 1.0
    probs = np.tile([0.2, 0.6, 0.2], (len(original), 1))
    observations = []
    for frame in [original, changed]:
        env = rl.Market(frame, probs, np.ones(len(frame)), random_start=False)
        obs0, _ = env.reset(seed=42)
        obs1, *_, info = env.step(rl.LONG)
        assert info["execution_time"] is None
        observations.append([obs0, obs1])
    np.testing.assert_array_equal(*observations)


@pytest.mark.parametrize("name", ["llama", "gpt"])
def test_autoregressive_token_prefix(name):
    torch.manual_seed(32)
    net = Tokens(name).eval()
    tokens = torch.randint(0, 32, (3, 32))
    altered = tokens.clone()
    altered[:, 12:] = (tokens[:, 12:] + 13) % 32
    with torch.no_grad():
        torch.testing.assert_close(net.encode(tokens)[:, :12], net.encode(altered)[:, :12])


def test_spaced_uses_full_label_horizon():
    t = np.array([0, 92 * 60, 93 * 60, 185 * 60, 186 * 60])
    assert np.all(np.diff(t[spaced(t, np.full(len(t), -1))]) >= (32 + 1 + 60) * 60)


def test_connected_episode_not_a_second_neighbor():
    t = np.arange(5) * 120 * 60
    ids = np.array([99, 99, -1, -1, 114])
    np.testing.assert_array_equal(spaced(t, ids), [0, 2, 3, 4])


@pytest.mark.parametrize("method", discovery.METHODS)
def test_frozen_discovery_no_future_batch_dependence(method):
    torch.manual_seed(15)
    model = discovery.build(method).eval()
    x = torch.randn(3, 32, 5, 7)
    x[..., 5] = 1.0
    x[..., 1] = x[..., 0].maximum(x[..., 3]) + 0.2
    x[..., 2] = x[..., 0].minimum(x[..., 3]) - 0.2

    def read(a):
        if method in discovery.REPRESENTATIONS:
            return model.encode(a)
        return model(a)[0]

    with torch.no_grad():
        prefix = read(x[:1])
        x[1:] *= 10
        torch.testing.assert_close(prefix, read(x)[:1], atol=1.0e-5, rtol=1.0e-5)
