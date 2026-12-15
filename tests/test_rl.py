import json

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from vol25.rl import EXIT, HOLD, LONG, PROTECT, REDUCE, Market, experiment, known_reward_test


def fixture(n=180):
    o = 100 + np.arange(n) * 0.1
    d = pd.DataFrame({"time": np.arange(n) * 60, "open": o, "high": o + 0.1, "low": o, "close": o + 0.1})
    p = np.random.default_rng(19).dirichlet([1, 4, 1], size=n)
    return d, p, np.ones(n)


@pytest.mark.parametrize("continuous", [False, True])
def test_gym_contract(continuous):
    env = Market(*fixture(), continuous=continuous, episode=60)
    check_env(env, skip_render_check=True)


def test_pending_delay_actions_and_reset():
    env = Market(*fixture(), random_start=False)
    x, _ = env.reset()
    _, _, _, _, start = env.step(LONG)
    assert start["exposure"] == 0 and start["execution_time"] is None
    _, _, _, _, next_info = env.step(HOLD)
    assert next_info["exposure"] == 1 and next_info["executed_signal_time"] == 60
    assert next_info["execution_time"] == 120
    env.step(PROTECT)
    assert env.pending_stop == 0.5
    env.step(REDUCE)
    assert env.pending == 0.5
    env.step(EXIT)
    assert env.pending == 0.0
    np.testing.assert_equal(x, env.reset()[0])


def test_future_and_incident():
    d, p, u = fixture()
    x = Market(d, p, u, random_start=False)
    d.loc[10:, "time"] += 60
    d.loc[10:, ["open", "high", "low", "close"]] += 15.0
    y = Market(d, p, u, random_start=False)
    np.testing.assert_equal(x.reset()[0], y.reset()[0])
    for _ in range(9):
        a = x.step(LONG)
        b = y.step(LONG)
        np.testing.assert_equal(a[0], b[0])
        assert a[1:] == b[1:]
    step = y.step(HOLD)
    assert step[2] and step[-1]["incident"]
    with pytest.raises(RuntimeError):
        y.step(HOLD)


def test_training_and_reload(tmp_path):
    assert known_reward_test()["accuracy"] == 1.0
    result = experiment(*fixture(), 100, tmp_path, steps=64)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(result) == 8 and len(metrics["airl_losses"]) == 3
    for name, v in result.items():
        assert len(v) == 80 and np.isin(v, [-1, 0, 1]).all()
        assert name in metrics["policies"]
    for folder in (tmp_path, tmp_path / "oracle_train_only"):
        assert np.load(folder / "demos.npz")["decision_time"].max() <= 6000


def test_continuous_increases_preserve_clock():
    d, p, u = fixture()
    d[["open", "high", "low", "close"]] = 100.0
    e = Market(d, p, u, continuous=True, random_start=False)
    e.reset()
    for j in range(61):
        _, _, _, _, info = e.step(np.array([0.1 + 0.01 * j, 1.0]))
    assert info["reason"] == "timeout"
    assert e.pos == 0
