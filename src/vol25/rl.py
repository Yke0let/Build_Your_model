"""Causal portfolio environment, explicit-reward RL, imitation and inverse RL."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from time import perf_counter
from typing import ClassVar

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn
from torch.nn import functional as F

from .events import _arrays
from .sim import diagnostics, simulate

WAIT, LONG, SHORT, HOLD, REDUCE, EXIT, PROTECT = range(7)
OBS, ACT = 13, 7


class Market(gym.Env):
    """M1 mark-to-market. The decision at i enters the queue for open i+2."""

    metadata: ClassVar = {"render_modes": []}

    def __init__(
        self,
        df,
        probs,
        scale,
        continuous=False,
        cost=0.1,
        episode=256,
        random_start=True,
        drawdown_limit=5.0,
        risk_penalty=0.002,
        reward_model=None,
    ):
        self.t, self.p, self.u, self.valid = _arrays(df, scale)
        self.probs = np.asarray(probs, np.float32)
        if (
            len(df) < 3
            or self.probs.shape != (len(df), 3)
            or not np.isfinite(self.probs).all()
            or (self.probs < 0).any()
            or not np.allclose(self.probs.sum(axis=1), 1, atol=1e-4)
        ):
            raise ValueError("Need aligned, finite out-of-sample probabilities")
        if cost < 0 or risk_penalty < 0 or drawdown_limit <= 0 or episode < 2:
            raise ValueError("Invalid risk settings")
        self.cost, self.risk_penalty, self.limit = cost, risk_penalty, drawdown_limit
        self.valid &= np.isfinite(self.u) & (self.u > 0)
        self.random_start, self.continuous = random_start, continuous
        self.episode = min(episode, len(df) - 1)
        self.reward_model = reward_model
        self.observation_space = gym.spaces.Box(-20.0, 20.0, shape=(OBS,), dtype=np.float32)
        self.action_space = (
            gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            if continuous
            else gym.spaces.Discrete(ACT)
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "start" in options:
            self.i = int(options["start"])
        elif self.random_start:
            self.i = int(self.np_random.integers(0, len(self.t) - self.episode))
        else:
            self.i = 0
        if self.i < 0 or self.i >= len(self.t):
            raise ValueError("Bad start")
        self.end = min(self.i + self.episode, len(self.t) - 1)
        self.pos = self.pending = self.equity = self.peak = self.age = self.basis = 0.0
        self.protection = self.pending_stop = self.entry_scale = self.pending_scale = 1.0
        self.queued_time = None
        self.done = False
        return self._obs(), {}

    def _obs(self):
        i = self.i
        body = (self.p[i, 3] - self.p[i, 0]) / self.u[i] if self.valid[i] else 0.0
        unreal = self.pos * (self.p[i, 3] - self.basis) / self.entry_scale if self.pos else 0.0
        obs = np.array(
            [
                *self.probs[i],
                body,
                self.pos,
                self.pending,
                self.protection,
                self.pending_stop,
                self.equity,
                self.peak - self.equity,
                self.age / 60.0,
                unreal,
                float(self.valid[i]),
            ],
            np.float32,
        )
        return obs.clip(-20, 20)

    def _decode(self, action):
        if self.continuous:
            a = np.asarray(action)
            if a.shape != (2,) or not np.isfinite(a).all():
                raise ValueError("Bad action")
            return float(np.clip(a[0], -1, 1)), float(0.75 + 0.25 * np.clip(a[1], -1, 1))
        if not self.action_space.contains(action):
            raise ValueError("Bad action")
        if action in (LONG, SHORT):
            return (1.0 if action == LONG else -1.0), 1.0
        if action in (WAIT, EXIT):
            return 0.0, 1.0
        target = self.pending * 0.5 if action == REDUCE else self.pending
        return target, (0.5 if action == PROTECT else self.pending_stop)

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset required")
        state = self._obs()
        pending_source = self.queued_time
        self.queued_time = int(self.t[self.i] + 60)
        target, protection = self._decode(action)
        old = self.i
        j = old + 1
        incident = (
            j >= len(self.t) or not self.valid[old] or not self.valid[j] or self.t[j] != self.t[old] + 60
        )
        gross = turn = 0.0
        reason = "incident" if incident else "mark"
        executed = 0.0
        if not incident:
            op, high, low, close = self.p[j]
            # Mark the old holding to the first observable price, then rebalance.
            gross = self.pos * (op - self.p[old, 3]) / self.entry_scale
            turn = abs(self.pending - self.pos)
            if self.pending * self.pos <= 0:
                self.basis, self.entry_scale, self.age = op, self.pending_scale, 0.0
            elif abs(self.pending) > abs(self.pos):
                # An increase keeps the original risk clock. Blend the scale
                # harmonically, so the combined price sensitivity is additive.
                old_weight = abs(self.pos) / self.entry_scale
                new_weight = turn / self.pending_scale
                self.basis = (old_weight * self.basis + new_weight * op) / (old_weight + new_weight)
                self.entry_scale = abs(self.pending) / (old_weight + new_weight)
            self.pos, self.protection = self.pending, self.pending_stop
            executed = self.pos
            if self.pos:
                self.age += 1
                d = np.sign(self.pos)
                stop = self.basis - d * self.protection * self.entry_scale
                take = self.basis + d * 2 * self.entry_scale
                mark = close
                if low <= stop if d > 0 else high >= stop:
                    mark = min(stop, op) if d > 0 else max(stop, op)
                    reason = "stop"
                elif high >= take if d > 0 else low <= take:
                    mark, reason = take, "target"
                elif self.age >= 60:
                    reason = "timeout"
                gross += self.pos * (mark - op) / self.entry_scale
                if reason != "mark":
                    turn += abs(self.pos)
                    self.pos, self.age, target = 0.0, 0.0, 0.0
            self.i = j
        self.pending, self.pending_stop, self.pending_scale = target, protection, self.u[old]
        risk = self.risk_penalty * executed**2
        dd = self.peak - self.equity - gross + turn * self.cost * 0.5
        terminated = bool(incident or dd >= self.limit or self.i == len(self.t) - 1)
        truncated = bool(self.i >= self.end and not terminated)
        self.done = terminated or truncated
        if self.done:
            turn += abs(self.pos)
            self.pending = self.pos = 0.0
        fee = self.cost * turn * 0.5
        self.equity += gross - fee
        self.peak = max(self.peak, self.equity)
        reward = float(gross - fee - risk)
        nxt = self._obs()
        if self.reward_model is not None:
            reward = self.reward_model(state, int(action), nxt, self.done)
        info = {
            "decision_time": int(self.t[old] + 60),
            "executed_signal_time": pending_source,
            "execution_time": None if incident or pending_source is None else int(self.t[j]),
            "gross": float(gross),
            "fees": float(fee),
            "turnover": float(turn),
            "risk": float(risk),
            "net": float(gross - fee),
            "exposure": float(abs(executed)),
            "reason": reason,
            "drawdown": float(self.peak - self.equity),
            "incident": bool(incident),
            "queued": float(target),
        }
        return nxt, reward, terminated, truncated, info


def _mlp(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, outputs)
    )


class Reward(nn.Module):
    """AIRL transition discriminator with a state/action reward and potential shaping."""

    def __init__(self, features=OBS, actions=ACT, gamma=0.99):
        super().__init__()
        self.g = _mlp(features, actions)
        self.h = _mlp(features, 1)
        self.gamma = gamma

    def forward(self, s, a, nxt, done, logp):
        g = self.g(s).gather(1, a.long()[:, None]).squeeze(1)
        potential = self.gamma * (1.0 - done) * self.h(nxt).squeeze(1) - self.h(s).squeeze(1)
        return g + potential - logp

    def inferred(self, s, a, nxt, done):
        with torch.no_grad():
            return float(self.g(torch.as_tensor(s))[a])


def _expert(obs):
    gap = obs[2] - obs[0]
    if not obs[-1]:
        return EXIT
    if obs[9] > 2.0 or obs[11] < -0.6:
        return REDUCE if obs[5] else WAIT
    if abs(gap) > 0.035:
        return LONG if gap > 0 else SHORT
    if obs[5] and obs[11] > 0.5:
        return PROTECT
    if obs[5] and abs(gap) < 0.01:
        return EXIT
    return HOLD if obs[5] else WAIT


def _oracle(env):
    """Diagnostic one-bar hindsight. Only invoked on the training environment."""
    i = env.i + 2
    if i >= len(env.t) or env.t[i] != env.t[i - 2] + 120 or not env.valid[i]:
        return WAIT
    move = (env.p[i, 3] - env.p[i, 0]) / env.u[i - 2]
    return LONG if move > env.cost else SHORT if move < -env.cost else WAIT


def _roll(env, steps, seed, policy=None, oracle=False, human=None):
    state, _ = env.reset(seed=seed)
    rows = []
    for _ in range(steps):
        t = int(env.t[env.i] + 60)
        if policy is not None:
            action = int(policy.predict(state, deterministic=False)[0].item())
        elif oracle:
            action = _oracle(env)
        else:
            action = human[t] if human is not None and t in human else _expert(state)
        nxt, _, end, limit, _ = env.step(action)
        rows.append((state, action, nxt, float(end or limit), t))
        state = env.reset()[0] if end or limit else nxt
    return tuple(torch.as_tensor(np.asarray(col)) for col in zip(*rows))


def _clone(demos, path):
    model = _mlp(OBS, ACT)
    optim = torch.optim.Adam(model.parameters(), lr=0.005)
    s, a = demos[:2]
    for _ in range(80):
        ids = torch.randint(len(s), (min(128, len(s)),))
        loss = F.cross_entropy(model(s[ids]), a[ids])
        optim.zero_grad()
        loss.backward()
        optim.step()
    torch.save(model.state_dict(), path)
    reloaded = _mlp(OBS, ACT)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(model(s[:20]), reloaded(s[:20]))
    return reloaded.eval()


def _fit_disc(model, optim, expert, generated, policy, epochs=35):
    s, a, nxt, done = [torch.cat([x, y]) for x, y in zip(expert[:4], generated[:4])]
    done = done.float()
    y = torch.cat([torch.ones(len(expert[0])), torch.zeros(len(generated[0]))])
    with torch.no_grad():
        logp = policy.get_distribution(s).log_prob(a)
    for _ in range(epochs):
        idx = torch.randint(len(y), (min(128, len(y)),))
        logits = model(s[idx], a[idx], nxt[idx], done[idx], logp[idx])
        loss = F.binary_cross_entropy_with_logits(logits, y[idx])
        optim.zero_grad()
        loss.backward()
        optim.step()
    return float(loss.detach())


def known_reward_test(seed=42):
    """One-step contextual bandit, unique optimal action, random generator."""
    torch.manual_seed(seed)
    reward = Reward(1, 2)
    s = torch.tensor([[-1.0], [1.0]] * 128)
    a = (s[:, 0] > 0).long()

    def data(actions):
        return s, actions, torch.zeros_like(s), torch.ones(len(s))

    class Uniform:
        def get_distribution(self, state):
            return torch.distributions.Categorical(logits=torch.zeros(len(state), 2))

    loss = _fit_disc(
        reward,
        torch.optim.Adam(reward.parameters(), lr=0.01),
        data(a),
        data(torch.randint(2, (len(a),))),
        Uniform(),
        epochs=100,
    )
    with torch.no_grad():
        acc = (reward.g(s).argmax(1) == a).float().mean()
    return {"accuracy": float(acc), "loss": loss}


def _airl(factory, expert, steps, seed, path):
    reward = Reward()
    optimizer = torch.optim.Adam(reward.parameters(), lr=0.002)
    generator = PPO(
        "MlpPolicy",
        factory(),
        seed=seed,
        n_steps=32,
        n_epochs=3,
        batch_size=32,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
    )
    losses = []
    for round_id in range(3):
        generated = _roll(factory(), len(expert[0]), seed + round_id, policy=generator)
        loss = _fit_disc(reward, optimizer, expert, generated, generator.policy)
        losses.append(loss)
        old = copy.deepcopy(generator.policy).eval()

        def shaped(s, a, nxt, done, old=old):
            with torch.no_grad():
                obs = torch.as_tensor(s).unsqueeze(0)
                action = torch.tensor([a])
                lp = old.get_distribution(obs).log_prob(action)
                return float(
                    reward(obs, action, torch.as_tensor(nxt)[None], torch.tensor([float(done)]), lp)[0]
                )

        env = factory()
        env.reward_model = shaped
        generator.set_env(env)
        generator.learn(max(32, steps // 3), reset_num_timesteps=False)
    torch.save(reward.state_dict(), path / "reward.pt")
    frozen = Reward()
    frozen.load_state_dict(torch.load(path / "reward.pt", weights_only=True))
    frozen.eval()
    # Independent policy trained solely on the unshaped learned reward.
    env = factory()
    env.reward_model = frozen.inferred
    policy = PPO(
        "MlpPolicy",
        env,
        seed=seed + 1,
        n_steps=32,
        n_epochs=3,
        batch_size=32,
        policy_kwargs={"net_arch": [32, 32]},
        device="cpu",
    )
    policy.learn(steps)
    return policy, losses


def _actions(model, states):
    if model is None:
        return np.array([_expert(x) for x in states])
    if isinstance(model, nn.Module):
        with torch.no_grad():
            return model(torch.as_tensor(states)).argmax(1).numpy()
    return model.predict(states, deterministic=True)[0]


def _evaluate(env, model, path):
    """Fixed 256-minute test episodes. Batch independent, frozen-policy predictions."""
    n = len(env.t)
    signals = np.zeros(n, np.int8)
    records = []
    starts = list(range(0, n, env.episode))
    copies = [copy.copy(env) for _ in starts]
    states = [e.reset(options={"start": k})[0] for e, k in zip(copies, starts)]
    for offset in range(env.episode):
        active = [i for i, k in enumerate(starts) if k + offset < n]
        if not active:
            break
        actions = _actions(model, np.stack([states[i] for i in active]))
        for ix, a in zip(active, actions):
            e = copies[ix]
            t = starts[ix] + offset
            target, _ = e._decode(a)
            signals[t] = int(np.sign(target)) if abs(target) > 0.1 and e.valid[t] else 0
            if t == n - 1:
                continue
            nxt, reward, end, limit, info = e.step(a)
            records.append(dict(**info, reward=reward, action=float(np.ravel(a)[0])))
            if end or limit:
                nxt, _ = e.reset(options={"start": t + 1})
            states[ix] = nxt
    history = pd.DataFrame(records).sort_values("decision_time")
    history.to_parquet(path, index=False)
    totals = history[["gross", "fees", "turnover", "risk", "net", "reward"]].sum().to_dict()
    totals.update(
        mean_exposure=float(history.exposure.mean()),
        incidents=int(history.incident.sum()),
        max_episode_drawdown=float(history.drawdown.max()),
        exit_reasons=history.reason.value_counts().to_dict(),
        exposure_drift=float(
            history.exposure.iloc[n // 2 :].mean() - history.exposure.iloc[: n // 2].mean()
        ),
    )
    return signals, totals


def _timing(trades, df, u, probs):
    """Retrospective diagnostic using test prices, only called after freezing all models."""
    rows = []
    t = df.time.to_numpy()
    c = df.close.to_numpy()
    o = df.open.to_numpy()
    for r in trades.itertuples():
        i = np.searchsorted(t, r.decision_time - 60)
        k = np.searchsorted(t, r.fill_time)
        j = np.searchsorted(t, r.exit_time)
        ideal = k + np.argmin(r.side * o[k:j])
        observed = r.side * (c[j - 1] - o[k]) / u[i]
        p = probs[i, 2 if r.side > 0 else 0]
        rows.append(
            {
                "decision_time": r.decision_time,
                "late_optimum_minutes": int(ideal - k),
                "missed_atr": float(r.side * (o[k] - o[ideal]) / u[i]),
                "mae": r.mae,
                "forecast_direction": float(p),
                "observed_atr": float(observed),
                "net": r.net,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "decision_time",
            "late_optimum_minutes",
            "missed_atr",
            "mae",
            "forecast_direction",
            "observed_atr",
            "net",
        ],
    )


def experiment(df, probs, scale, split, out, seed=42, steps=128, *, human_file=None):
    """Chronological OOF training predictions must be supplied by the outer fold runner."""
    if split < 32 or split > len(df) - 3 or steps < 32:
        raise ValueError("Insufficient training or validation observations")
    path = Path(out)
    path.mkdir(exist_ok=True, parents=True)
    (path / "oracle_train_only").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    toy = known_reward_test(seed)
    if toy["accuracy"] < 0.99:
        raise RuntimeError("AIRL positive control failed")
    torch.manual_seed(seed)
    probs, scale = np.asarray(probs), np.asarray(scale)

    def factory(cont=False):
        return Market(df.iloc[:split], probs[:split], scale[:split], continuous=cont)

    human = None
    if human_file:
        human_table = pd.read_csv(human_file)
        if (
            not human_table.action.isin(range(ACT)).all()
            or not human_table.decision_time.isin(df.time.iloc[:split] + 60).all()
            or human_table.decision_time.duplicated().any()
        ):
            raise ValueError("Use only feasible training-period human actions")
        human = dict(zip(human_table.decision_time, human_table.action))
    demonstrations = _roll(factory(), min(steps, 4096), seed, human=human)
    oracle = _roll(factory(), min(steps, 4096), seed, oracle=True)
    for folder, rows in [(path, demonstrations), (path / "oracle_train_only", oracle)]:
        np.savez_compressed(
            folder / "demos.npz", **dict(zip(["s", "a", "next", "done", "decision_time"], rows))
        )
    models = {
        "same_signal_rule": None,
        "bc": _clone(demonstrations, path / "bc.pt"),
        "bc_oracle_train_only": _clone(oracle, path / "oracle_train_only" / "bc.pt"),
    }
    metadata = {
        "known_reward": toy,
        "seed": seed,
        "steps": steps,
        "training_end": int(df.time.iloc[split - 1] + 60),
        "human_file": str(human_file) if human_file else None,
        "policies": {},
    }
    for name, algo in [("dqn", DQN), ("ppo", PPO), ("ppo_cont", PPO), ("sac", SAC), ("airl", PPO)]:
        start = perf_counter()
        continuous = name in ("ppo_cont", "sac")
        if name == "airl":
            m, losses = _airl(factory, demonstrations, steps, seed, path)
            metadata["airl_losses"] = losses
        else:
            vec = DummyVecEnv([lambda c=continuous: factory(c) for _ in range(2)])
            args = (
                {"n_steps": 32, "batch_size": 32, "n_epochs": 3}
                if algo == PPO
                else {
                    "buffer_size": 8192,
                    "learning_starts": 16,
                    "batch_size": 32,
                    "train_freq": 2,
                    "gradient_steps": 1,
                }
            )
            m = algo(
                "MlpPolicy", vec, device="cpu", seed=seed, policy_kwargs={"net_arch": [32, 32]}, **args
            )
            m.learn(steps)
        m.save(path / name)
        checked = algo.load(path / name, device="cpu")
        sample = demonstrations[0][:32].numpy()
        np.testing.assert_allclose(_actions(m, sample), _actions(checked, sample))
        models[name] = checked
        metadata["policies"][name] = {"seconds": perf_counter() - start, "steps": int(m.num_timesteps)}
    test = df.iloc[split:].reset_index(drop=True)
    x, u = probs[split:], scale[split:]
    answer = {}
    for name, policy in models.items():
        env = Market(test, x, u, continuous=name in ("ppo_cont", "sac"), random_start=False)
        sig, metrics = _evaluate(env, policy, path / f"{name}_portfolio.parquet")
        tr = simulate(test, sig, u, source=name)
        _timing(tr, test, u, x).to_parquet(path / f"{name}_timing.parquet", index=False)
        metadata["policies"].setdefault(name, {}).update(
            portfolio=metrics, common=diagnostics(tr, len(test))
        )
        answer[name] = sig
    (path / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    return answer
