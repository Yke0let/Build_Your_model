"""Arrêt avec latence et apprentissage de cibles de position au pas H4."""

from itertools import pairwise
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from V25_LAB_16000.vol25_v21.exits import ExitPolicy, _fit_value, _value
from vol25.core import atomic, save, table

from .portfolio_engine import (
    CADENCE,
    HORIZON,
    STEPS,
    STOP,
    TARGET,
    ledger,
    net_cents,
    simulate,
    state,
)


class DelayedExit(ExitPolicy):
    """Adaptation de la régression à rebours du kit. X0 est le mark, gains le fill."""

    def fit(self, X, net):
        x = np.asarray(X, float)
        gains = np.asarray(net, float)
        if (
            x.ndim != 3
            or x.shape[:2] != gains.shape
            or not np.isfinite(x).all()
            or not np.isfinite(gains).all()
        ):
            raise ValueError("Panel invalide")
        n, steps, self.n_features_ = x.shape
        if n < 2:
            raise ValueError("Au moins deux trajectoires requises")
        cuts = np.linspace(0, n, min(self.blocks, n) + 1, dtype=int)
        future = gains[:, -1].copy()
        previous = [future[:a].copy() for a in cuts[1:-1]]
        models = []
        for t in range(steps - 2, -1, -1):
            first = 0 if t == steps - 2 else cuts[1]
            models.append(_fit_value(x[first:, t], future[first:], self.ridge))
            if not t:
                break
            for j, (a, b) in enumerate(pairwise(cuts[1:])):
                aux = _fit_value(x[:a, t], previous[j], self.ridge)
                # Le choix compare deux variables connues, seul le gain d'entraînement est retardé.
                close = x[:b, t, 0] >= _value(aux, x[:b, t])
                previous[j] = np.where(close[:a], gains[:a, t], previous[j])
                future[a:b] = np.where(close[a:b], gains[a:b, t], future[a:b])
        self.models_ = tuple(reversed(models))
        return self

    def parameters(self):
        return np.asarray([np.r_[beta, base - center @ beta] for center, beta, base in self.models_])


def fit_policy(tape, out):
    # Une trajectoire par journée complète, sans recouvrement, direction décidée avant entrée.
    t, p = tape.t, tape.p
    out = Path(out)
    xx, gg, starts, ends = [], [], [], []
    i = 0
    while i + STEPS * CADENCE + 3 < len(t):
        a = i + 2
        b = a + STEPS * CADENCE + 1
        if t[b] != t[i] + (b - i) * 60:
            i += 1
            continue
        d = 1 if tape.probs[i, 1] >= tape.probs[i, 0] else -1
        orient = d * (p[a : b + 1] - p[a, 0])
        high = orient[:, 1 if d == 1 else 2]
        low = orient[:, 2 if d == 1 else 1]
        best = np.maximum.accumulate(high)
        stops = np.flatnonzero(low <= -STOP)
        stop = stops[0] if len(stops) else len(low)
        failure = min(-STOP, orient[stop, 0]) if len(stops) else 0
        obs = []
        net = []
        for k in range(STEPS):
            t0 = CADENCE * (k + 1) - 1
            if stop <= t0:
                mark = net_cents(failure) / TARGET
                obs.append((mark, 0.0, 0.0, 0.0))
            else:
                obs.append(state(orient[t0, 3], best[t0], tape.probs, a + t0, d))
            outcome = orient[t0 + 2, 0] if stop >= t0 + 2 else failure
            net.append(net_cents(outcome) / TARGET)
        xx.append(obs)
        gg.append(net)
        starts.append(t[a])
        ends.append(t[b])
        i = b + 1
    policy = DelayedExit(ridge=0.1).fit(xx, gg)
    params = policy.parameters()

    def write(path):
        with path.open("wb") as f:
            np.savez(f, X=xx, gains=gg, entry=starts, end=ends, parameters=params)

    atomic(out / "exit_policy.npz", write)
    return params


def anchors(tape):
    q = np.flatnonzero((tape.t + 60) % 14400 == 0)
    if not len(q):
        raise ValueError("Pas de clôture H4")
    return q


def obs(tape, ix, d):
    start = np.maximum(ix - 60, 0)
    momentum = (tape.p[ix, 3] - tape.p[start, 3]) / STOP
    momentum = np.where(tape.t[ix] - tape.t[start] == 3600, momentum, 0.0)
    return np.column_stack([tape.probs[ix], np.clip(momentum, -10, 10), np.full(len(ix), d)]).astype(
        np.float32
    )


class Replay(gym.Env):
    """Au pas H4, cibler une position. Une inversion liquide sans réentrée automatique."""

    def __init__(self, tape):
        self.tape = tape
        self.q = anchors(tape)
        self.x = obs(tape, self.q, 0)
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(4,), dtype=np.float32)
        self.triggers = np.arange(len(tape.t))
        self.parameters = np.zeros((0, 5))
        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        self.mark = 0
        self.side = 0
        self.sig = np.zeros(len(self.tape.t), np.int8)
        self.cmd = np.zeros((len(self.tape.t), 3), np.int8)
        return self.x[0].copy(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Action inconnue")
        a = self.q[self.index]
        desired = int(action) - 1
        if self.side == 0:
            self.sig[a] = desired
        else:
            self.cmd[a, self.side + 1] = int(desired != self.side)
        self.index += 1
        done = self.index == len(self.q)
        last = len(self.tape.t) if done else self.q[self.index] + 1
        tape = self.tape
        rows, _ = ledger(
            tape.t[:last],
            tape.p[:last],
            tape.probs[:last],
            self.sig[:last],
            self.triggers[:last],
            5,
            self.cmd[:last],
            self.parameters,
            HORIZON,
        )
        # Position résiduelle valorisée à la clôture courante. Frais pris dès l'entrée.
        self.side = int(rows[-1, 3]) if len(rows) and rows[-1, 5] == 8 and not done else 0
        mark = net_cents(int(rows[:, 4].sum()), len(rows))
        reward = (mark - self.mark) / TARGET
        self.mark = mark
        x = np.zeros(4, np.float32) if done else self.x[self.index].copy()
        x[3] = self.side
        return x, reward, done, False, {"net": mark / 100, "trades": len(rows)}


def actions(model, tape):
    q = anchors(tape)
    act = np.stack(
        [model.predict(obs(tape, q, d), deterministic=True)[0] - 1 for d in (-1, 0, 1)], axis=1
    )
    sig = np.zeros(len(tape.t), np.int8)
    cmd = np.zeros((len(tape.t), 3), np.int8)
    sig[q] = act[:, 1]
    cmd[q, 0] = act[:, 0] != -1
    cmd[q, 2] = act[:, 2] != 1
    return sig, cmd, act


def learn(history, test, folder, seed, steps):
    import torch
    from stable_baselines3 import DQN, PPO

    torch.set_num_threads(1)
    stats = {}
    models = {}
    env = Replay(history)
    for name, alg, options in [
        (
            "dqn",
            DQN,
            {"learning_starts": 64, "buffer_size": 2048, "target_update_interval": 128, "train_freq": 4},
        ),
        ("ppo", PPO, {"n_steps": 128, "n_epochs": 4}),
    ]:
        model = alg(
            "MlpPolicy",
            env,
            policy_kwargs={"net_arch": [32, 32]},
            batch_size=32,
            device="cpu",
            seed=seed,
            verbose=0,
            **options,
        )
        model.learn(total_timesteps=steps)

        def checkpoint(path, model=model):
            with path.open("wb") as stream:
                model.save(stream)

        atomic(folder / f"{name}.zip", checkpoint)
        x, _ = env.reset(seed=seed)
        cumulative = 0.0
        rows = []
        while True:
            action = int(model.predict(x, deterministic=True)[0])
            when = history.t[env.q[env.index]] + 60
            old = x.copy()
            x, reward, done, _, info = env.step(action)
            cumulative += reward
            rows.append([when, old[3], action - 1, reward, info["net"]])
            if done:
                break
        sig, cmd, _ = actions(model, history)
        trades, _ = simulate(history, sig, "model", commands=cmd)
        np.testing.assert_allclose(trades.net.sum(), cumulative * TARGET / 100, atol=1e-7)
        trace = pd.DataFrame(rows, columns=["decision_time", "position", "desired", "reward", "net"])
        table(folder / f"{name}_rewards.parquet", trace)
        models[name] = actions(model, test)
        stats[name] = {
            "steps": int(model.num_timesteps),
            "train_net": trades.net.sum(),
            "reward_units": cumulative * TARGET / 100,
            "signals": int(np.count_nonzero(models[name][0])),
        }
    stats["disagreement"] = float((models["ppo"][2] != models["dqn"][2]).mean())
    stats["train_end"] = history.t[-1] + 60
    stats["test_start"] = test.t[0] + 60
    save(folder / "rl.json", stats)
    q = anchors(test)
    policy_table = pd.DataFrame({"decision_time": test.t[q] + 60})
    for name, (_, _, act) in models.items():
        for j, d in enumerate(["short", "flat", "long"]):
            policy_table[name + "_" + d] = act[:, j]
    table(folder / "rl_actions.parquet", policy_table)
    return models


def transition(history, tape, out):
    """Prédit sur une grille M15 la classe du prochain déplacement H4, par sens."""
    from sklearn.linear_model import LogisticRegression

    def snapshots(t):
        q = np.flatnonzero((t.t + 60) % 900 == 0)
        q = q[q >= 240]
        q = q[t.t[q] - t.t[q - 240] == 14400]
        features = np.column_stack(
            (t.probs[q], (t.p[q, 3] - t.p[q - 15, 3]) / STOP, (t.p[q, 3] - t.p[q - 240, 3]) / STOP)
        )
        return q, features

    i, x = snapshots(history)
    ok = i + 240 < len(history.t)
    x, i = x[ok], i[ok]
    ok = history.t[i + 240] - history.t[i] == 14400
    x, i = x[ok], i[ok]
    q, f = snapshots(tape)
    cmd = np.zeros((len(tape.t), 3), np.int8)
    records = []
    stats = {"train_last": history.t[i[-1] + 240] + 60, "train_size": len(i)}
    for d in (-1, 1):
        move = d * (history.p[i + 240, 3] - history.p[i, 3])
        labels = np.digitize(move, [-200000, -50000, 50000])
        model = LogisticRegression(C=1, max_iter=500).fit(x, labels)
        p = np.zeros((len(q), 4))
        p[:, model.classes_] = model.predict_proba(f)
        cmd[q, d + 1] = (p[:, 0] > p[:, 3]) & (d * f[:, 2] < 0)
        records.append(
            pd.DataFrame(
                {
                    "decision_time": tape.t[q] + 60,
                    "side": d,
                    "reverse": p[:, 0],
                    "correction": p[:, 1],
                    "flat": p[:, 2],
                    "continue": p[:, 3],
                    "close": cmd[q, d + 1],
                }
            )
        )
        usable = q + 240 < len(tape.t)
        r = q[usable]
        valid = tape.t[r + 240] - tape.t[r] == 14400
        r = r[valid]
        truth = np.digitize(d * (tape.p[r + 240, 3] - tape.p[r, 3]), [-200000, -50000, 50000])
        stats[str(d)] = {
            "classes": model.classes_.tolist(),
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
            "test_size": len(r),
            "multiclass_brier": np.square(p[usable][valid] - np.eye(4)[truth]).sum(1).mean()
            if len(r)
            else None,
        }
    table(out / "transition.parquet", pd.concat(records, ignore_index=True))
    save(out / "transition.json", stats)
    return cmd
