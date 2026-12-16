"""Une position, exécution M1 et grilles de décision avant tout remplissage."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED

from .units import exact

TARGET = 1600000
STOP = 800000
FEE = 10000
HORIZON = 20160
CADENCE = 120
STEPS = 12
ACTIONS = {
    "hold": 0,
    "target": 1,
    "trailing": 2,
    "reverse": 3,
    "policy": 4,
    "model": 5,
    "target_high": 6,
}
REASONS = ["horizon", "stop", "target", "trailing", "reverse", "policy", "model", "gap", "boundary"]
FIELDS = [
    "decision",
    "a",
    "b",
    "side",
    "gross",
    "reason",
    "mfe",
    "mae",
    "drawdown",
    "first",
    "ambiguous",
    "order",
    "exit_time",
]


@dataclass
class Tape:
    t: np.ndarray
    p: np.ndarray
    probs: np.ndarray
    signal: np.ndarray
    atr: np.ndarray

    @classmethod
    def from_data(cls, bars, data, atr):
        t = bars.time.to_numpy(np.int64)
        if len(t) < 3 or t[-1] + 60 >= RESERVED or (np.diff(t) <= 0).any() or (t % 60).any():
            raise ValueError("Grille de décision invalide")
        np.testing.assert_array_equal(t + 60, data.decision_time)
        p = exact(bars[["open", "high", "low", "close"]].to_numpy())
        prob = data[["down", "up"]].to_numpy(float)
        if not (np.isfinite(prob) & (prob >= 0) & (prob <= 1)).all():
            raise ValueError("Probabilités non admissibles")
        if not data.signal.isin([-1, 0, 1]).all():
            raise ValueError("Sens incorrect")
        return cls(
            t,
            np.ascontiguousarray(p),
            np.ascontiguousarray(prob),
            data.signal.to_numpy(np.int8),
            np.asarray(atr, float),
        )

    def part(self, start, end):
        return Tape(*(v[start:end] for v in (self.t, self.p, self.probs, self.signal, self.atr)))


@njit(cache=True)
def net_cents(gross, count=1, fee=FEE):
    """Hypothèse de prix médian et de frais fixes aller-retour, en centièmes."""
    return gross - count * fee


@njit(cache=True)
def state(mark, best, probs, i, d):
    return (
        net_cents(mark) / TARGET,
        (best - mark) / TARGET,
        probs[i, (d + 1) // 2],
        probs[i, (1 - d) // 2],
    )


@njit(cache=True)
def leg(t, p, probs, a, d, kind, commands, policy, horizon):
    """Les ordres au marché décidés en j deviennent exécutables à l'ouverture j+2."""
    px = p[a, 0]
    best = worst = dd = 0
    first = -1
    order = -1
    ambig = 0
    for j in range(a, min(a + horizon, len(t))):
        op = d * (p[j, 0] - px)
        cl = d * (p[j, 3] - px)
        hi = d * (p[j, 1 if d > 0 else 2] - px)
        lo = d * (p[j, 2 if d > 0 else 1] - px)
        floor = best - STOP if kind == 2 else -STOP
        target = kind == 1 or kind == 6
        at_open = True
        end = 0
        if j > a and t[j] != t[j - 1] + 60:
            end = 7
        elif op <= floor:
            end = 3 if floor > -STOP else 1
        elif target and op > TARGET:
            end = 2
        elif order >= 0 and j == order + 2:
            end = kind + 1
        if end:
            net = op
        else:
            at_open = False
            tie = lo <= floor and op <= TARGET and hi > TARGET
            if tie and first < 0:
                ambig = 1
            if lo <= floor and not (kind == 6 and tie):
                end = 3 if floor > -STOP else 1
                net = floor
            elif target and hi > TARGET:
                end = 2
                net = TARGET + 1
            else:
                net = cl
                if j == a + horizon - 1:
                    end = 0
                elif j == len(t) - 1:
                    end = 8
        # Un extrême de la barre terminale de stop pourrait être postérieur à la sortie.
        # On borne le chemin sur cette barre aux niveaux effectivement visités.
        terminal = end > 0 and end != 8
        lower = min(op, net) if terminal else lo
        upper = max(op, net) if terminal else hi
        if upper > TARGET and first < 0:
            first = j
        dd = max(dd, best - lower, upper - net)
        worst = max(worst, -lower)
        best = max(best, upper)
        if terminal or end == 8 or j == a + horizon - 1:
            return (j, net, end, best, worst, dd, first, ambig, order, t[j] + (0 if at_open else 60))
        if order >= 0:
            continue
        if (
            kind == 3
            and j > a
            and probs[j, (1 - d) // 2] > probs[j, (1 + d) // 2] + 0.1
            and d * (p[j, 3] - p[j - 1, 3]) < 0
        ):
            order = j
        if kind == 4 and (j - a + 1) % CADENCE == 0:
            k = (j - a + 1) // CADENCE - 1
            x = state(cl, best, probs, j, d)
            if k >= len(policy):
                order = j
            else:
                continuation = policy[k, 4]
                for f in range(4):
                    continuation += x[f] * policy[k, f]
                if x[0] >= continuation:
                    order = j
        if kind == 5 and commands[j, d + 1]:
            order = j
    raise ValueError("Entrée sans cotation")


@njit(cache=True)
def ledger(t, p, prob, sig, triggers, kind, commands, policy, horizon):
    rows = np.empty((np.count_nonzero(sig), 13), np.int64)
    count = 0
    earliest = 0
    rejected = 0
    for i in range(len(t)):
        if not sig[i] or i < earliest or triggers[i] < earliest:
            continue
        a = i + 2
        if a >= len(t) or t[a] != t[i] + 120:
            rejected += 1
            continue
        rec = leg(t, p, prob, a, int(sig[i]), kind, commands, policy, horizon)
        rows[count, 0] = i
        rows[count, 1] = a
        rows[count, 2] = rec[0]
        rows[count, 3] = sig[i]
        for k in range(1, 10):
            rows[count, k + 3] = rec[k]
        earliest = rec[0] + 1
        count += 1
    return rows[:count].copy(), rejected


@njit(cache=True)
def confirm(t, p, signal, width=1, number=1):
    """Compter seulement les corps de bougies entièrement observées après l'alerte."""
    entries = np.zeros(len(t), np.int8)
    origins = np.arange(len(t))
    side = 0
    start = 0
    count = 0
    retraced = False
    for i in range(len(t)):
        if i and t[i] != t[i - 1] + 60 or i - start > 4320:
            side = 0
        if signal[i] and signal[i] != side:
            side = signal[i]
            start = i
            count = 0
            retraced = False
        if side == 0 or i <= start:
            continue
        if width == 0:
            if retraced and side * (p[i, 3] - p[i, 0]) > 0:
                count = 1
            elif side * (p[i, 3] - p[start, 3]) <= -100000:
                retraced = True
        elif (
            (t[i] + 60) % (width * 60) == 0
            and i - start >= width
            and side * (p[i, 3] - p[i - width + 1, 0]) > 0
        ):
            count += 1
        if count >= number:
            origins[i] = start
            entries[i] = side
            side = 0
    return entries, origins


def simulate(tape, sig, kind="hold", triggers=None, commands=None, policy=None, horizon=HORIZON):
    t, p = tape.t, tape.p
    if len(sig) != len(t) or not np.isin(sig, [-1, 0, 1]).all() or horizon < 1:
        raise ValueError("Signal ou horizon invalide")
    if triggers is None:
        triggers = np.arange(len(t))
    if commands is None:
        commands = np.zeros((len(t), 3), np.int8)
    if policy is None:
        policy = np.zeros((0, 5))
    if len(triggers) != len(t) or commands.shape != (len(t), 3) or policy.shape[1] != 5:
        raise ValueError("Chronologie invalide")
    rows, rejected = ledger(
        t,
        p,
        tape.probs,
        np.ascontiguousarray(sig, dtype=np.int8),
        triggers,
        ACTIONS[kind],
        commands,
        policy,
        horizon,
    )
    tr = pd.DataFrame(rows, columns=FIELDS)
    ii, a = (tr[k].to_numpy() for k in ("decision", "a"))
    tr["decision_time"] = t[ii] + 60
    tr["fill_time"] = t[a]
    tr["trigger_time"] = t[triggers[ii]] + 60
    tr["delay_minutes"] = ii - triggers[ii] + 1
    tr["exit_decision_time"] = np.where(tr.order >= 0, t[tr.order] + 60, -1)
    tr["reason"] = np.asarray(REASONS)[tr.reason.to_numpy()]
    tr["bars"] = (tr.exit_time - tr.fill_time) // 60
    tr["entry_price"] = p[a, 0] / 100
    tr["exit_price"] = (p[a, 0] + tr.side * tr.gross) / 100
    tr["net"] = net_cents(tr.gross.to_numpy()) / 100
    for k in ("mfe", "mae", "gross", "drawdown"):
        tr[k] = tr[k] / 100
    first = tr["first"].to_numpy()
    at_open = tr.side.to_numpy() * (p[first, 0] - p[a, 0]) > TARGET
    tr["first_target"] = np.where(first >= 0, t[first] + np.where(at_open, 0, 60), -1)
    tr["post_target"] = (tr.first_target > 0) & (tr.exit_time > tr.first_target)
    tr["given_back"] = tr.mfe - tr.gross
    tr["atr"] = tape.atr[ii]
    tr["net_atr"] = tr.net / tr.atr.where(tr.atr > 0)
    tr["reentry"] = tr.side.eq(tr.side.shift()) & (tr.fill_time - tr.exit_time.shift() <= 86400)
    tr["flip"] = tr.side.eq(-tr.side.shift()) & (tr.fill_time - tr.exit_time.shift() <= 86400)
    tr["unnecessary_flip"] = tr.flip & (tr.net <= 0)
    if np.any(tr.decision_time >= tr.fill_time) or np.any(
        tr.fill_time.to_numpy()[1:] < tr.exit_time.to_numpy()[:-1]
    ):
        raise ValueError("Exécution non causale")
    return tr, rejected
