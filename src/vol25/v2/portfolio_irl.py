"""IRL sur simulation uniquement et saisie manuelle séparée sans futur visible."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from V25_LAB_16000.vol25_v21.irl import CausalExitIRL, ExitDemo, _dual
from vol25.core import save

from .portfolio_engine import Tape, simulate


def recovery(out):
    """Modèle à trois états. Validation indépendante sur des trajectoires nouvelles."""
    rng = np.random.default_rng(173)
    p = np.array([[0.75, 0.2, 0.05], [0.25, 0.55, 0.2], [0.05, 0.25, 0.70]])
    h = 8
    phi = np.zeros((3, 2, 3))
    phi[:, 0] = np.eye(3)
    w = np.array([-0.9, -0.15, 0.65])
    truth = _dual(w, p, phi, np.ones(3) / 3, np.zeros(3), h, 0.0)[-1]
    trans = np.full_like(p, 0.5)
    counts = np.full_like(truth, 0.5)
    demos = []
    holdout = []
    for i in range(2000):
        s = int(rng.integers(3))
        states, actions, times = [], [], []
        for k in range(h):
            a = int(rng.random() < truth[k, s, 1])
            times.append(i * h + k)
            states.append(s)
            actions.append(a)
            if i < 1500:
                counts[k, s, a] += 1
            else:
                holdout.append((k, s, a))
            if a:
                break
            nxt = rng.choice(3, p=p[s])
            if i < 1500:
                trans[s, nxt] += 1
            s = nxt
        if i < 1500:
            demos.append(ExitDemo(states, actions, times, times, "synthetic_test", False))
    trans /= trans.sum(1, keepdims=True)
    k, s, a = np.asarray(holdout).T

    def score(pi):
        return {
            "brier": np.mean((pi[k, s, 1] - a) ** 2),
            "accuracy": (pi[k, s].argmax(1) == a).mean(),
            "mae_to_policy": np.abs(pi[k, s, 1] - truth[k, s, 1]).mean(),
        }

    imitation = counts / counts.sum(2, keepdims=True)
    imitation[-1] = (0, 1)
    # Arrêt déterministe, avec accès à la récompense synthétique vraie (borne de comparaison).
    opt = np.zeros_like(truth)
    opt[-1, :, 1] = 1
    value = np.zeros(3)
    for j in range(h - 2, -1, -1):
        keep = w + trans @ value
        opt[j, :, 0] = keep > 0
        opt[j, :, 1] = keep <= 0
        value = np.maximum(0, keep)
    result = {
        "human": "non évaluable, aucune démonstration causale humaine authentifiée",
        "source": "synthetic_test",
        "seed": 173,
        "train": 1500,
        "test": 500,
        "true": w.tolist(),
        "estimated_transition": trans.tolist(),
        "direct": score(imitation),
        "optimal_known_reward": score(opt),
        "true_policy": score(truth),
        "irls": [],
    }
    for penalty, mix in ((0.001, 0.0), (0.05, 0.0), (0.001, 0.2)):
        model = CausalExitIRL(h, synthetic_test=True, l2=penalty).fit(
            (1 - mix) * trans + mix / 3, phi, demos, cutoff=1500 * h, model_available_at=1500 * h - 1
        )
        result["irls"].append(
            {
                "l2": penalty,
                "uniform_mix": mix,
                "converged": model.converged_,
                "weights": model.coef_.tolist(),
                "max_weight_error": np.abs(model.coef_ - w).max(),
                "iterations": model.n_iter_,
                **score(model.policy_),
            }
        )
    save(Path(out) / "irl_recovery.json", result)
    return result


def collect(tape, stream, ask=input, step=120, horizon=12, manual=False):
    """Journal append-only. Une entrée puis le premier épisode clos, ou abandon."""
    signal = np.zeros(len(tape.t), np.int8)
    commands = np.zeros((len(tape.t), 3), np.int8)
    side = 0
    rounds = 0

    def emit(row):
        stream.write(
            json.dumps(
                {
                    **row,
                    "logged_ns": time.time_ns(),
                    "oracle": False,
                    "provenance": "blind_replay" if manual else "synthetic_test",
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        stream.flush()

    i = 0
    while i < len(signal):
        row = {
            "available_at": int(tape.t[i] + 60),
            "decided_at": int(tape.t[i] + 60),
            "position": side,
            "close": float(tape.p[i, 3] / 100),
            "down": float(tape.probs[i, 0]),
            "up": float(tape.probs[i, 1]),
        }
        if side:
            trades, _ = simulate(
                tape.part(0, i + 1), signal[: i + 1], "model", commands=commands[: i + 1]
            )
            if trades.empty or trades.iloc[0].reason != "boundary":
                emit(
                    {
                        **row,
                        "action": "unfilled" if trades.empty else "forced",
                        "net": None if trades.empty else float(trades.iloc[0].net),
                    }
                )
                return
            mark = float(trades.iloc[0].net)
            row.update(mark=mark, state=int(np.digitize(mark, [-1000.0, 1000.0])))
            allowed = {"c": "keep", "s": "leave"} if rounds < horizon - 1 else {"s": "leave"}
        else:
            allowed = {"a": "buy", "v": "sell", "n": "abstain"}
        while True:
            reply = ask(f"{row} {allowed}, q pour quitter > ").strip().lower()
            if reply == "q":
                emit({**row, "action": "interrupted"})
                return
            if reply in allowed:
                break
            emit({**row, "action": "invalid", "input": reply})
        emit({**row, "action": allowed[reply]})
        if reply == "s":
            commands[i, side + 1] = 1
            trades, _ = simulate(tape, signal, "model", commands=commands)
            tr = trades.iloc[0]
            emit(
                {
                    "action": "executed"
                    if tr.reason == "model"
                    else "incomplete"
                    if tr.reason == "boundary"
                    else "forced",
                    "time": int(tr.exit_time),
                    "reason": tr.reason,
                    "net": float(tr.net),
                    "early": rounds < horizon - 1 and tr.reason == "model",
                }
            )
            return
        if side:
            rounds += 1
            i += step
        elif reply == "n":
            i += step
        else:
            side = 1 if reply == "a" else -1
            signal[i] = side
            i += step + 1
    emit({"action": "incomplete"})


def main():
    cli = argparse.ArgumentParser(description="Rejeu local masqué des scores antérieurs (tune)")
    cli.add_argument("--year", type=int, choices=[2023, 2024], required=True)
    cli.add_argument("--seed", type=int, choices=[42, 137], default=42)
    cli.add_argument("--offset", type=int, default=0)
    args = cli.parse_args()
    root = Path("artifacts/v2_16000")
    source = root / "research"
    hist = pd.read_parquet(source / "scores" / str(args.year) / str(args.seed) / "history.parquet")
    bars = pd.read_parquet(source / "bars.parquet").iloc[hist.i]
    tape = Tape.from_data(bars, hist, np.ones(len(hist)))
    if not 0 <= args.offset < len(hist) - 2:
        cli.error("Décalage hors historique")
    folder = root / "blind"
    folder.mkdir(exist_ok=True)
    path = folder / f"{args.year}-{args.seed}-{args.offset}-{time.time_ns()}.jsonl"
    print(f"Rejeu simulé, saisie volontaire, journal {path}. Coût estimé 100 par transaction.")
    with path.open("x") as f:
        collect(tape.part(args.offset, None), f, manual=True)


if __name__ == "__main__":
    main()
