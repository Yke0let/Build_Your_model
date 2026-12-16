"""Contrôles simulés sur les mêmes barrières et le même moteur que le portefeuille."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from vol25.core import save
from vol25.hpc import parallel_map
from vol25.validation import check_time

from .barriers import label
from .portfolio_engine import Tape, simulate
from .scoring import decide


def walk(inject, seed=42, blocks=4096):
    """Les origines fixes sont distantes de 128 minutes, sans sélection sur les issues."""
    rng = np.random.default_rng(seed)
    step = 128
    u = rng.normal(size=blocks)
    changes = np.rint(rng.normal(0, 290000, (blocks, step))).astype(np.int64)
    # Information connue à la clôture de la première barre de chaque bloc.
    changes[:, 0] = np.rint(290000 * u)
    if inject:
        changes[:, 2:14] += np.sign(u).astype(np.int64)[:, None] * 245000
    c = 2_000_000_000 + np.cumsum(changes.ravel())
    o = np.r_[2_000_000_000, c[:-1]]
    bars = pd.DataFrame(
        {
            "time": 1591228800 + np.arange(len(c)) * 60,
            "open": o / 100,
            "high": np.maximum(o, c) / 100,
            "low": np.minimum(o, c) / 100,
            "close": c / 100,
        }
    )
    ix = np.arange(0, len(c), step)
    return bars, ix, ((c[ix] - o[ix]) / 290000)[:, None]


def measure(inject):
    bars, ix, x = walk(inject)
    cut = ix[len(ix) // 2]
    cutoff = bars.time.iat[cut] + 60
    probs = np.zeros((len(bars), 2))
    result = {}
    for col, (side, d) in enumerate((("down", -1), ("up", 1))):
        lab = label(bars, d).iloc[ix]
        known = lab.status.isin([0, 1, 2]).to_numpy()
        train = known & (lab.label_end.to_numpy() < cutoff) & (ix < cut - 20161)
        test = known & (ix >= cut)
        y = lab.status.to_numpy() == 1
        model = LogisticRegression(C=0.1).fit(x[train], y[train])
        values = model.predict_proba(x[test])[:, 1]
        probs[ix[ix >= cut], col] = model.predict_proba(x[ix >= cut])[:, 1]
        auc = roc_auc_score(y[test], values)
        result[side] = {
            "train": train.sum(),
            "test": test.sum(),
            "base": y[test].mean(),
            "auc": auc,
            "brier": np.mean((values - y[test]) ** 2),
            "leaked_auc": roc_auc_score(y[test], y[test]),
        }
        if (inject and auc < 0.85) or (not inject and abs(auc - 0.5) > 0.08):
            raise AssertionError("Contrôle synthétique non conforme")
    # Les probabilités ne sont consultées qu'aux origines. Toutes les autres minutes s'abstiennent.
    sig = decide(probs, np.array([0.5, 0.5]))
    data = pd.DataFrame(
        {"decision_time": bars.time + 60, "signal": sig, "down": probs[:, 0], "up": probs[:, 1]}
    )
    tape = Tape.from_data(bars.iloc[cut:], data.iloc[cut:], np.ones(len(bars) - cut))
    tr, rejected = simulate(tape, tape.signal, "target")
    result.update(
        {
            "synthetic_only": True,
            "seed": 42,
            "injected": inject,
            "trades": len(tr),
            "rejected": rejected,
            "net": tr.net.sum(),
        }
    )
    try:
        check_time(data.decision_time.to_numpy() + 60, data.decision_time.to_numpy())
    except ValueError:
        result["leak_rejected"] = True
    else:
        raise AssertionError("La fuite n'a pas été détectée")
    return result


def run():
    out = Path("artifacts/v2_16000/controle/walk.json")
    vals = parallel_map(measure, [False, True], workers=2)
    save(out, {"null": vals[0], "positive": vals[1]})
    print(out.read_text())


if __name__ == "__main__":
    run()
