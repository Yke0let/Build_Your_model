"""Quatre scénarios pédagogiques synthétiques. Aucune date extraite d'une image."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, table
from vol25.v2.pivots import build
from vol25.v2.portfolio_engine import Tape, confirm, simulate


def tape(prices, first=0, side=1):
    n = len(prices)
    quotes = np.array(prices, dtype=float)
    t = np.arange(n, dtype=np.int64) * 60 + 1591228800
    frame = pd.DataFrame({"time": t, "open": quotes, "high": quotes, "low": quotes, "close": quotes})
    signal = np.zeros(n, dtype=np.int8)
    signal[first] = side
    data = pd.DataFrame({"decision_time": t + 60, "signal": signal, "down": 0.3, "up": 0.3})
    return frame, Tape.from_data(frame, data, np.ones(n))


def scenarios(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for side, origin in [(1, 900000), (-1, 920000)]:
        for late in (0, 4000, 5000):
            frame, a = tape(origin + side * np.array([0, 0, late, 8000, 12000, 20000, 11000]), side=side)
            if late == 4000:
                build(frame, out / f"1-2-{side}")
            tr, _ = simulate(a, a.signal)
            assert tr.mfe.iat[0] == 20000 - late and (tr.first_target.iat[0] > 0) == (late == 0)
            rows.append(tr.assign(example="1-2", policy=f"entrée à {origin + side * late}"))
    # Un double sommet illustratif sans ordre vendeur automatique.
    _, a = tape(
        [
            900000,
            900000,
            900000,
            910000,
            920000,
            917000,
            914000,
            920000,
            915000,
            910000,
            905000,
            900000,
            893000,
        ]
    )
    cmd = np.zeros((len(a.t), 3), dtype=np.int8)
    cmd[5, 2] = 1
    for switch in (False, True):
        sig = a.signal.copy()
        if switch:
            sig[8] = -1
        tr, _ = simulate(a, sig, "model", commands=cmd)
        assert tr.side.tolist() == ([1, -1] if switch else [1])
        rows.append(tr.assign(example="2-3-4", policy="nouveau signal" if switch else "sortie seule"))
    for side in (-1, 1):
        # Alerte à la première clôture H4 puis trois H4 de même sens.
        path = np.r_[np.zeros(240), np.linspace(0, 30000, 960)]
        _, a = tape(np.round(920000 + side * path, 2), 239, side)
        for k in (1, 2, 3):
            sig, origin = confirm(a.t, a.p, a.signal, 240, k)
            tr, _ = simulate(a, sig, triggers=origin)
            assert tr.delay_minutes.iat[0] == k * 240 + 1
            rows.append(tr.assign(example="4-5", policy=f"H4 {k}"))
    frame, a = tape(
        [
            900000,
            900000,
            900000,
            910000,
            921000,
            912000,
            915000,
            917000,
            919000,
            922000,
            930000,
            940000,
            938000,
        ]
    )
    build(frame, out / "18-22")
    for policy in ("maintien", "suiveur", "réentrée"):
        sig = a.signal.copy()
        if policy == "réentrée":
            sig[7] = 1
        tr, _ = simulate(a, sig, "hold" if policy == "maintien" else "trailing")
        assert len(tr) == (2 if policy == "réentrée" else 1)
        rows.append(tr.assign(example="18-22", policy=policy))
    df = pd.concat(rows, ignore_index=True)
    table(out / "synthetic.parquet", df)
    summary = df.groupby(["example", "policy", "side"], as_index=False, sort=False).agg(
        n=("side", "size"),
        entry=("entry_price", "first"),
        delay=("delay_minutes", "first"),
        max_favorable=("mfe", "max"),
        max_pullback=("drawdown", "max"),
        gross=("gross", "sum"),
        net=("net", "sum"),
    )
    atomic(out / "synthetic.csv", lambda path: summary.to_csv(path, index=False))
    return summary


if __name__ == "__main__":
    print(scenarios("artifacts/v2_16000/controle/exemples").to_string(index=False))
