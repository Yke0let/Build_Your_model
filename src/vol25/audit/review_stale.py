"""Identifier les confirmations dont le déclencheur initial était déjà bloqué."""

from pathlib import Path

import numpy as np
import pandas as pd

from vol25.v2.runner import Campaign

from .common import LIMIT, A, R
from .review import BARS, CODE, KEYS, OHLC, OUT, cents, equal, require, save_csv
from .review_kernel import confirmations


def inspect():
    rows = []
    stats = pd.read_csv(OUT / "decisions.csv")
    candles = pd.read_parquet(BARS, columns=["time", *OHLC], filters=[("time", "<", LIMIT - 60)])
    ledger = pd.read_parquet(A / "accounts/trades.parquet")
    for year, seed in KEYS:
        with np.load(R / f"splits/{year}.npz") as z:
            test = candles.iloc[z["test"]]
        t = test.time.to_numpy(np.int64)
        p = cents(test[OHLC])
        base = pd.read_parquet(
            R / f"scores/{year}/{seed}/signals.parquet", columns=["consensus"]
        ).consensus.to_numpy()
        limit = ledger[(ledger.year == year) & (ledger.seed == seed)]
        subset = stats[(stats.year == year) & (stats.seed == seed) & stats.name.str.startswith("entry_")]
        for ref in subset.itertuples():
            name = ref.name
            if name == "entry_pullback":
                width, k = 0, 1
            else:
                _, unit, number = name.split("_")
                width, k = 240 if unit == "H4" else int(unit[1:]), int(number)
            sig, origins = confirmations(t, p, base, width, k)
            book = limit[limit.name.eq(name)]
            prior = np.full(len(t), -1, int)
            for j, position in enumerate(book.itertuples()):
                prior[position.decision : position.b + 1] = j
            ix = np.flatnonzero((sig != 0) & (prior < 0) & (prior[origins] >= 0))
            equal(len(ix), ref.stale, "Origines bloquées")
            values = book.id.to_numpy()
            for i in ix:
                rows.append(
                    {
                        "year": year,
                        "seed": seed,
                        "name": name,
                        "i": i,
                        "decision_time": t[i] + 60,
                        "side": sig[i],
                        "trigger_time": t[origins[i]] + 60,
                        "prior_id": values[prior[origins[i]]],
                    }
                )
    require(len(rows) == 5934, "Compte total des alertes expirées")
    save_csv("stale", rows)


def main():
    files = [
        *CODE,
        Path(__file__),
        BARS,
        OUT / "decisions.csv",
        A / "accounts/trades.parquet",
        *(R / f"splits/{y}.npz" for y in (2023, 2024)),
        *(R / f"scores/{y}/{s}/signals.parquet" for y, s in KEYS),
    ]
    with Campaign(OUT) as c:
        c.stage("stale", inspect, inputs=files, outputs=[OUT / "stale.csv"])


if __name__ == "__main__":
    main()
