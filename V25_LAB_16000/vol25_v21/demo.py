"""Banc synthétique à signal injecté ou nul. N'utilise aucune donnée de marché."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from .exits import ExitPolicy, hold_exit, barrier_exit, trailing_exit
from .fold import evaluate
from .native import describe


def generate(seed=725, *, null=False, n=96):
    """Génère des trajectoires indépendantes avec un préfixe observable.

    Les prix suivent une simulation artificielle en unités entières. Sous
    l'alternative, le sens du préfixe informe sur la dérive future. Sous le
    témoin nul, les innovations futures sont indépendantes du préfixe.
    """
    rng = np.random.default_rng(seed)
    horizon = 14 * 1440
    warm = 12 * 240
    epoch = int(np.datetime64('2020-01-01', 'm').astype('int64'))
    starts = epoch + np.arange(n) * (warm + horizon + 240)
    direction = rng.choice([-1, 1], size=(n, 1))
    prefix = np.rint(rng.normal(0, 45, (n, warm)) + 3*direction).astype(np.int64)
    past = 900000 + np.cumsum(prefix, axis=1)
    decision = starts + warm
    parts = []
    for period, length in ((1, 64), (5, 36), (15, 32), (60, 24), (240, 12)):
        blocks = past.reshape(n, -1, period)
        opening = np.column_stack([np.full(n, 900000), blocks[:, :-1, -1]])
        close = blocks[:, :, -1]
        high = np.maximum(opening, blocks.max(axis=2))
        low = np.minimum(opening, blocks.min(axis=2))
        bars = np.stack([opening, high, low, close], axis=-1).reshape(-1, 4)
        end = starts[:, None] + np.arange(period, warm+1, period)
        part, valid = describe(end.ravel(), bars, decision, period=period, length=length)
        assert valid.all()
        parts.append(part)
    # Une minute entière après le signal. Trajectoires indépendantes.
    entry = past[:, -1] + rng.integers(-50, 51, n)
    drift = np.zeros_like(direction) if null else 1.4*direction
    steps = np.rint(rng.normal(0, 82, (n, horizon)) + drift).astype(np.int64)
    if not null:
        # Correction puis reprise sur une partie des chemins.
        steps[::2, 6000:8400] -= 4 * direction[::2]
        steps[::2, 8400:10800] += 4 * direction[::2]
    close = np.cumsum(steps, axis=1) + entry[:, None]
    opening = np.column_stack([entry, close[:, :-1]])
    minutes = decision[:, None] + 1 + np.arange(horizon)
    payload = dict(minutes=minutes.ravel(), high=np.maximum(opening, close).ravel(),
                   low=np.minimum(opening, close).ravel(), X=np.column_stack(parts),
                   decision=decision, available=decision, groups=np.arange(n),
                   entry_index=np.arange(n)*horizon, entry_price=entry,
                   unit="price_units", steps_per_unit=1, horizon=horizon,
                   cutoff=int(decision[(n*3)//4]))
    return payload, close[:, 239::240] - entry[:, None]


def _one(job):
    side, null, export = job
    payload, movement = generate(null=null)
    payload["side"] = side
    report, _ = evaluate(payload)
    if export:
        tag = "hausse" if side == 1 else "baisse"
        with (Path(export)/f"synthetique_{tag}.npz").open("xb") as f:
            np.savez_compressed(f, **payload)
    # Cotation de liquidation stylisée à chaque pas H4, coût fictif unique.
    gain = movement * side - 100
    panel = np.stack([gain, np.maximum.accumulate(gain, axis=1) - gain,
                      np.diff(gain, axis=1, prepend=0)], axis=-1)
    earlier = payload["decision"] + 1 + payload["horizon"] < payload["cutoff"]
    policy = ExitPolicy().fit(panel[earlier], gain[earlier])
    test = panel[~earlier]
    strategies = dict(apprise=policy.predict_exit(test), echeance=hold_exit(test),
                      barrieres=barrier_exit(test, target=16000, adverse=8000),
                      suiveuse=trailing_exit(test, setback=8000))
    report["sorties_sur_entrees_identiques_synthetiques"] = {
        key: {"pas_median": float(np.median(ix + 1)),
              "gain_net_fictif_moyen": float(test[np.arange(len(ix)), ix, 0].mean())}
        for key, ix in strategies.items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--null", action="store_true", help="marche sans signal injecté")
    parser.add_argument("--export", help="nouveau dossier pour les deux exemples NPZ")
    args = parser.parse_args()
    if args.export:
        Path(args.export).mkdir(exist_ok=False)
    jobs = [(s, args.null, args.export) for s in (1, -1)]
    if args.workers == 1:
        results = list(map(_one, jobs))
    else:
        with mp.get_context('spawn').Pool(args.workers) as pool:
            results = pool.map(_one, jobs)
    print(json.dumps({"simulation": "sans signal" if args.null else "signal artificiel",
                      "donnees_de_marche": False, "resultats": results},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
