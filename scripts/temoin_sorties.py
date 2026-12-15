"""Sensibilité rétrospective aux règles de sortie, par translation circulaire des signaux UTC."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from vol25.data import features, load_m1
from vol25.sim import simulate

ORIGINAL = Path("artifacts/annuel-first")
ROOT = Path("artifacts/annuel-v1")
OUT = Path("artifacts/temoin_sorties")
METHODS = ("concat_no_H1", "cross", "cross_no_M15", "rule_mean_reversion", "rule_rejection", "stacking")
COUNT = 32
RNG_SEED = 20261215
DAY = 86400
COST = 0.1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def offsets(days, year):
    """Même échantillon sans remise pour toutes les méthodes et graines d'une année."""
    if days not in (365, 366):
        raise ValueError("Année incomplète")
    return np.sort(
        np.random.default_rng([RNG_SEED, year]).choice(np.arange(1, days), COUNT, replace=False)
    )


def minutes(t, start, days):
    delta = np.asarray(t, dtype=np.int64) - start
    if (
        (delta < 0).any()
        or (delta >= days * DAY).any()
        or (delta % 60).any()
        or (np.diff(delta) <= 0).any()
    ):
        raise ValueError("Calendrier de décisions incorrect")
    return delta // 60


def shifted(sig, ix, days, lag):
    """Les trous du calendrier ne deviennent jamais des minutes observées."""
    if not 0 <= lag < days or len(ix) != len(sig):
        raise ValueError("Décalage ou longueur incorrects")
    grid = np.zeros(days * 1440, dtype=np.int8)
    grid[ix] = sig
    return np.roll(grid, 1440 * lag)[ix]


def replay(frame, unit, sig, days):
    tr = simulate(frame, sig, unit, cost=COST)
    total = tr.net.sum()
    return {
        "alerts": int(np.count_nonzero(sig)),
        "tradable_alerts": int(np.count_nonzero((sig != 0) & (unit > 0))),
        "trades": len(tr),
        "trades_day": len(tr) / days,
        "long": int((tr.side == 1).sum()),
        "exposure": tr.bars.sum() / (days * 1440),
        "net": total,
        "net_day": total / days,
        "gross_day": tr.gross.sum() / days,
        "stress_day": (total - COST * len(tr)) / days,
    }


def block(job):
    year, seed = job
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    if year not in (2023, 2024) or seed not in (42, 137):
        raise ValueError("Pli hors périmètre")
    start, stop = [int(pd.Timestamp(f"{y}-01-01", tz="UTC").timestamp()) for y in (year, year + 1)]
    days = (stop - start) // DAY
    shifts = offsets(days, year)
    path = ROOT / str(year) / str(seed) / "signals.parquet"
    original = json.loads((ORIGINAL / f"{year}-{seed}.json").read_text())
    expected = original["files"]["signals.parquet"]
    if digest(path) != expected:
        raise ValueError("Signaux différents de la campagne initiale")
    signals = pd.read_parquet(path, columns=["decision_time", *METHODS])
    if digest(path) != expected:
        raise ValueError("Changement des signaux pendant la lecture")
    ix = minutes(signals.decision_time, start, days)
    bars = load_m1("Data", start - DAY, stop - 60)
    known = bars.time.to_numpy() + 60 >= start
    unit = features(bars, scales=("M15",)).M15_atr14.to_numpy()[known]
    frame = bars.loc[known].reset_index(drop=True)
    np.testing.assert_array_equal(frame.time + 60, signals.decision_time)
    rows = []
    for name in METHODS:
        sig = signals[name].to_numpy()
        if not np.isin(sig, [-1, 0, 1]).all():
            raise ValueError("Sens non valide")
        for lag in [0, *shifts]:
            result = replay(frame, unit, shifted(sig, ix, days, lag), days)
            rows.append({"year": year, "seed": seed, "name": name, "lag_days": lag, **result})
    print(year, seed, len(rows), "simulations", flush=True)
    return rows, expected


def summarize(runs, reference):
    rows = []
    for (year, seed, name), group in runs.groupby(["year", "seed", "name"]):
        old = reference.loc[(year, seed, name)]
        if sorted(group.lag_days) != [0, *offsets(365 + int(year == 2024), year)]:
            raise ValueError("Calendriers incomplets")
        observed = group[group.lag_days == 0].iloc[0]
        np.testing.assert_allclose(
            [observed.net, observed.trades, observed.exposure, observed.net_day],
            [old.net, old.trades, old.exposure, old.net_per_day],
            atol=1e-9,
            rtol=0,
        )
        np.testing.assert_allclose(old["mean"], observed.net_day - old.random_net_day, atol=1e-9, rtol=0)
        other = group[group.lag_days != 0]
        avg = other.mean(numeric_only=True)
        rows.append(
            {
                "year": year,
                "seed": seed,
                "name": name,
                "p_holm_original": old.p_holm,
                "net": observed.net,
                "actual_day": observed.net_day,
                "matched_day": old.random_net_day,
                "shifted_day": avg.net_day,
                "matched_gap": old["mean"],
                "shifted_gap": observed.net_day - avg.net_day,
                "shifted_gross_gap": observed.gross_day - avg.gross_day,
                "shifted_stress_gap": observed.stress_day - avg.stress_day,
                "shifted_min": other.net_day.min(),
                "shifted_max": other.net_day.max(),
                "observed_above": int((other.net_day < observed.net_day).sum()),
                "trades": observed.trades,
                "trades_shifted": avg.trades,
                "trades_day_delta": avg.trades_day - observed.trades_day,
                "trades_delta_pct": 100 * (avg.trades / observed.trades - 1)
                if observed.trades
                else np.nan,
                "exposure": observed.exposure,
                "exposure_shifted": avg.exposure,
                "exposure_delta_pp": 100 * (avg.exposure - observed.exposure),
                "lost_missing": observed.alerts - avg.alerts,
                "tradable_delta": avg.tradable_alerts - observed.tradable_alerts,
            }
        )
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    ref_path = ORIGINAL / "results.csv"
    ref = pd.read_csv(ref_path).set_index(["year", "seed", "name"], verify_integrity=True)
    if len(ref) != 312:
        raise ValueError("Registre incomplet")
    jobs = [(y, s) for y in [2023, 2024] for s in [42, 137]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(block, jobs))
    runs = pd.DataFrame([r for rows, _ in result for r in rows])
    scores = summarize(runs, ref)
    main_hits = ref.loc[ref.p_holm < 0.05]
    if not main_hits.index.isin(scores.set_index(["year", "seed", "name"]).index).all():
        raise ValueError("Une ligne significative manque")
    selected = scores[scores.p_holm_original < 0.05]
    runs.to_csv(OUT / "shifts.csv", index=False)
    scores.to_csv(OUT / "sensitivity.csv", index=False)
    info = {
        "original_results": digest(ref_path),
        "script": digest(Path(__file__)),
        "simulator": digest(Path("src/vol25/sim.py")),
        "signals": {f"{y}-{s}": entry[1] for (y, s), entry in zip(jobs, result)},
        "seed": RNG_SEED,
        "shifts_per_row": COUNT,
        "runs": len(runs),
        "rows": len(scores),
        "original_hits": len(selected),
        "hits_positive_net": int((selected.net > 0).sum()),
        "hits_positive_shifted_gap": int((selected.shifted_gap > 0).sum()),
        "hits_best_of_all": int((selected.observed_above == COUNT).sum()),
        "positive_shifted_gap": int((scores.shifted_gap > 0).sum()),
    }
    (OUT / "summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
