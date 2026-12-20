"""Contre-calcul indépendant des 4,8 millions d'étiquettes et des cohortes, contrôles croisés."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import epoch, save
from vol25.v2.runner import Campaign

from .common import LIMIT, A, R, load
from .review import BARS, CODE, COLUMNS, KEYS, OUT, SIDES, cents, equal, require, save_csv
from .review_kernel import FEE, LIMIT_M1, first_passage


def resolve(first, available=None):
    """Lecture des contacts par priorité, y compris l'égalité résolue à l'ouverture."""
    obs, hit, stop, priority = first.T
    span = np.minimum(obs, LIMIT_M1)
    if available is not None:
        span = np.minimum(span, np.maximum(0, available))
    winning = (hit > 0) & (hit <= span)
    adverse = (stop > 0) & (stop <= span)
    duration = np.where(winning, hit, span)
    duration = np.where(adverse, np.minimum(stop, duration), duration)
    status = np.where(span >= LIMIT_M1, 0, -1)
    status[winning] = 1
    status[adverse & (~winning | (stop < hit))] = 2
    pair = winning & adverse & (stop == hit)
    status[pair] = np.where(priority[pair], priority[pair], 3)
    return duration, status


def groups(fill, end, status):
    result = np.full(len(fill), -1)
    ix = np.flatnonzero(status == 1)
    if len(ix):
        edge = np.maximum.accumulate(end[ix])
        left = np.r_[True, edge[:-1] <= fill[ix[1:]]]
        labels = np.maximum.accumulate(np.where(left, fill[ix], -1))
        result[ix] = labels
    return result


def cohort(side, year, first, t, cal, test, cut, price):
    fill = np.where(first[:, 0] > 0, t + 60, -1)
    start = epoch(f"{year}-01-01")
    stop = min(epoch(f"{year + 1}-01-01"), LIMIT)
    direction = 1 if side == "up" else -1
    valid_t = cal[np.isin(resolve(first[cal])[1], [0, 1, 2])]
    kept = valid_t[::60]
    check = pd.read_csv(A / "calibration/keep.csv")
    check = check[(check.side == side) & (check.year == year)]
    equal(kept, check.i, "Sous-échantillon de calibration")
    equal(t[kept], check.decision_time, "Temps de calibration")
    equal(fill[kept], check.fill_time, "Prix réalisable en calibration")
    equal(cents(check.price), price[kept], "Cours de calibration")
    duration, status = resolve(first[kept])
    end = fill[kept] + 60 * duration
    equal(status, check.status, "Classe de calibration")
    equal(end, check.label_end, "Résolution avant le seuil")
    equal(groups(fill[kept], end, status), check.episode, "Regroupement des succès de calibration")
    require(end.max() < cut < start, "Information de calibration tardive")
    duration, status = resolve(first[test], (stop - fill[test]) // 60)
    f = fill[test]
    ep = groups(f, f + 60 * duration, status)
    valid = (status >= 0) & (status <= 2)
    win = status == 1
    perf = pd.read_csv(R / "evaluation/classification.csv")
    for seed in (42, 137):
        sub = perf[(perf.seed == seed) & (perf.year == year) & (perf.side == side)].set_index("method")
        sig = pd.read_parquet(R / f"scores/{year}/{seed}/signals.parquet")
        for k in sig:
            alert = sig[k].to_numpy() == direction
            counts = {
                "resolved": valid.sum(),
                "positives": win.sum(),
                "alerts": alert.sum(),
                "unresolved_alerts": (alert & ~valid).sum(),
                "tp": (alert & win).sum(),
                "fp": (alert & valid & ~win).sum(),
                "no_fill": (alert & ((f < 0) | (f >= stop))).sum(),
                "episodes": len(np.unique(ep[win])),
                "detected": len(np.unique(ep[win & alert])),
            }
            equal(sub.loc[k, list(counts)], list(counts.values()), "Effectifs de " + k)
    return {
        "side": side,
        "year": year,
        "rows": len(test),
        "cutoff": stop,
        "cal_n": len(kept),
        "cal_wins": (check.status == 1).sum(),
        "test_base": win.sum() / valid.sum(),
        "wins": win.sum(),
        "adverse": (status == 2).sum(),
        "expired": (status == 0).sum(),
        "ambiguous": (status == 3).sum(),
        "censored": ((status < 0) & (f > 0) & (f < stop)).sum(),
        "unavailable": ((f < 0) | (f >= stop)).sum(),
        "episodes": len(np.unique(ep[win])),
        "censored_by_cut": (resolve(first[test])[1] != status).sum(),
    }


def labels(side):
    d = -1 if side == "down" else 1
    # Ouvertures strictement antérieures. La dernière clôture peut matérialiser la borne.
    candles = pd.read_parquet(
        BARS, columns=["time", "open", "high", "low", "close"], filters=[("time", "<", LIMIT)]
    )
    t = candles.time.to_numpy(np.int64)
    op, high, low, last = cents(candles[["open", "high", "low", "close"]]).T
    first = first_passage(t, op, high, low, d)[:-1]
    times = t[:-1] + 60
    lab = pd.read_parquet(
        R / f"labels/{side}.parquet", columns=COLUMNS, filters=[("decision_time", "<", LIMIT)]
    )
    equal(times, lab.decision_time, "Horloge du label")
    equal(
        first, lab[["observed", "first_target", "first_adverse", "priority"]], "Deux premiers contacts"
    )
    fill = np.where(first[:, 0] > 0, times + 60, -1)
    equal(fill, lab.fill_time, "Entrée potentielle")
    duration, status = resolve(first)
    end = np.where(fill > 0, fill + duration * 60, -1)
    equal(duration, lab.duration, "Durées")
    equal(status, lab.status, "Issues")
    equal(end, lab.label_end, "Fins")
    ep = groups(fill, end, status)
    equal(ep, lab.episode, "Épisodes")
    case = pd.read_csv(A / "triggers/alerts.csv")
    usable = case[(case.side == d) & (case.executable == 1)]
    ix = np.searchsorted(times, usable.decision_time)
    equal(times[ix], usable.decision_time, "Instant des alertes")
    equal(fill[ix], usable.fill_time, "Remplissages des alertes")
    equal(end[ix], usable.label_end, "Résolutions des alertes")
    equal(status[ix], usable.status, "Issues des alertes")
    equal(ep[ix], usable.episode.fillna(-1), "Groupes des alertes")
    equal(op[ix + 2], cents(usable.entry_price), "Prix des alertes")
    settled = usable[usable.executed == 1]
    equal(
        cents(settled.net),
        d * (cents(settled.exit_price) - cents(settled.entry_price)) - FEE,
        "Frais des alertes",
    )
    rows = [
        {
            "side": side,
            "year": 0,
            "rows": len(times),
            "cutoff": LIMIT,
            "wins": (status == 1).sum(),
            "adverse": (status == 2).sum(),
            "expired": (status == 0).sum(),
            "ambiguous": (status == 3).sum(),
            "censored": ((status < 0) & (fill > 0)).sum(),
            "unavailable": (fill < 0).sum(),
            "episodes": len(np.unique(ep[ep > 0])),
            "alerts": len(usable),
            "trades": len(settled),
        }
    ]
    for y in (2023, 2024):
        with np.load(R / f"splits/{y}.npz") as z:
            rows.append(cohort(side, y, first, times, z["cal"], z["test"], times[z["tune"][0]], last))
    return rows


def holm_check(df, column):
    p = df.p.dropna().sort_values()
    expected = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    np.testing.assert_allclose(df.loc[p.index, column], expected, rtol=0, atol=1e-9)
    return {"tests": len(p), "significant": (expected <= 0.05).sum()}


def costs(prefix, tradefile, summary):
    path = A / "factors"
    x = pd.read_parquet(path / (tradefile + ".parquet"))
    cols = ["year", "seed", "name", "draw"]
    grouped = pd.read_csv(path / (summary + ".csv"))
    if prefix == "factor":
        cols += ["timing", "direction", "exit"]
        grouped = grouped[grouped["mode"] == "portfolio"]
    key = cols + ["trade"]
    require(not x.duplicated(key).any(), "Numéro de transaction témoin")
    equal(x.fill_time, x.decision_time + 60, "Latence des témoins")
    require((x.exit_time > x.fill_time).all() and x.exit_time.max() < LIMIT, "Fin hors bornes")
    equal(x.gross_cents, x.side * (x.exit_cents - x.entry_cents), "Brut témoin")
    equal(cents(x.net), x.gross_cents - FEE, "Frais témoin")
    for year, sub in x.groupby("year"):
        with np.load(R / f"splits/{year}.npz") as z:
            ix = z["test"]
        candles = pd.read_parquet(
            BARS, columns=["time", "open"], filters=[("time", "<", LIMIT - 60)]
        ).iloc[ix]
        times = candles.time.to_numpy()
        equal(times[sub.decision] + 60, sub.decision_time, "Décisions des témoins")
        equal(times[sub.decision + 2], sub.fill_time, "Ouvertures des témoins")
        equal(cents(candles.open)[sub.decision + 2], sub.entry_cents, "Prix des témoins")
    x["age"] = (x.exit_time - x.fill_time) // 60
    totals = x.groupby(cols).agg(trades=("side", "size"), net=("net", "sum"), minutes=("age", "sum"))
    grouped = grouped.set_index(cols).sort_index()
    equal(totals.index.to_list(), grouped.index.to_list(), "Identifiants de tirage")
    equal(totals[["trades", "minutes"]], grouped[["trades", "minutes"]], "Exposition")
    days = np.where(grouped.index.get_level_values("year") == 2023, 365, 366)
    np.testing.assert_allclose(totals.net / days, grouped.net_day, rtol=0, atol=1e-8)
    return {"trades": len(x), "draws": len(grouped), "fee": FEE * len(x) / 100}


def measure():
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("spawn")) as pool:
        output = list(pool.map(labels, SIDES))
    save_csv("clocks", [row for block in output for row in block])
    results = {}
    for prefix, tradefile, summary in [
        ("legacy", "draw_trades", "draws"),
        ("factor", "factor_trades", "factor_draws"),
    ]:
        results[prefix] = costs(prefix, tradefile, summary)
    parts = []
    for folder in ("accounts", "triggers", "factors", "calibration"):
        path = "holm.csv" if folder == "calibration" else "contrasts.csv"
        df = pd.read_csv(A / folder / path)
        results[folder] = holm_check(df, "holm_family" if folder == "accounts" else "holm")
        if folder != "calibration":
            parts.append(df.p.dropna().to_numpy())
    ps = np.sort(np.concatenate(parts))
    results["global"] = {
        "tests": len(ps),
        "significant": int((np.maximum.accumulate(ps * np.arange(len(ps), 0, -1)) <= 0.05).sum()),
    }
    save(OUT / "crosschecks.json", results)


def main():
    files = [
        *CODE,
        Path(__file__),
        BARS,
        R / "evaluation/classification.csv",
        A / "calibration/keep.csv",
        A / "calibration/holm.csv",
        A / "triggers/alerts.csv",
        *(A / path / "contrasts.csv" for path in ("accounts", "triggers", "factors")),
        *(R / f"labels/{side}.parquet" for side in SIDES),
        *(R / f"splits/{y}.npz" for y in (2023, 2024)),
        *(R / f"scores/{y}/{s}/signals.parquet" for y, s in KEYS),
        *(
            A / "factors" / f
            for f in ["draw_trades.parquet", "factor_trades.parquet", "draws.csv", "factor_draws.csv"]
        ),
    ]
    with Campaign(OUT) as c:
        c.stage("windows", measure, inputs=files, outputs=[OUT / "clocks.csv", OUT / "crosschecks.json"])
    print(load(OUT / "crosschecks.json"))


if __name__ == "__main__":
    main()
