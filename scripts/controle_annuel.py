"""Contrôle CPU annuel indépendant des fonctions de simulation, de classement et d’inférence."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from vol25.data import load_m1
from vol25.events import labels
from vol25.rules import signals

ROOT = Path("artifacts/annuel-v1")
SOURCE = Path("artifacts/recherche-v2")
PLAN = Path("docs/ANNUEL.json")
YEARS = (2023, 2024)
SEEDS = (42, 137)
DAY = 86400
VARIANTS = {
    "entry_confirmation",
    "entry_invalidation",
    "entry_pullback",
    "entry_abstain",
    "upper_bound",
    "ratio_10",
    "delayed",
}
FILES = {
    "probabilities.npy",
    "times.npy",
    "index.json",
    "signals.parquet",
    "outcomes.parquet",
    "failures.parquet",
    "curves.json",
    "trades.parquet",
    "metrics.parquet",
    "paired_daily.npy",
    "loss_daily.npy",
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(actual, expected, reason, atol=1e-8):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=atol, equal_nan=True, err_msg=reason)


def fields(row, **expected):
    compare(
        np.array([row[k] for k in expected], dtype=float),
        np.array(list(expected.values()), dtype=float),
        str(list(expected)),
    )


def epoch(year):
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp())


def source(script):
    cfg = read(PLAN)
    for key, value in {
        "source": SOURCE.name,
        "id": ROOT.name,
        "years": list(YEARS),
        "seeds": list(SEEDS),
        "methods": 61,
        "rules": 10,
        "variants": 7,
        "cost": 0.1,
        "stress": 0.2,
        "bootstrap_reps": 50000,
        "block": 7,
        "budget": 7,
    }.items():
        check(cfg[key] == value, "Protocole modifié " + key)
    check(sha(SOURCE / "frozen.json") == cfg["manifest"], "Empreinte du gel")
    frozen = read(SOURCE / "frozen.json")
    check(frozen["consumed"] is False and frozen["eligible"] is False, "Période réservée")
    for root, entries in ((Path("."), frozen["signature"]), (SOURCE, frozen["files"])):
        for f, checksum in entries.items():
            check(sha(root / f) == checksum, "Source altérée " + f)
    scripts = [script, Path("scripts/extension.py"), Path("scripts/detecteur.py")]
    key = json.dumps([cfg, *map(sha, scripts)], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


def calendar(year):
    """Reconstruction de l’ATR à partir des seules barres M1 disponibles à chaque clôture."""
    check(year in YEARS, "Année hors champ")
    start, stop = epoch(year), epoch(year + 1)
    days = (stop - start) // DAY
    f = load_m1("Data", start - DAY, stop - 60)
    run = f.time.diff().ne(60).cumsum()
    q = f.groupby([run.rename("run"), (f.time // 900).rename("quarter")], sort=False)
    bars = q.agg(n=("time", "size"), h=("high", "max"), l=("low", "min"), c=("close", "last"))
    bars = bars[bars.n == 15].reset_index()
    prev = bars.groupby("run").c.shift()
    tr = pd.concat([bars.h - bars.l, (bars.h - prev).abs(), (bars.l - prev).abs()], axis=1).max(axis=1)
    atr = tr.groupby(bars.run).rolling(14).mean().reset_index(level=0, drop=True)
    atr.index = (bars.quarter + 1) * 900
    f["atr"] = (f.time + 60).map(atr).groupby(run).ffill()
    keep = f.time >= start - 60
    rules = signals(f).loc[keep].reset_index(drop=True)
    f = f.loc[keep].reset_index(drop=True)
    t = f.time.to_numpy() + 60
    check(t[0] == start and t[-1] == stop - 60 and np.all(np.diff(t) > 0), "Ordre des décisions")
    check(len(t) == {2023: 525389, 2024: 526903}[year], "Nombre de décisions")
    lab = labels(f, f.atr)
    for offset in [0, len(t) // 2, len(t) - 512]:
        sample = f.iloc[offset : offset + 512]
        oracle = labels(sample, sample.atr, reference=True)
        usable = oracle.index[:-61]
        compare(lab.y.loc[usable], oracle.y.loc[usable], "Oracle des cibles")
    return f, lab, rules, t, days


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = np.empty(len(order))
    last = 0.0
    for i, ix in enumerate(order):
        last = max(last, min(1.0, (len(order) - i) * values[ix]))
        adjusted[ix] = last
    return adjusted


def weights(days, seed, reps=50000, block=7):
    """Matrice de multiplicité de chaque date dans chaque tirage de blocs circulaires."""
    full, tail = divmod(days, block)
    starts = np.random.default_rng(seed).integers(days, size=(reps, full + bool(tail)))
    offsets = days * np.arange(reps)
    counts = (
        np.bincount((starts[:, :full] + offsets[:, None]).ravel(), minlength=days * reps)
        .reshape(reps, days)
        .astype(np.int16)
    )
    mult = counts.copy()
    for i in range(1, block):
        mult += np.roll(counts, i, axis=1)
    for i in range(tail):
        mult[np.arange(reps), (starts[:, -1] + i) % days] += 1
    check(np.all(mult.sum(1) == days), "Nombre de jours par tirage")
    return mult.astype(float) / days


def statistics(daily, matrix, tests, rows, prefix=""):
    values = matrix @ daily.T
    center = daily.mean(1)
    quantiles = np.quantile(values, [0.025, 0.975, 0.05 / tests], axis=0)
    p = (1 + (values >= 2 * center).sum(0)) / (1 + len(values))
    for key, expected in zip(
        ("mean", "lo", "hi", "lower_simultaneous", "p"), (center, *quantiles, p), strict=True
    ):
        compare(rows[prefix + key], expected, prefix + key)
    return float(p.min())


def random_calendar(f, tr, seed, start, days):
    """Tirages disjoints de même sens et durée, puis agrégation par date de sortie."""
    if not len(tr):
        return np.zeros(days), 0
    t, u, o, c = (f[k].to_numpy() for k in ("time", "atr", "open", "close"))
    fills = np.searchsorted(t, tr.fill_time.to_numpy())
    bars = tr.bars.to_numpy(int)
    # Les intervalles admissibles se rencontrent à mi-distance entre deux positions.
    edge = np.concatenate(([2], (fills[:-1] + bars[:-1] + fills[1:]) // 2, [len(f)]))
    lower, upper = edge[:-1], edge[1:] - bars + 1
    rng = np.random.default_rng(seed)
    trial = rng.integers(lower, upper, size=(32, len(tr)))
    fallback = 0
    for attempt in range(9):
        exits = trial + bars - 1
        bad = (t[exits] - t[trial - 2] != (bars + 1) * 60) | ~(u[trial - 2] > 0)
        if not bad.any():
            break
        if attempt == 8:
            fallback = int(bad.sum())
            trial[bad] = np.broadcast_to(fills, trial.shape)[bad]
        else:
            trial[bad] = rng.integers(lower, upper, size=trial.shape)[bad]
    exits = trial + bars - 1
    check((exits[:, :-1] < trial[:, 1:]).all(), "Chevauchement des calendriers")
    check(
        (t[exits] - t[trial - 2] == (bars + 1) * 60).all() and (u[trial - 2] > 0).all(),
        "Trou dans un calendrier",
    )
    net = (c[exits] - o[trial]) * tr.side.to_numpy() / u[trial - 2] - 0.1
    day = (t[exits] - start) // DAY
    check(day.min() >= 0 and day.max() < days, "Sortie aléatoire hors année")
    return np.bincount(day.ravel(), weights=net.ravel(), minlength=days) / 32, fallback


def economy(f, t, tr, sig, row, name, start, days, seed):
    d, fill, end, side, bars, entry, exit_price, scale, gross, net = (
        tr[col].to_numpy()
        for col in (
            "decision_time",
            "fill_time",
            "exit_time",
            "side",
            "bars",
            "entry_price",
            "exit_price",
            "scale",
            "gross",
            "net",
        )
    )
    check(
        ((start <= d) & (d < fill) & (fill < end) & (end < start + days * DAY)).all(),
        "Frontière des transactions",
    )
    check(
        (end[:-1] < d[1:]).all()
        and ((end - fill) == bars * 60).all()
        and ((bars >= 1) & (bars <= 60)).all(),
        "Ordre des transactions",
    )
    ix = np.searchsorted(t, d)
    np.testing.assert_array_equal(t[ix], d)
    np.testing.assert_array_equal(sig[ix], side)
    compare(scale, f.atr.to_numpy()[ix], "ATR de décision")
    check((scale > 0).all() and (tr["size"] == 1).all(), "Taille ou unité")
    if name == "entry_abstain":
        check(not len(tr), "Transaction malgré abstention")
    if name == "entry_pullback":
        check(((fill - d >= 60) & (fill - d <= 300)).all(), "Validité de l’ordre limite")
        limit = f.close.to_numpy()[ix] - side * 0.25 * scale
        check((side * (entry - limit) <= 1e-8).all(), "Prix limite")
    else:
        delay = {"entry_confirmation": 120, "entry_invalidation": 120, "delayed": 180}.get(name, 60)
        check((fill - d == delay).all(), "Latence")
        compare(entry, f.open.to_numpy()[np.searchsorted(t, fill + 60)], "Entrée à l’ouverture")
    end_ix = np.searchsorted(t, end)
    np.testing.assert_array_equal(t[end_ix], end)
    check(
        (f.low.to_numpy()[end_ix] <= exit_price + 1e-8).all()
        and (exit_price <= f.high.to_numpy()[end_ix] + 1e-8).all(),
        "Sortie hors des extrêmes de la bougie",
    )
    compare(gross, side * (exit_price - entry) / scale, "Brut")
    compare(net, gross - 0.1, "Net")
    compare(tr.scenario_cost, 0.1, "Coût")
    day = (end - 1 - start) // DAY
    actual = np.bincount(day, weights=net, minlength=days)
    baseline, fallback = random_calendar(f, tr, seed, start, days)
    equity = np.r_[0.0, net.cumsum()]
    peak = np.maximum.accumulate(equity)
    underwater = 0
    if len(end):
        # Durée entre chaque sommet et la première récupération, ou la dernière clôture.
        timestamps = np.r_[fill[0], end]
        peaks = np.flatnonzero(equity == peak)
        until = np.r_[peaks[1:], len(end)]
        mask = (until > peaks + 1) | ((until == len(end)) & (equity[-1] < peak[-1]))
        underwater = int(np.max((timestamps[until] - timestamps[peaks])[mask], initial=0))
    losses = -net[net < 0]
    gains = net[net > 0]
    vol = actual.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(actual, 0) ** 2))
    fields(
        row,
        trades=len(tr),
        gross=gross.sum(),
        net=net.sum(),
        stress_net=net.sum() - 0.1 * len(tr),
        random_net_day=baseline.mean(),
        net_per_day=net.sum() / days,
        mean=(actual - baseline).mean(),
        exposure=bars.sum() / (days * 1440),
        turnover=2 * len(tr),
        max_drawdown=(peak - equity).max(),
        underwater_seconds=underwater,
        expectancy=net.mean() if len(net) else np.nan,
        profit_factor=gains.sum() / losses.sum() if len(losses) else np.nan,
        realized_ratio=gains.mean() / losses.mean() if len(gains) and len(losses) else np.nan,
        tail_01=np.quantile(net, 0.01) if len(net) else np.nan,
        sharpe=actual.mean() / vol * np.sqrt(365) if vol else np.nan,
        sortino=actual.mean() / downside * np.sqrt(365) if downside else np.nan,
        ambiguous=tr.ambiguous.sum(),
        ticks=0,
    )
    return actual - baseline, fallback


def classification(p, sig, lab, days, t, start, row, threshold):
    y = lab.y.fillna(-2).to_numpy(int) + 1
    good = y >= 0
    target = y[good]
    valid = p[good]
    valid = valid / valid.sum(1)[:, None]
    assigned = valid[np.arange(len(target)), target]
    fields(
        row,
        n=len(y),
        resolu=good.sum(),
        couverture=good.mean(),
        alertes=np.count_nonzero(sig),
        logloss=-np.log(assigned.clip(np.finfo(float).eps, 1)).mean(),
        brier=(1 - 2 * assigned + np.einsum("ij,ij->i", valid, valid)).mean(),
        threshold=threshold,
    )
    day = (t - start) // DAY
    counts = np.bincount(day[good], minlength=days)
    check(counts.min() > 0 and len(counts) == days, "Journée non résolue")
    parts = np.flatnonzero(np.r_[True, np.diff(day) != 0, True])
    episodes = lab.episode_id.to_numpy()[good]
    for cls, suffix, key in ((0, "bas", "down_minutes"), (2, "haut", "up_minutes")):
        correct = target == cls
        alerts = sig[good] == cls - 1
        selected = correct & alerts
        pos = np.flatnonzero(selected)
        hit, first = np.unique(episodes[pos], return_index=True)
        total = np.unique(episodes[correct])
        order = np.argsort(-valid[:, cls], kind="stable")
        ends = np.flatnonzero(np.r_[np.diff(valid[order, cls]) != 0, True])
        hits = correct[order].cumsum()[ends]
        ap = (np.diff(np.r_[0, hits]) * (hits / (ends + 1))).sum() / correct.sum()
        # Le seuil quotidien est défini avant de retirer les cibles non résolues.
        top = []
        for i in range(days):
            a, b = parts[i : i + 2]
            scores = p[a:b, cls]
            cut = np.partition(scores, -7)[-7]
            strict = np.flatnonzero(scores > cut)
            ties = np.flatnonzero(scores == cut)[: 7 - len(strict)]
            top.extend((np.concatenate((strict, ties)) + a).tolist())
        obs = y[top]
        resolved = obs[obs >= 0]
        metrics = {
            "episodes": len(total),
            "rappel_episode": len(hit) / len(total),
            "prevalence": correct.mean(),
            "fp_jour": ((~correct) & alerts).sum() / days,
            "precision": correct[alerts].mean() if alerts.any() else np.nan,
            "pr_auc": ap,
            "avance_min": np.median(lab[key].to_numpy()[good][pos[first]]) if len(pos) else np.nan,
            "resolus_budget": len(resolved),
            "precision_budget": (resolved == cls).mean() if len(resolved) else np.nan,
        }
        fields(row, **{k + "_" + suffix: v for k, v in metrics.items()})
    loss = -np.log(p[good][np.arange(len(target)), target].clip(1e-15, 1))
    return np.bincount(day[good], weights=loss) / counts


def check_rules(failures, rules, lab):
    check(len(failures) == 20, "Nombre de diagnostics de règles")
    y = lab.y.to_numpy()
    expected = [(name, d) for name in rules for d in (-1, 1)]
    check(list(zip(failures.rule, failures.direction, strict=True)) == expected, "Ordre des règles")
    valid = np.isfinite(y)
    for _, r in failures.iterrows():
        alert = rules[r.rule].to_numpy() == r.direction
        use = alert & valid
        misses = (use & (y != r.direction)).sum()
        fields(
            r,
            alerts=use.sum(),
            failures=misses,
            precision=1 - misses / use.sum() if use.any() else np.nan,
            false_per_day=misses * 1440 / valid.sum(),
            ambiguities=(alert & lab.status.eq("ambiguous").to_numpy()).sum(),
            hard_negatives=(use & lab.hard_negative.to_numpy()).sum(),
        )


def inspect_task(year, seed, f, lab, rules, t, days):
    folder = ROOT / str(year) / str(seed)
    stamp = epoch(year)
    info = read(folder / "complete.json")
    check(info["path"] == str(folder) and set(info["files"]) == FILES, "Inventaire annuel")
    for file, digest in info["files"].items():
        check(digest == sha(folder / file), "Fichier altéré " + file)
    index = read(folder / "index.json")
    thresholds = read(SOURCE / f"{year}-01-01" / str(seed) / "thresholds.json")
    methods = sorted(thresholds)
    scenarios = sorted(set(methods) | VARIANTS | {"rule_" + r for r in rules})
    check(
        index["methods"] == methods
        and len(methods) == 61
        and index["scenarios"] == scenarios
        and len(scenarios) == 78,
        "Ordre du registre",
    )
    fields(index, year=year, seed=seed, n=len(t), days=days, start=stamp, stop=epoch(year + 1))
    check(index["version"] == read(SOURCE / "state.json")["version"], "Version du gel")
    np.testing.assert_array_equal(np.load(folder / "times.npy"), t)
    probs = np.load(folder / "probabilities.npy", mmap_mode="r")
    check(probs.shape == (61, len(t), 3), "Dimensions des probabilités")
    table = pd.read_parquet(folder / "metrics.parquet").set_index("name")
    check(
        list(table.index) == scenarios and table.seed.eq(seed).all() and table.year.eq(year).all(),
        "Ordre des lignes de mesures",
    )
    check(list(table.index[table.loss_p.notna()]) == methods, "Famille des scores")
    signals_file = pd.read_parquet(folder / "signals.parquet")
    np.testing.assert_array_equal(signals_file.decision_time, t)
    check(sorted(signals_file.columns) == sorted(["decision_time", *scenarios]), "Colonnes des signaux")
    for key in rules:
        np.testing.assert_array_equal(rules[key], signals_file["rule_" + key])
    for key in VARIANTS:
        np.testing.assert_array_equal(signals_file[key], signals_file.stacking)
    outcomes = pd.read_parquet(folder / "outcomes.parquet")
    pd.testing.assert_frame_equal(outcomes, lab, check_exact=False, atol=1e-7, rtol=1e-10)
    check(
        outcomes.label_end.max() < epoch(year + 1)
        and (outcomes.available_at <= outcomes.decision_time).all(),
        "Cibles hors champ",
    )
    check_rules(pd.read_parquet(folder / "failures.parquet"), rules, lab)
    curves = read(folder / "curves.json")
    check(sorted(curves) == methods, "Registre des courbes")
    for pair in curves.values():
        check(set(pair) == {"bas", "haut"}, "Sens incomplet")
        for curve in pair.values():
            check(
                len(curve["precision"]) == len(curve["recall"]) <= 300
                and len(curve["observed"]) == len(curve["predicted"]) <= 10,
                "Dimensions des courbes",
            )
            check(
                all(all(0 <= v <= 1 for v in values) for values in curve.values()), "Borne des courbes"
            )
    tr = pd.read_parquet(folder / "trades.parquet")
    check(
        list(tr.source.unique()) == list(table.index[table.trades > 0]), "Ordre des scénarios du journal"
    )
    daily = np.load(folder / "paired_daily.npy")
    losses = np.load(folder / "loss_daily.npy")
    check(daily.shape == (78, days) and losses.shape == (61, days), "Dimensions quotidiennes")
    by = tr.groupby("source", sort=False).indices
    fallback = 0
    for i, name in enumerate(scenarios):
        trades = tr.iloc[by.get(name, [])]
        delta, nb = economy(
            f, t, trades, signals_file[name].to_numpy(), table.loc[name], name, stamp, days, seed
        )
        compare(daily[i], delta, "Flux quotidien " + name)
        fallback += nb
    print(f"{year}/{seed} · {len(tr)} transactions et 78 écarts économiques vérifiés", flush=True)
    scores = []
    units = f.atr.to_numpy()
    for i, name in enumerate(methods):
        p = probs[i]
        check(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Probabilités hors limites")
        compare(p.sum(1), 1.0, "Sommes des probabilités")
        signal = signals_file[name].to_numpy()
        expected = np.sign(p[:, 2] - p[:, 0]) * (
            (np.maximum(p[:, 0], p[:, 2]) > thresholds[name]) & (units > 0)
        )
        np.testing.assert_array_equal(signal, expected)
        scores.append(classification(p, signal, lab, days, t, stamp, table.loc[name], thresholds[name]))
    scores = np.array(scores)
    compare(losses, scores[methods.index("frequency")] - scores, "Écarts quotidiens de perte")
    matrix = weights(days, seed)
    p = statistics(daily, matrix, 312, table)
    q = statistics(losses, matrix, 244, table.loc[methods], "loss_")
    check(read(folder / "complete.json") == info, "Campagne modifiée pendant le contrôle")
    print(f"{year}/{seed} · 61 scores et 139 tests vérifiés", flush=True)
    return {
        "year": year,
        "seed": seed,
        "decisions": len(t),
        "days": days,
        "resolved": int(lab.y.notna().sum()),
        "trades": len(tr),
        "fallback_random": fallback,
        "min_raw_p": p,
        "min_raw_loss_p": q,
        "files": len(info["files"]),
    }


def inspect_year(year):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    data = calendar(year)
    return [inspect_task(year, seed, *data) for seed in SEEDS]


def totals(summary):
    files = [ROOT / str(yr) / str(seed) for yr in YEARS for seed in SEEDS]
    check(summary["tasks"] == [read(d / "complete.json") for d in files], "Table de provenance")
    m = pd.concat([pd.read_parquet(d / "metrics.parquet") for d in files], ignore_index=True)
    check(len(m) == 312 and m.loss_p.count() == 244, "Taille des familles")
    m["p_holm"] = holm(m.p.to_numpy())
    classified = m.loss_p.notna()
    m.loc[classified, "loss_holm"] = holm(m.loc[classified, "loss_p"].to_numpy())
    df = pd.read_csv(ROOT / "results.csv")
    pd.testing.assert_frame_equal(m, df, check_dtype=False, check_exact=False, atol=1e-11, rtol=1e-11)
    group = m.groupby(["seed", "name"])
    positive = int((group.net.min() > 0).sum())
    stress = int((group.stress_net.min() > 0).sum())
    fields(
        summary,
        records=312,
        comparisons=244,
        predictions=int(m.n.sum()),
        min_p=m.p_holm.min(),
        min_loss_p=m.loss_holm.min(),
        positive_both=positive,
        stress_positive_both=stress,
    )
    sig = m[m.p_holm < 0.05]
    return {
        "results_sha256": sha(ROOT / "results.csv"),
        "economic_tests": len(m),
        "loss_tests": int(classified.sum()),
        "significant": len(sig),
        "significant_net_positive": int((sig.net > 0).sum()),
        "significant_loss": int((m.loss_holm < 0.05).sum()),
        "positive_both": positive,
        "stress_positive_both": stress,
        "min_p": float(m.p_holm.min()),
        "min_loss_p": float(m.loss_holm.min()),
        "predictions": int(m.n.sum()),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("artifacts/verify/annuel.json"))
    args = cli.parse_args()
    digest = source(Path("scripts/annuel.py"))
    summary = read(ROOT / "summary.json")
    check(summary["digest"] == digest, "Provenance de la campagne")
    result = totals(summary)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        result["checks"] = [check for year in pool.map(inspect_year, YEARS) for check in year]
    check(
        read(ROOT / "summary.json") == summary and result["results_sha256"] == sha(ROOT / "results.csv"),
        "Agrégation modifiée",
    )
    result["digest"] = digest
    result["status"] = "ok"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
