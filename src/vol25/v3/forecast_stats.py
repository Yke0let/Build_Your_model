"""Évaluation des prévisions et des effets appariés. Aucun résultat de portefeuille."""

from collections import defaultdict

import numpy as np
import pandas as pd

from vol25.core import save

from .forecast_data import A, C
from .forecast_math import SIDES, H, bootstrap, pava_holm
from .paths import csv, read


def mean(v):
    return np.mean(v) if len(v) else np.nan


def reliability(p, y, info):
    ok = np.isfinite(p) & np.isfinite(y)
    p = p[ok]
    y = y[ok]
    rows = []
    err = 0.0
    bins = np.minimum(9, (p * 10).astype(int))
    for j in range(10):
        ix = bins == j
        n = int(ix.sum())
        wins = int(y[ix].sum())
        pred = float(p[ix].sum())
        err += abs(pred - wins)
        rows.append(
            dict(
                **info, bin=j, count=n, mean_score=mean(p[ix]), wins=wins, rate=mean(y[ix]), weak=n < 20
            )
        )
    return rows, err / len(p) if len(p) else np.nan


def metrics(t, sig, state, episode, known, p, raw, side, period, tag):
    use = np.isin(state, [0, 1, 2])
    pair = use & np.isfinite(p)
    y = state == 1
    alarm = sig == side
    hits = alarm & y
    true_eps = np.unique(episode[y])
    seen, first = np.unique(episode[hits], return_index=True)
    # Délai d'exécution par rapport au premier remplissage M1 du groupe historique.
    delay = (t[hits][first] + 60 - seen) / 60
    false_pos = (alarm & use & ~y).sum()
    cal, ece = reliability(p, np.where(use, y, np.nan), tag)
    direct = use & np.isfinite(raw)
    summary = {
        **tag,
        "n": len(t),
        "scored": np.isfinite(p).sum(),
        "resolved": use.sum(),
        "positive": y.sum(),
        "censored": (state == -1).sum(),
        "ambiguous": (state == 3).sum(),
        "alerts": alarm.sum(),
        "resolved_alerts": (alarm & use).sum(),
        "hits": hits.sum(),
        "false_positives": false_pos,
        "false_per_calendar_week": false_pos / period,
        "coverage": mean(np.isfinite(p)),
        "decision_rate": mean(alarm),
        "precision": mean(y[alarm & use]),
        "episodes": len(true_eps),
        "found": len(seen),
        "recall": len(seen) / len(true_eps) if len(true_eps) else np.nan,
        "mean_alert_delay_min": mean(delay),
        "mean_time_to_hit_min": mean((known[hits] - t[hits]) / 60),
        "supported": pair.sum(),
        "brier": mean((p[pair] - y[pair]) ** 2),
        "brier_raw": mean((raw[direct] - y[direct]) ** 2),
        "ece10": ece,
        "weak": pair.sum() < 20 or len(true_eps) < 10,
    }
    return summary, cal


def forecasts(year, z, labels, rows):
    for side in SIDES:
        status = labels[labels.side == side].sort_values("t")
        state = status.status.to_numpy()
        eps = status.episode.to_numpy()
        t = status.t.to_numpy()
        known = status.known_at.to_numpy()
        signals = z[z.side == side]
        prior = signals[signals.method == "frequency"].sort_values("t").probability.to_numpy()
        weeks = (366 if year == 2024 else 365) / 7
        for method, part in signals.groupby("method", sort=False):
            tab = part.sort_values("t")
            np.testing.assert_array_equal(tab.t, t)
            a, p, sig = (tab[k].to_numpy() for k in ["raw", "probability", "signal"])
            group = tab.regime.to_numpy()
            cont = tab.continuation.to_numpy()
            keys = {"method": method, "side": side}
            sub = {
                "all": np.ones(len(a), bool),
                "continuation": cont == side,
                "reversal": cont == -side,
                **{f"regime{r}": group == r for r in (-1, 0, 1)},
            }
            for name, use in sub.items():
                rec, bins = metrics(
                    t[use],
                    sig[use],
                    state[use],
                    eps[use],
                    known[use],
                    p[use],
                    a[use],
                    side,
                    weeks,
                    {**keys, "subset": name},
                )
                rows["previsions"].append(rec)
                rows["fiabilite"].extend(bins)
            if method != "frequency":
                y = np.where(np.isin(state, [0, 1, 2]), state == 1, np.nan)
                diff = (p - y) ** 2 - (prior - y) ** 2
                for w in (56, 28, 84):
                    rows["effets"].append(
                        dict(
                            **keys,
                            block_days=w,
                            paired=int(np.isfinite(diff).sum()),
                            **bootstrap(diff, t, w, year),
                        )
                    )


def risks(pred, labels, rows):
    joined = pred.merge(labels, on=["i", "t", "side"], validate="m:1")
    for (method, side, h), part in joined.groupby(["method", "side", "horizon_min"], sort=False):
        assert h in H
        status = part[f"status{h}"].to_numpy()
        p = part[["success", "adverse", "survival"]].to_numpy()
        supported = np.isfinite(p).all(1)
        use = supported & (status >= 0)
        for priority in (1, 2):
            y = np.where(status == 3, priority, status)
            key = {"method": method, "side": side, "horizon_min": h, "priority": priority}
            rec = {
                **key,
                "n": len(p),
                "unsupported": (~supported).sum(),
                "ambiguous": (status == 3).sum(),
                "censored": (status < 0).sum(),
                "support": use.sum(),
                "weak": use.sum() < 20,
            }
            total = []
            for j, (target, state) in enumerate((("success", 1), ("adverse", 2), ("survival", 0))):
                x = p[use, j]
                truth = y[use] == state
                brier = mean((x - truth) ** 2)
                total.append(brier)
                rec.update(
                    {
                        target + "_rate": mean(truth),
                        target + "_prediction": mean(x),
                        target + "_brier": brier,
                    }
                )
                bins, ece = reliability(x, truth, {**key, "target": target})
                rec[target + "_ece"] = ece
                rows["fiabilite_survie"].extend(bins)
            rec["multiclass_brier"] = sum(total)
            rows["survie"].append(rec)


def amplitudes(pred, labels, rows):
    joined = pred.merge(labels, on=["i", "t", "side"], validate="m:1")
    for (method, side), part in joined.groupby(["method", "side"]):
        for field, prefix in (("potential", "q"), ("mae", "mae")):
            x = part[[prefix + str(k) for k in (10, 50, 90)]].to_numpy()
            truth = part[field].to_numpy()
            valid = np.isfinite(truth) & np.isfinite(x).all(1)
            if np.any(np.diff(x, axis=1) < 0):
                raise ValueError("Quantiles croisés")
            y = truth[valid]
            q = x[valid]
            err = y[:, None] - q
            u = np.array([0.1, 0.5, 0.9])
            pin = np.maximum(u * err, (u - 1) * err)
            rows["amplitude"].append(
                dict(
                    method=method,
                    side=side,
                    field=field,
                    n=len(x),
                    support=len(y),
                    unsupported=(~np.isfinite(x).all(1)).sum(),
                    incomplete=(~np.isfinite(truth)).sum(),
                    coverage80=mean((q[:, 0] <= y) & (y <= q[:, 2])),
                    width=mean(q[:, 2] - q[:, 0]),
                    mae50=mean(np.abs(err[:, 1])),
                    actual=mean(y),
                    predicted_median=mean(q[:, 1]),
                    weak=len(y) < 20,
                    **{f"pin{j}": mean(pin[:, k]) for k, j in enumerate((10, 50, 90))},
                    **{f"rate{j}": mean(y <= q[:, k]) for k, j in enumerate((10, 50, 90))},
                )
            )


def branches(pred, labels, rows):
    joined = pred.merge(labels, on=["i", "t", "side"], validate="m:1")
    for (name, side, omit), part in joined.groupby(["method", "side", "omit"]):
        p, delta = part.probability.to_numpy(), part.delta.to_numpy()
        s = part.status.to_numpy()
        y = s == 1
        use = np.isin(s, [0, 1, 2]) & np.isfinite(p)
        effect = delta * (2 * (p - y) - delta)
        rows["ablation"].append(
            {
                "method": name,
                "side": side,
                "omit": omit,
                "alerts_changed": part.changed.sum(),
                "n": len(part),
                "support": use.sum(),
                "mean_abs_delta": mean(np.abs(delta[use])),
                "brier_without": mean((p[use] - y[use]) ** 2),
                "delta_brier": mean(effect[use]),
                "mean_attention": part.attention.mean(),
                "delta_q50": part.delta_q50.mean(),
                "delta_mae50": part.delta_mae50.mean(),
            }
        )


def summary(job, out):
    year, seed = job

    def load(name):
        return pd.read_parquet(out / (name + ".parquet"), use_threads=False)

    data = defaultdict(list)
    lab = load("statuts")
    predictions = load("atelier")
    forecasts(year, predictions, lab, data)
    risks(load("risques"), lab, data)
    amplitudes(load("amplitudes"), lab, data)
    branches(load("branches"), lab, data)
    data["recherche"] = read(out / "recherche.json")
    perf = read(out / "performance.json")
    for name, parts in perf.items():
        progress = read(out / name / "training.json")
        data["entraînement"].append(
            dict(method=name, **{k: v for k, v in progress.items() if k != "history"})
        )
        for prec, info in parts.items():
            data["precision"].append(dict(method=name, precision=prec, **info))
    retrospective = pd.read_parquet(A / f"common-{year}/retrospectif.parquet", use_threads=False)
    for (filtered, smoothed), part in retrospective.groupby(["filtered", "smoothed"]):
        data["regimes"].append({"filtered": filtered, "smoothed": smoothed, "count": len(part)})
    return {k: pd.DataFrame(v).assign(year=year, seed=seed) for k, v in data.items()}


def publish(jobs):
    result = defaultdict(list)
    checks = []
    for year, seed in jobs:
        base = A / "stats" / f"{year}-{seed}"
        checks.append(read(A / f"{year}-{seed}/coherence.json"))
        for name in read(base / "tables.json"):
            result[name].append(pd.read_parquet(base / f"{name}.parquet", use_threads=False))
    for name, parts in result.items():
        df = pd.concat(parts, ignore_index=True)
        if name == "effets":
            df["p_holm"] = pava_holm(df.p)
            df["family"] = df.p.notna().sum()
            df["significant"] = df.p_holm < 0.05
        csv(C / (name + ".csv"), df)
    save(C / "registre.json", {"jobs": checks, "tables": list(result), "seeds_are_repeats": True})


def compute(job, out):
    from vol25.core import table

    stats = summary(job, A / f"{job[0]}-{job[1]}")
    for name, frame in stats.items():
        table(out / f"{name}.parquet", frame)
    save(out / "tables.json", list(stats))
