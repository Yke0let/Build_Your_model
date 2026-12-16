"""Rapport français autonome et séries de consultation H4."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic

from .passage import groups, plan, unique_windows


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=7))


def md(frame):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, float):
            return f"{x:,.4f}".replace(",", " ").replace(".", ",")
        return str(x)

    return "\n".join(
        [
            "| " + " | ".join(frame.columns) + " |",
            "|" + "---|" * len(frame.columns),
            *["| " + " | ".join(map(fmt, r)) + " |" for r in frame.itertuples(index=False, name=None)],
        ]
    )


def overlap(root, dest):
    """Regrouper les fenêtres de succès au sein de chaque sens, puis tous sens réunis."""
    hits = []
    for side, name in ((-1, "down"), (1, "up")):
        lab = pd.read_parquet(
            root / "labels" / f"{name}.parquet",
            columns=["episode", "fill_time", "status", "label_end"],
            filters=[("status", "=", 1)],
        )
        hits.append(lab.assign(side=side))
    pool = pd.concat(hits, ignore_index=True)
    series = (
        pool.groupby(["episode", "side"], as_index=False)
        .agg(first=("fill_time", "min"), last=("label_end", "max"), n=("fill_time", "size"))
        .sort_values("first")
    )
    series["cluster"] = groups(
        series["first"].to_numpy(), series["last"].to_numpy(), np.ones(len(series), bool)
    )
    series["year"] = pd.to_datetime(series["first"], unit="s", utc=True).dt.year
    separate = unique_windows(pool)
    for file, frame in [("episodes.csv", series), ("disjoint.csv", separate)]:
        atomic(dest / file, lambda f, frame=frame: frame.to_csv(f, index=False))
    return {
        "pooled": int(series.cluster.nunique()),
        "disjoint": len(separate),
        "directions": len(series),
    }


def summarise(profile, p, delays, inc, econ, stats, tests, other, notes, counts):
    primary = inc.query("horizon == 20160")
    folds = econ.query("name=='consensus'")
    ref = tests.query("name=='consensus' and block==28 and reference=='random'")
    sign = tests.loc[tests.holm.le(0.05)]
    totals = econ.pivot(index="name", columns=["year", "seed"], values="net")
    positive = totals.index[(totals > 0).all(axis=1)]
    reliable = sign[sign.name.isin(positive) & sign.reference.eq("random")]
    common = econ.loc[
        econ.seed.eq(p["seeds"][0])
        & (
            econ.name.str.startswith("rule_")
            | econ.name.isin(
                ["logit", "lightgbm", "hazard", "native_32", "v1_32", "with_neighbors", "abstain"]
            )
        )
    ]
    return f"""# Volatility 25 (1s) · {profile} · V2 et V2.1

**Développement exploratoire.** Hypothèse provisoire de 16 000 unités de prix affiché. Aucune conversion MT5 ou monétaire. Données M1 entre {p["start"]} inclus et {p["stop"]} exclu. Les dates sont en UTC. Les réseaux utilisent cinq branches compressées et actualisent leurs scores toutes les quinze minutes. Les descripteurs des 21 unités et les décisions sont calculés à la minute. 2025 reste verrouillée. Aucun ordre réel.

**Bilan du consensus prédéfini** — {int((folds.net > 0).sum())} résultats nets positifs sur {len(folds)} essais année et graine. Sur {len(totals)} scénarios, {len(positive)} sont positifs dans tous ces essais. Parmi eux, {reliable.name.nunique()} se distinguent du témoin aléatoire apparié au moins une fois après correction de Holm. Les répétitions des règles déterministes et la réutilisation des mêmes dates ne créent pas de nouveaux essais indépendants.

## Faisabilité

Les hauts et bas M1 donnent {counts["large"]} jambes strictement supérieures à 16 000 au niveau 8 000, dont {counts["up"]} hausses et {counts["down"]} baisses. {counts["unconfirmed"]} extrêmes terminaux restent sans confirmation. Les retournements de 4 000, 16 000 et 3 ATR, ainsi que les variantes sur clôtures, décrivent les mêmes cours. Les additionner gonflerait les effectifs.

### Retard et potentiel sur les grandes jambes connues après coup

Le délai pivot_open part de l'ouverture de la minute extrême. Le cas confirmed attend une confirmation observable puis la première ouverture strictement ultérieure. H4 attend en plus une, deux ou trois bougies de même sens. Les retards sont en minutes ou en nombre de H4. Les entrées au-delà de l'extrême sont manquées. Les prix des mouvements et des entrées, le pourcentage et l'ATR figurent dans le catalogue et delay_cases.parquet.

{md(delays.loc[delays.source.isin(["pivot_open", "confirmed", "H4"]), ["source", "delay", "denominator", "enough", "missed", "unobservable", "before_stop_14d", "median_remaining"]])}

### Occasions depuis toutes les décisions

Une entrée a lieu à l'ouverture i+2 après clôture de i, avec une minute de latence. L'invalidation est une perte d'au moins 8 000 depuis l'entrée. La limite est de 14 jours. Les intervalles gagnants qui se recouvrent forment un épisode par transitivité et par sens. « all » regroupe l'historique continu. Chaque pli recalcule ses propres épisodes et coupe les trajectoires à sa fin. [Les {counts["directions"]} épisodes directionnels](episodes.csv) se réduisent à {counts["pooled"]} groupes temporels lorsque les deux sens sont réunis. Une autre convention, maximisant le nombre de [fenêtres gagnantes disjointes](disjoint.csv) en triant par résolution croissante, en retient {counts["disjoint"]}. Elle utilise le futur et peut fractionner une même tendance. L'indépendance statistique reste inconnue.

{md(primary[["year", "side", "entries", "unavailable", "target", "adverse", "expired", "ambiguous", "censored", "episodes", "episode_delay_p50"]])}

Le premier contact est résolu en priorité à l'ouverture connue. Les bornes intrabarres ne sont pas des intervalles de confiance. Incidence Aalen–Johansen sur des entrées espacées d'au moins 28 jours, sensibilité sur les cas résolus et intervalle de Wilson à 95 % sous indépendance. Les trous peuvent censurer sélectivement des trajectoires lentes.

{md(primary[["year", "side", "cohort", "at_risk", "aj_low", "aj_high", "aj_stop_low", "survival", "complete_rate", "wilson_low", "wilson_high"]])}

Les excursions jusqu'à la résolution incluent la barre terminale et peuvent surestimer l'excursion réalisable. Le recul suiveur part du meilleur prix. Les succès tardifs surviennent après une expiration à 14 jours et avant 28 jours.

{md(other[["side", "kit_checked", "late_14_to_28", "without_stop", "trail_low", "trail_high", "censored_gap", "censored_end", "mfe_p50", "mae_p50"]])}

### Durées des grandes jambes sur les hauts et bas

{md(counts["durations"])}

Les durées et les délais depuis la minute du pivot jusqu’au dépassement sont en minutes. Les colonnes donnent les quantiles 10 %, 50 % et 90 %.

## Détection hors apprentissage

Le consensus prédéfini réunit dix modèles. Les prédictions sont ajustées par sens sur le passé, avec une fenêtre distincte pour les seuils. Un score sans deux classes de calibration reste brut. Les règles discrètes n'ont pas de Brier. Les alertes M1 incluent les répétitions. Le rappel par épisode utilise la première alerte de bon sens encore gagnante. La précision et la courbe précision-rappel excluent les issues non résolues. « pr_auc_ap » est la précision moyenne non interpolée.

{md(stats.loc[stats.method.eq("consensus"), ["year", "seed", "side", "base", "alerts", "precision", "detected", "episodes", "episode_recall", "fp_week", "brier", "pr_auc_ap"]])}

{notes}

## Conservation à la sortie

Coût unique de 100 unités par aller-retour, simulation OHLC. « hit_rate » désigne un dépassement pendant la position. « net_rate » mesure un résultat liquidé strictement supérieur à 16 000 après coût. « retained » est la moyenne de la fraction nette du potentiel pour les entrées offrant plus de 16 000 jusqu'au stop ou au délai, pertes incluses. Le drawdown du bilan porte sur les positions clôturées. Le temps exposé inclut les périodes perdantes. L'abstention vaut zéro.

{md(folds[["year", "seed", "trades", "gross", "net", "net_per_day", "exposure", "max_drawdown", "hit_rate", "net_rate", "retained"]])}

### Témoins et méthodes sur les mêmes dates

Les valeurs de cette table correspondent à la première graine de chaque pli. Les dix règles reposent sur les indicateurs V1 et le moteur de liquidation commun V2. Le témoin v1_32 est une régression logistique réajustée sur la cible V2. La grille complète et les deux graines de recherche figurent dans [le livre des résultats](../../../artifacts/v2_16000/{profile}/portfolio/results.csv).

{md(common[["year", "seed", "name", "trades", "net_per_day", "exposure", "hit_rate", "net_rate", "random_net_day"]])}

### Sorties sur les mêmes entrées et décisions séquentielles

{md(econ.loc[econ.name.str.startswith(("fixed_", "portfolio_")), ["year", "seed", "name", "trades", "net_per_day", "break_even", "net_rate", "early_exits", "post_target"]])}

### Différence quotidienne face aux entrées aléatoires appariées

Les témoins conditionnent sur les directions et durées réalisées. Les écarts incluent les jours sans opération. Les blocs circulaires de 28 et 56 jours couvrent respectivement une et deux fois le plus long horizon. Les intervalles à 95 % sont ponctuels. Correction de Holm des tests unilatéraux calculables du profil, 20 000 tirages. Une série identiquement nulle ou trop courte reste sans test.

{md(ref[["year", "seed", "mean", "lo", "hi", "p", "holm"]])}

Sur {tests.holm.notna().sum()} tests calculables, {len(sign)} passent Holm à 5 %. Les graines et méthodes partagent le même historique. Une différence d'exposition, une sortie sur entrée imposée ou une différence face au hasard ne suffit pas à conclure à un gain net reproductible. Aucune rentabilité confirmée. Les coûts et la cotation restent hypothétiques. Une période inédite attestée est nécessaire. L'IRL humain reste non évaluable faute de démonstrations aveugles. Les exemples numérotés sont des tests synthétiques.

[Catalogue et tableaux interactifs](index.html) · [Familles de motifs](../../../artifacts/v2_16000/{profile}/families/index.html) · [Voisins tabulaires](../../../artifacts/v2_16000/tab_tests/{profile}/index.html) · [Méthode et reproduction](../../../docs/v2_16000/README.md)
"""


def render(root, profile, dest):
    root, dest = Path(root), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    p = plan()[profile]
    cat = root / "catalogue"
    legs = pd.read_parquet(cat / "catalogue.parquet")
    delays = pd.read_csv(cat / "delays.csv").query("year==0 and side==0")
    ev = root / "evaluation"
    inc, stats, tests, other = [
        pd.read_csv(ev / f"{s}.csv") for s in ("incidence", "classification", "paired", "sensitivity")
    ]
    econ = pd.read_csv(root / "portfolio/results.csv")
    counts = json.loads((cat / "summary.json").read_text())["primary"]
    counts.update(overlap(root, dest))
    large = legs.loc[legs.large & legs["mode"].eq("hl") & legs.level.eq("8000")]
    durations = large.groupby("side")[["duration", "cross_delay"]].quantile([0.1, 0.5, 0.9]).unstack()
    durations.columns = [f"{col}_p{round(q * 100)}" for col, q in durations.columns]
    counts["durations"] = durations.reset_index()
    fallbacks = []
    support = []
    alerts = []
    trades = []
    scans = []
    edges = np.load(root / "native/H4_edges.npy")
    prices = np.load(root / "native/H4_ohlc.npy")
    for year in p["folds"]:
        for seed in p["seeds"]:
            folder = Path(str(year)) / str(seed)
            data = root / "scores" / folder
            calibration = json.loads((data / "calibration.json").read_text())
            for side in ("down", "up"):
                bad = sum("fallback" in v[side] for v in calibration.values())
                if seed == p["seeds"][0]:
                    size = calibration["logit"][side]
                    direction = "hausse" if side == "up" else "baisse"
                    support.append(f"{year} {direction} {size['positives']}/{size['n']}")
                if bad:
                    fallbacks.append(
                        f"{year} · {seed} · {side} · {bad} scores sans calibration utilisable"
                    )
            if seed != p["seeds"][0]:
                continue
            df = pd.read_parquet(data / "decisions.parquet")
            times = df.decision_time.to_numpy()
            for side in (-1, 1):
                a = times[df.signal.to_numpy() == side]
                if len(a):
                    alerts.append(pd.DataFrame({"time": a, "side": side}))
            i = np.searchsorted(times, edges[1:], side="right") - 1
            i = i[(i >= 0) & (edges[1:] <= times[-1] + 60)]
            scans.append(
                df.iloc[i][["decision_time", "signal", "up", "down", "threshold_up", "threshold_down"]]
            )
            tr = pd.read_parquet(root / "portfolio" / folder / "trades.parquet")
            trades.append(
                tr.loc[
                    tr.name.eq("consensus"),
                    [
                        "decision_time",
                        "side",
                        "fill_time",
                        "entry_price",
                        "exit_time",
                        "exit_price",
                        "reason",
                        "net",
                        "first_target",
                        "remaining",
                    ],
                ]
            )
    legs["alert"] = -1
    for side in (-1, 1):
        if not alerts:
            break
        a = pd.concat(alerts)
        t = np.sort(a.loc[a.side.eq(side), "time"].to_numpy())
        idx = np.searchsorted(t, legs.start_time.to_numpy())
        val = np.r_[t, 2**40][idx]
        legs.loc[legs.side.eq(side), "alert"] = np.where(val <= legs.end_time + 60, val, -1)[
            legs.side.eq(side)
        ]
    notes = (
        " · ".join(fallbacks)
        or "Les deux classes de calibration sont présentes pour les modèles ajustés."
    )
    notes += (
        " Succès par bloc de calibration, toutes graines confondues sur les mêmes observations — "
        + ", ".join(support)
        + ". Les effectifs très faibles rendent les probabilités instables."
    )
    summary = summarise(profile, p, delays, inc, econ, stats, tests, other, notes, counts)
    counts.pop("durations")
    payload = {
        "profile": profile,
        "config": p,
        "counts": counts,
        "caveat": notes,
        "series": json.loads(pd.DataFrame(prices).to_json(orient="values", double_precision=2)),
        "edges": edges[1:].tolist(),
        "legs": records(
            legs[
                [
                    "movement_id",
                    "parent_id",
                    "start_time",
                    "end_time",
                    "start_price",
                    "end_price",
                    "side",
                    "year",
                    "mode",
                    "level",
                    "amplitude",
                    "large",
                    "confirm_time",
                    "end_confirm_time",
                    "cross_time",
                    "alert",
                    "percent",
                    "in_atr",
                    "gap_end",
                ]
            ]
        ),
        "trades": records(pd.concat(trades)),
        "scans": records(pd.concat(scans)),
        "economics": records(econ),
        "stats": records(stats),
        "tests": records(tests.query("block==28 and reference=='random'")),
        "delays": records(delays),
        "risk": records(inc),
    }
    page = (
        Path(__file__)
        .with_name("page.html")
        .read_text()
        .replace("@PROFILE@", profile)
        .replace(
            "@DATA@", json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
        )
    )
    atomic(dest / "SYNTHESE.md", lambda f: f.write_text(summary))
    atomic(dest / "index.html", lambda f: f.write_text(page))
