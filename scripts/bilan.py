"""Consolide les sorties locales, sans effectuer d'ajustement ni ouvrir Data."""

import html
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import save, sha
from vol25.validation import holm

OUT = Path("reports/annuel-v1")
ANNUAL = Path("artifacts/annuel-v1")
SHORT = Path("reports/recherche-v2")


def read(p):
    return json.loads(p.read_text())


def validate(data, n, k):
    if len(data) != n * 4 or data.duplicated(["name", "year", "seed"]).any():
        raise ValueError("Tableau incomplet ou dupliqué")
    expected = {(year, s) for year in (2023, 2024) for s in (42, 137)}
    if set(zip(data.year, data.seed, strict=True)) != expected or data.name.nunique() != n:
        raise ValueError("Grille incohérente")
    if data.logloss.notna().sum() != 4 * k:
        raise ValueError("Métriques de prévision incomplètes")
    for cost, key in [(0.1, "net"), (0.2, "stress_net")]:
        np.testing.assert_allclose(data[key], data.gross - cost * data.trades, atol=1e-8)
    np.testing.assert_allclose(data.p_holm, holm(data.p), atol=1e-12)


def family(name):
    if name.startswith("rl_"):
        return "Politiques"
    if name.startswith("rule_"):
        return "Chandeliers"
    if name.startswith("entry_") or name in {"delayed", "ratio_10", "upper_bound"}:
        return "Exécution"
    if "_no_" in name:
        return "Ablation"
    groups = {
        "Références": "frequency logit xgboost lightgbm forest",
        "Séquences": "cnn tcn gru lstm transformer patchtst tft mamba",
        "Fusion": "branches cross concat weighted",
        "Combinaison": "mean weighted_mean vote stacking",
        "Représentations": "ae vae ts2vec siamese triplet",
        "Voisinage et groupes": "knn kmeans gmm hdbscan",
        "Images": "convlstm yolo resnet efficientnet vit",
        "Jetons": "bert gpt llama",
        "Graphe et génération": "gnn gan gan_real_only",
    }
    return next(k for k, items in groups.items() if name in items.split())


def num(val, places=2):
    if pd.isna(val):
        return "—"
    return f"{val:,.{places}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def registry(short, ext, annual, rl):
    a = annual.groupby(["name", "year"]).net.mean()
    e = ext.groupby(["name", "year"]).net.mean()
    r = rl.groupby("model").net.mean()
    lines = [
        "# Registre des méthodes exécutées",
        "",
        "Lecture complémentaire de la [matrice](COUVERTURE.md). Chaque ligne du parcours de cinq jours réunit deux périodes et deux graines. Les autres colonnes sont les **nets moyens par graine en ATR** sur la période indiquée au coût de 0,1 ATR par transaction. Une répétition par graine ne crée pas une nouvelle observation du marché. Un tiret indique une comparaison absente. Un zéro avec zéro transaction est une abstention.",
        "",
        "La colonne rapide indique la présence dans le parcours CPU de juillet 2022. Les vingt retraits supplémentaires sont des réentraînements du parcours de recherche. Les lignes de politiques n’ont qu’une année de comparaison longue, 2024, après apprentissage en 2023. Leurs prévisions logistiques d’entrée sont mises à jour chronologiquement, tandis que les autres méthodes annuelles conservent les poids de janvier.",
        "",
        "Les trajectoires de janvier et l’extension de 90 jours sont incluses dans les années complètes. Leurs résultats ne s’additionnent pas. Les variantes d’entrée sont conditionnées par le consensus. Le témoin de durée identique est attaché à chaque simulation. Les 41 configurations de la [référence progressive](LONG.md) figurent séparément dans [les 164 bilans](../reports/recherche-v2/long_results.csv).",
        "",
        "| Groupe | Identifiant | Rapide | Bilans 5 j | 90 j 2023 | 90 j 2024 | 2023 | 2024 |",
        "|---|---|:---:|---:|---:|---:|---:|---:|",
    ]
    smoke = set(pd.read_csv("reports/smoke-cpu/results.csv").name)
    if len(short) != 344 or set(short.name) != set(annual.name) | {"rl_" + m for m in r.index}:
        raise ValueError("Registre incomplet")
    for name, part in short.groupby("name", sort=False):
        v = [e.get((name, y)) for y in (2023, 2024)] + [a.get((name, y)) for y in (2023, 2024)]
        if name.startswith("rl_"):
            v[-1] = r[name[3:]]
        lines.append(
            "| "
            + " | ".join(
                [
                    family(name),
                    f"`{name}`",
                    "oui" if name in smoke else "—",
                    str(len(part)),
                    *map(num, v),
                ]
            )
            + " |"
        )
    Path("docs/REGISTRE.md").write_text("\n".join(lines) + "\n")


def evidence(df, ext):
    paired = df.groupby(["name", "seed"])
    good = df.p_holm < 0.05
    first = ext.groupby(["name", "seed"]).net.min()
    good90 = first[first > 0].index
    n_robust = (paired.net.min() > 0).sum()
    models = df.dropna(subset=["logloss"])
    losses = models.groupby("name").logloss.mean()
    rates = models.groupby("year")[["n", "resolu", "episodes_bas", "episodes_haut"]].first()
    claimed = (paired.stress_net.min() > 0).sum()
    if n_robust or claimed or (df.net[good] > 0).any() or (models.loss_mean > 1e-12).any():
        raise ValueError("Résultats modifiés. Revoir l’interprétation avant publication.")
    shifts = pd.read_csv("artifacts/temoin_sorties/sensitivity.csv")
    detail = df.loc[good, ["year", "seed", "name", "net"]].merge(
        shifts,
        on=["year", "seed", "name"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_original"),
    )
    np.testing.assert_allclose(detail.net, detail.net_original, atol=1e-8)
    count = (detail.shifted_gap < 0).sum()
    if (
        good.sum() != 11
        or len(shifts) != 24
        or len(good90) != 2
        or (ext.groupby(["name", "seed"]).stress_net.min() > 0).any()
    ):
        raise ValueError("Contrôle de sensibilité différent. Réviser le texte.")
    risk = pd.read_csv("artifacts/risque_annuel/results.csv")
    resolved = risk[risk.scope == "resolved"]
    if len(resolved) != 40 or (resolved.mse <= resolved.mse_constant).any():
        raise ValueError("Revoir le compte rendu des risques")
    totals = {sign: 0 for sign in (-1, 1)}
    for year in (2023, 2024):
        for seed in (42, 137):
            frame = pd.read_parquet(
                ANNUAL / str(year) / str(seed) / "signals.parquet", columns=["stacking"]
            )
            for sign in totals:
                totals[sign] += int((frame.stacking == sign).sum())
    items = [
        f"Sur {len(paired)} combinaisons de scénario et de graine, aucune ne dégage un gain net positif en 2023 et en 2024 au coût de 0,1 ATR par transaction. Parmi les {len(df)} bilans annuels, {int((df.net > 0).sum())} sont positifs et {int((df.trades == 0).sum())} correspondent à une abstention complète.",
        f"Sur {num(rates.n.sum(), 0)} décisions chronologiques par méthode et par graine, la prévision fondée sur les fréquences historiques donne une perte logarithmique moyenne de {num(losses.frequency, 5)}. La régression logistique obtient {num(losses.logit, 5)} et le consensus empilé {num(losses.stacking, 5)}. Une perte faible est préférable. Aucune méthode ne réduit la perte quotidienne moyenne par rapport à cette référence.",
        f"{good.sum()} bilans dépassent significativement la moyenne des calendriers aléatoires au seuil de 5 % après correction de Holm. Les {good.sum()} restent déficitaires. Huit correspondent aux deux règles déterministes de rejet et de retour à la moyenne, répétées avec deux graines de randomisation par année. Les résultats ne démontrent aucun avantage économique robuste.",
        f"Le consensus empilé émet {num(totals[1], 0)} alertes de hausse contre {num(totals[-1], 0)} de baisse sur les deux années et les deux graines. Les alertes successives peuvent se rapporter au même épisode. Sur les décisions résolues, les estimations de risque ont une erreur quadratique moyenne supérieure à celle de la moyenne d’apprentissage dans les quarante comparaisons. La dispersion des arbres ne suffit pas à construire un intervalle de prévision fiable.",
        f"Un second contrôle déplace les signaux de journées entières et conserve les barrières de sortie. Parmi les {good.sum()} écarts significatifs du test initial, {count} changent alors de signe. Ces 768 simulations modifient aussi la fréquence et l’exposition. Le contrôle a été choisi après lecture des résultats.",
        f"Sur 90 jours, {' et '.join(name + ' (graine ' + str(seed) + ')' for name, seed in good90)} ont donné un gain net positif sur les deux périodes au coût de base. Ces résultats disparaissent au coût doublé et sur les années entières. Le retrait H4 de l’attention croisée, graine 42 en 2023, dépasse son témoin sur 90 jours avec p ajustée {num(ext.p_holm.min(), 4)} et une borne simultanée négative.",
        f"Avec une cible de dix ATR et un stop d’un ATR, le rapport entre gains et pertes moyens après coûts ne vaut que {num(df.loc[df.name == 'ratio_10', 'realized_ratio'].mean())} sur les quatre simulations. Les sorties à échéance et les coûts font partie du résultat.",
        "Le calendrier de janvier utilise 45 jours de construction et cinq jours de calibration, avec purge de 241 minutes. Les poids et seuils restent ensuite figés pour l’année. L’extension annuelle a été décidée après examen des blocs courts. Les deux études réutilisent les mêmes dates et restent exploratoires. Les périodes de 2025 et suivantes sont exclues.",
        "Les 32 calendriers aléatoires conservent le nombre, le sens, la taille et la durée réalisée de chaque opération. Ils liquident à la clôture après cette durée. Leurs écarts mesurent conjointement les entrées et sorties. Le bootstrap circulaire utilise 50 000 tirages de blocs de sept jours, Holm sur 312 bilans économiques et séparément sur 244 différences de perte quotidienne. Les intervalles ordinaires sont marginaux. Les bornes simultanées utilisent Bonferroni.",
        "Chaque groupe de succès est compté une fois par sens pour le rappel. Le minimum théorique de 385 épisodes par sens est atteint chaque année, sans garantie d’indépendance. La précision à budget fixé classe rétrospectivement sept scores par jour et par sens. Les égalités suivent l’ordre des heures. Une cible non résolue ne reçoit aucun remplacement. Le classement sur 90 jours retient 630 scores sur le bloc entier. Seuls les seuils établis avant le bloc déclenchent les ordres simulés.",
        "Les prix sont des barres M1. Le remplissage utilise la première ouverture strictement postérieure à la décision. Le scénario de stress retranche 0,2 ATR par transaction sans changer les exécutions. Faute de contrat et de ticks vérifiés, ces sommes ne représentent aucune devise. Une moyenne de graines ne constitue pas un portefeuille.",
    ]
    return items, rates


def chart_data():
    equity = {}
    for year in (2023, 2024):
        for seed in (42, 137):
            path = ANNUAL / str(year) / str(seed)
            meta = read(path / "index.json")
            trade = pd.read_parquet(path / "trades.parquet", columns=["source", "exit_time", "net"])
            delta = np.load(path / "paired_daily.npy")
            for i, name in enumerate(meta["scenarios"]):
                tr = trade[trade.source == name]
                daily = np.bincount(
                    (tr.exit_time.to_numpy() - 1 - meta["start"]) // 86400,
                    weights=tr.net,
                    minlength=meta["days"],
                )
                if len(daily) != meta["days"]:
                    raise ValueError("Liquidation hors année")
                entry = np.stack([daily, daily - delta[i]]).cumsum(1)
                equity[f"{name}_{year}_{seed}"] = np.round(entry, 4).tolist()
    return equity


def build():
    source = ANNUAL / "results.csv"
    extension = Path("artifacts/extension-90-v1/results.csv")
    df = pd.read_csv(source)
    ext = pd.read_csv(extension)
    validate(df, 78, 61)
    validate(ext, 61, 61)
    OUT.mkdir(parents=True, exist_ok=True)
    for source_file, target in ((source, "results.csv"), (extension, "90-jours.csv")):
        shutil.copyfile(source_file, OUT / target)
    shutil.copyfile("artifacts/risque_annuel/results.csv", OUT / "risque.csv")
    shutil.copyfile("artifacts/temoin_sorties/sensitivity.csv", OUT / "sorties.csv")
    registry(
        pd.read_csv(SHORT / "results.csv"), ext, df, pd.read_csv("artifacts/rl_recheck/results.csv")
    )
    texts, rates = evidence(df, ext)
    line = [
        "# Poids de janvier maintenus un an",
        *texts,
        "| Année | Décisions | Résolues | Épisodes de baisse | Épisodes de hausse |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            "| " + " | ".join([str(y), *[num(v, 0) for v in row]]) + " |" for y, row in rates.iterrows()
        ),
        "[Tableau interactif](index.html) · [Bilans annuels](results.csv) · [Comparaison sur 90 jours](90-jours.csv) · [Registre](../../docs/REGISTRE.md)",
    ]
    (OUT / "SYNTHESE.md").write_text("\n\n".join(line) + "\n")
    fields = [
        "name",
        "year",
        "seed",
        "net",
        "trades",
        "stress_net",
        "gross",
        "net_per_day",
        "expectancy",
        "random_net_day",
        "mean",
        "lower_simultaneous",
        "p_holm",
        "exposure",
        "max_drawdown",
        "logloss",
        "pr_auc_bas",
        "pr_auc_haut",
        "precision_budget_bas",
        "precision_budget_haut",
        "brier",
        "alertes",
    ]
    content = df[fields].sort_values(["name", "year", "seed"]).copy()
    content["group"] = content.name.map(family)
    page = Path("scripts/bilan.html").read_text()
    for marker, value in {
        "DATA": content.to_json(orient="records", double_precision=12),
        "EQUITY": json.dumps(chart_data(), separators=(",", ":")),
        "TEXT": "".join(f"<p>{html.escape(t)}</p>" for t in texts[:3]),
        "NOTES": "".join(f"<p>{html.escape(t)}</p>" for t in texts[3:]),
        "GROUPS": "".join(f"<option>{html.escape(t)}</option>" for t in sorted(content.group.unique())),
    }.items():
        page = page.replace("@@" + marker + "@@", value)
    (OUT / "index.html").write_text(page)
    proofs = [
        source,
        extension,
        SHORT / "results.csv",
        ANNUAL / "summary.json",
        Path("docs/ANNUEL.json"),
        Path("docs/EXTENSION.json"),
        Path("scripts/bilan.py"),
        Path("scripts/bilan.html"),
        Path("artifacts/rl_recheck/results.csv"),
        Path("reports/smoke-cpu/results.csv"),
        Path("artifacts/temoin_sorties/sensitivity.csv"),
        Path("artifacts/risque_annuel/results.csv"),
        OUT / "risque.csv",
        OUT / "sorties.csv",
        Path("docs/REGISTRE.md"),
        OUT / "SYNTHESE.md",
        OUT / "index.html",
        OUT / "90-jours.csv",
        OUT / "results.csv",
        *ANNUAL.glob("*/*/complete.json"),
    ]
    save(OUT / "provenance.json", {str(p): sha(p) for p in proofs})
    print(OUT / "index.html")


if __name__ == "__main__":
    build()
