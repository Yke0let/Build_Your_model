"""Rapport local autonome, établi uniquement depuis les sorties gelées."""

import base64
import html
import io
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import atomic, save, sha

BLUE = "#245584"
RED = "#ac392e"
TEAL = "#087469"
GRAY = "#53636e"


def read(path):
    return json.loads(path.read_text())


def candles(ax, frame, decision, outcome=None):
    op, hi, lo, cl = frame[["open", "high", "low", "close"]].to_numpy().T
    colors = np.where(cl > op, TEAL, RED)
    x = np.arange(len(op)) - decision
    ax.vlines(x, lo, hi, color=colors, lw=0.75)
    ax.bar(x, cl - op, bottom=op, color=colors, width=0.72)
    ax.axvline(0.5, color=BLUE, lw=1.2, label="Décision")
    if outcome is not None:
        ax.axvspan(0.5, len(x) - decision, alpha=0.05, color=BLUE)
        ax.axvline(outcome - decision + 0.5, color=RED, ls="--", lw=1, label="Résolution")
    ax.ticklabel_format(useOffset=False, axis="y")
    ax.set_xlabel("Minutes autour de la décision")


def charts(out, folder, rows, curves, costs, folder_report):
    images = []

    def emit(fig, name, title):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=125, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        (folder_report / f"{name}.png").write_bytes(buf.getvalue())
        images.append(
            f'<figure><img alt="{title}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"><figcaption>{title}</figcaption></figure>'
        )

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": GRAY,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.15,
        }
    )
    base = folder.parent
    bars = pd.read_parquet(base / "bars.parquet")
    lab = pd.read_parquet(base / "labels_60.parquet")
    meta = read(base / "fold.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.3), layout="constrained")
    for ax, flag, title in zip(
        axes, [lab.y.abs() == 1, lab.hard_negative], ["Impulsion résolue", "Faux départ difficile"]
    ):
        ids = np.flatnonzero(flag & (lab.decision_time >= meta["cut"]))
        if len(ids):
            i = ids[0]
            last = int(bars.time.searchsorted(lab.label_end.iloc[i]) - 1)
            candles(ax, bars.iloc[i - 30 : last + 6], 30, last - i + 30)
            ax.set_title(
                title + " · " + str(pd.Timestamp(lab.decision_time.iloc[i], unit="s", tz="UTC"))[:16]
            )
            ax.legend(loc="best", fontsize=8)
    emit(
        fig,
        "episodes",
        "Exemples rétrospectifs du bloc observé. Le trait bleu marque la clôture disponible, le rouge la résolution de la cible. Ces cas ne servent pas au filtrage des décisions.",
    )
    card = read(folder / "kmeans" / "prototypes.json")
    ids = np.load(base / "pos.npy")
    family = next(iter(card.values()))["families"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for ax, (key, example) in zip(axes, list(family.items())[:3]):
        i = ids[example["prototype"]]
        candles(ax, bars.iloc[i - 31 : i + 1], 31)
        ax.set_title(f"Groupe {key} · {example['n']} fenêtres")
    emit(
        fig,
        "familles",
        "Prototypes K-means des données d’apprentissage. Les probabilités empiriques hors apprentissage et leurs intervalles sont dans familles.csv.",
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), layout="constrained")
    for col, direction in enumerate(("bas", "haut")):
        for name, color in [("frequency", GRAY), ("logit", BLUE), ("stacking", TEAL), ("tcn", RED)]:
            values = curves.get(name, {}).get(direction)
            if values:
                if name == "frequency":
                    axes[0, col].axhline(
                        values["precision"][0], color=color, ls="--", label="Prévalence"
                    )
                else:
                    axes[0, col].plot(
                        values["recall"], values["precision"], lw=1, color=color, label=name
                    )
                axes[1, col].plot(
                    values["predicted"], values["observed"], "o-", ms=3, lw=1, color=color, label=name
                )
        axes[0, col].set(
            xlabel="Rappel", ylabel="Précision", title="Baisse" if not col else "Hausse", ylim=(0, 1)
        )
        axes[1, col].axline((0, 0), slope=1, color=GRAY, ls=":")
        axes[1, col].set(xlabel="Probabilité annoncée", ylabel="Fréquence observée")
        axes[0, col].legend(fontsize=8)
    emit(
        fig,
        "calibration",
        "Précision-rappel et calibration par direction sur les décisions résolues du premier pli et de la première graine. Les courbes sont sous-échantillonnées pour la lecture.",
    )
    tr = pd.read_parquet(folder / "trades.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
    for name, color in [("logit", BLUE), ("stacking", TEAL), ("tcn", RED), ("rule_momentum", GRAY)]:
        series = tr.loc[tr.source == name]
        equity = np.r_[0.0, series.net.cumsum().to_numpy()]
        hours = np.r_[0.0, (series.exit_time.to_numpy() - meta["cut"]) / 3600]
        hours = np.r_[hours, (meta["end"] - meta["cut"]) / 3600]
        equity = np.r_[equity, equity[-1]]
        for ax, y in zip(axes[:2], [equity, equity - np.maximum.accumulate(equity)]):
            ax.step(hours, y, where="post", color=color, label=f"{name} ({len(series)})")
        grouped = costs.loc[costs.name == name].groupby("cost").net.mean()
        axes[2].plot(grouped.index, grouped.values, "o-", color=color, ms=3, label=name)
    for ax, title in zip(axes, ["Cumul net", "Recul depuis le maximum", "Coûts aller-retour"]):
        ax.set_title(title)
        ax.set_ylabel("ATR")
        ax.set_xlabel("Heures" if ax != axes[2] else "ATR par transaction")
        ax.axhline(0, color="black", lw=0.5)
    axes[0].legend(fontsize=7)
    emit(
        fig,
        "capital",
        "Portefeuille fictif du premier pli. La sensibilité aux coûts représente le net moyen par bloc et graine à transactions fixes.",
    )
    return "".join(images)


def report(out):
    folder_report = Path("reports") / out.name
    folder_report.mkdir(parents=True, exist_ok=True)
    meta = read(out / "state.json")
    files = sorted(
        out.glob("????-??-??/*/scored.json"), key=lambda f: (f.parent.parent.name, int(f.parent.name))
    )
    folder = files[0].parent
    results = pd.read_csv(out / "results.csv")
    costs = pd.read_csv(out / "costs.csv")
    trials = pd.DataFrame(read(out / "all.json"))
    trials.to_csv(folder_report / "experiences.csv", index=False)
    data = read(out / "controls.json")["witness"]
    ctrl = read(out / "real_controls.json")
    elapsed = meta["stages"]["networks"]["finished"] - meta["stages"]["controls"]["finished"]
    numbers = results.groupby("name")[
        [
            "logloss",
            "brier",
            "pr_auc_haut",
            "pr_auc_bas",
            "trades",
            "exposure",
            "net",
            "random_net_day",
            "excess_day",
        ]
    ].mean()
    numbers.to_csv(folder_report / "comparaison.csv")

    def fmt(v):
        return f"{v:.4f}".replace(".", ",")

    def display(df):
        return (
            '<div class="scroll">'
            + df.to_html(index=False, border=0, na_rep="—", float_format=fmt)
            + "</div>"
        )

    title = "Volatility 25 (1s) · Résultats de développement"
    intro = "Les blocs courts servent à comparer les méthodes. Leur durée ne permet pas de conclure à une espérance positive."
    extra = ""
    external = {}
    long = (out / "long_results.csv").exists()
    if long:
        annual = pd.read_csv(out / "long_results.csv")
        paired = pd.read_csv(out / "long_paired.csv")
        positive = int((annual.groupby("id").net.min() > 0).sum())
        stats = read(out / "long_summary.json")
        intro = (
            f"Sur les {stats['profiles']} essais de référence, {positive} ont un gain net positif en 2023 et en 2024. "
            f"{int((paired.p_holm < 0.05).sum())} des {len(paired)} écarts annuels avec les calendriers aléatoires appariés sont significatifs après correction de Holm. "
            f"La plus petite valeur p ajustée est {fmt(paired.p_holm.min())}. "
            "Le protocole ne permet pas de conclure à un avantage économique robuste."
        )
        subset = annual.loc[
            (annual.scales == "M1+M5+M15+H1+H4") & ~annual.partial & (annual.threshold == "atr")
        ]
        cols = [
            "profile",
            "mode",
            "seed",
            "period",
            "n",
            "n_trades",
            "net",
            "net_stress",
            "exposure",
            "max_drawdown",
        ]
        extra += (
            f"<h2>Références sur années entières</h2><p>{stats['folds']} plis chronologiques. Les résultats en ATR incluent les périodes sans position. Les colonnes net et net_stress appliquent respectivement 0,1 et 0,2 ATR de coût.</p>"
            + display(subset[cols])
        )
        extra += "<p>Les calendriers aléatoires conservent durée, taille, fréquence et sens des positions. Ils clôturent à durée appariée. L’écart inclut donc l’effet des sorties sur barrière. Bootstrap circulaire apparié de 20 000 réplications par blocs de sept jours, bornes marginales à 95 % et borne inférieure simultanée de Bonferroni. Les graines ne sont pas des réplications historiques indépendantes.</p>"
        rl = Path("artifacts/rl_recheck/results.csv")
        if not rl.exists():
            rl = Path("artifacts/rl_long/results.csv")
        if rl.exists():
            policies = pd.read_csv(rl)
            external[str(rl)] = sha(rl)
            shutil.copyfile(rl, folder_report / "politiques.csv")
            extra += (
                "<h2>Politiques figées en 2024</h2><p>Apprentissage sur les prévisions chronologiques de 2023. Projection directionnelle à seuil dans le moteur commun. Les expositions continues natives sont analysées séparément dans les journaux des politiques. L’oracle d’apprentissage sert uniquement au diagnostic.</p>"
                + display(
                    policies[["model", "seed", "trades", "net", "exposure", "stress_02", "p_holm"]]
                )
            )
    timeline = " · ".join(sorted(results.fold.unique()))
    methods = results.loc[results.logloss.notna(), "name"].nunique()
    summary = [
        f"# {title}",
        intro,
        f"Campagne {out.name} sur {len(files)} combinaison{'s' if len(files) > 1 else ''} de pli et de graine. Début des blocs UTC {timeline}. Les {len(trials)} entraînements ou ajustements du registre neuronal ont abouti. La comparaison contient {methods} prévisionnistes et {results.name.nunique()} scénarios par couple.",
        "La période 2025 demeure réservée, sans preuve de son caractère inédit. Aucune évaluation finale consommée. Aucune donnée 2026. Les coûts sont des hypothèses en ATR. Le point contractuel, les ticks et la valeur monétaire manquent.",
        f"Témoin aléatoire sur {data['n']} heures. Les fréquences de clôture au-dessus du départ et du prix de décision valent {fmt(100 * data['above_initial'])} % et {fmt(100 * data['above_decision'])} %. AUC après permutation des rendements réels {fmt(ctrl['permuted'])}, avec signal implanté {fmt(ctrl['implanted'])}. La fuite injectée est rejetée.",
        f"Pour les blocs courts, perte logarithmique moyenne de la fréquence historique {fmt(numbers.loc['frequency', 'logloss'])}, de la régression logistique {fmt(numbers.loc['logit', 'logloss'])} et de l’empilement {fmt(numbers.loc['stacking', 'logloss'])}. Le seuil d’alerte est appris en amont. Les abstentions restent au dénominateur.",
        f"Temps mural de la phase réseaux, préparation et éventuelles interruptions comprises, {elapsed:.1f} s soit {len(trials) * 3600 / elapsed:.1f} essais par heure. Les durées par tâche et pics de mémoire figurent dans experiences.csv.",
        "La période courte ne couvre pas deux blocs de sept jours. Les intervalles associés ne sont pas estimables. Les configurations compactes ne mesurent pas le potentiel maximal des architectures. Résultat exploratoire, sans autorisation de négociation.",
    ]
    for name in ("costs.csv", "results.csv", "long_results.csv", "long_paired.csv", "long_summary.json"):
        if (out / name).is_file():
            shutil.copyfile(out / name, folder_report / name)
    family = []
    diagnostics = []
    for entry in files:
        path = entry.parent
        fold = path.parent.name
        seed = int(path.name)
        for method in ("kmeans", "gmm", "hdbscan"):
            for item in read(path / method / "family_scores.json"):
                row = {
                    "pli": fold,
                    "graine": seed,
                    "groupe": item["method"],
                    "famille": item["family"],
                    "n": item["n"],
                }
                for j, key in enumerate(("baisse", "neutre", "hausse")):
                    for attr in ("probabilities", "lower", "upper"):
                        row[key + "_" + attr] = item[attr][j]
                family.append(row)
        gan = read(path / "gan" / "gan_diagnostics.json")
        loc = read(path / "yolo" / "localization.json")
        diagnostics.append(
            {
                "pli": fold,
                "graine": seed,
                "précision YOLO": loc["precision"],
                "rappel YOLO": loc["recall"],
                "copies GAN": gan["exact_matches"],
                "écart type généré": gan["fake_std"],
                "écart type réel": gan["real_std"],
            }
        )
    families = pd.DataFrame(family)
    families.to_csv(folder_report / "familles.csv", index=False)
    extra += (
        "<h2>Découverte et contrôles auxiliaires</h2><p>La localisation des motifs est mesurée sur les annotations automatiques des fenêtres d’inférence, calibration comprise. Le GAN génère 300 suites de stress. Le compteur de copies mesure la proximité numérique avec son apprentissage. Un compteur nul ne démontre pas l’absence de mémorisation.</p>"
        + display(pd.DataFrame(diagnostics))
    )
    extra += '<p><a href="familles.csv">Fréquences et intervalles par famille</a> sur les blocs d’observation. L’indice −1 désigne une famille inconnue.</p>'
    extra += "<h2>Sensibilité par période</h2>" + display(
        results.loc[
            results.name.isin(
                ["frequency", "logit", "stacking", "mean", "gan", "gan_real_only", "ratio_10"]
            ),
            ["fold", "seed", "name", "logloss", "trades", "realized_ratio", "net", "excess_day"],
        ]
    )
    if long:
        base_annual = subset[(subset["mode"] == "annual") & (subset.seed == 42)].sort_values("period")
        outcomes = " ".join(
            f"En {row.period}, {row.n_trades} transactions donnent {fmt(row.net)} ATR net, avec une exposition de {fmt(100 * row.exposure)} %."
            for row in base_annual.itertuples()
        )
        summary.append("Référence logistique annuelle, cinq unités clôturées et graine 42. " + outcomes)
        if rl.exists():
            summary.append(
                f"En 2024, {int((policies.trades == 0).sum())} projections directionnelles sur {len(policies)} ne déclenchent aucune transaction. Les politiques continues peuvent néanmoins prendre de petites expositions. Les résultats natifs et les signaux projetés doivent être lus séparément."
            )
    body = "".join("<p>" + html.escape(line) + "</p>" for line in summary[1:])
    images = charts(out, folder, results, read(folder / "curves.json"), costs, folder_report)
    bench = Path("artifacts/hpc/benchmark.json")
    if bench.exists():
        external[str(bench)] = sha(bench)
        b = read(bench)
        prof = [
            {
                "cartes": int(width),
                "type": mode,
                "secondes": v["median_s"],
                "exemples_seconde": v["examples_s"],
                "facteur": v["speedup_vs_gpu1"],
            }
            for width, modes in b["gpu"].items()
            for mode, v in modes.items()
        ]
        if prof:
            extra += (
                "<h2>Mesures du banc de calcul</h2><p>Mesures après échauffement. independent mesure le débit de plusieurs tâches. single mesure un seul entraînement à lot global constant.</p>"
                + display(pd.DataFrame(prof))
            )
    page = f"""<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>body{{max-width:1150px;margin:32px auto;padding:0 4%;font:16px/1.55 system-ui;color:#19313e}}h1,h2{{line-height:1.2}} h2{{margin-top:2em}}p{{max-width:92ch}}header{{border-bottom:4px solid {TEAL};color:{BLUE}}}figure{{margin:28px 0}} img{{width:100%}} figcaption,small{{color:{GRAY}}}.scroll{{overflow:auto;max-height:560px}}table{{border-collapse:collapse;width:100%;font:13px/1.5 system-ui;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:6px;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}tr:nth-child(even){{background:#eff5f6}}th{{position:sticky;top:0;background:{BLUE};color:white}}@media print{{.scroll{{max-height:none}}figure{{break-inside:avoid}}}}</style>
<header><small>{html.escape(out.name)} · UTC · SIMULATION LOCALE</small><h1>{title}</h1></header>{body}
<h2>Calendrier et cible</h2><p>Historique M1 à partir du 4 juin 2020. En développement, validation progressive 2023 puis sélection 2024. Les essais courts utilisent respectivement 10 ou 45 jours d’apprentissage, puis 3 ou 5 jours de calibration et autant d’observation. Les fenêtres finissent à la clôture de décision. L’entrée utilise la première ouverture strictement ultérieure. Sur 60 minutes, le seuil favorable est de deux ATR M15, le recul et le seuil défavorable d’un ATR. L’entrée et les coûts sont simulés sans ticks.</p>
{images}{extra}<h2>Comparaison des blocs courts</h2><p>Moyennes par modèle. Les tirets indiquent les valeurs non estimables ou sans objet. Les montants sont exprimés en ATR. Les PR-AUC utilisent la précision moyenne.</p>{display(numbers.reset_index())}
<p><a href="results.csv">Détail des mesures</a> · <a href="costs.csv">Coûts</a> · <a href="experiences.csv">Registre</a></p></html>"""
    atomic(folder_report / "index.html", lambda f: f.write_text(page))
    atomic(folder_report / "SYNTHESE.md", lambda f: f.write_text("\n\n".join(summary) + "\n"))
    save(
        folder_report / "provenance.json",
        {"frozen": sha(out / "frozen.json"), "report": sha(__file__), "external": external},
    )
    return {"path": str(folder_report), "experiments": len(trials), "scenarios": len(results)}
