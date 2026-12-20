"""Édition des résultats mesurés du protocole V3. Aucune connexion ni ajustement."""

from pathlib import Path

import pandas as pd

from .paths import IDS, VIDEO, A, C, D, W, csv, ensure, read, utc, write

P = A / "pilot"
M = A / "main"


def fr(x, n=2):
    if pd.isna(x):
        return "—"
    return f"{float(x):,.{n}f}".replace(",", " ").replace(".", ",").replace("-", "−")


def pct(x):
    return fr(100 * x) + " %"


def grid(head, rows):
    def row(fields):
        return "| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in fields) + " |\n"

    return row(head) + row(["---"] * len(head)) + "".join(row(values) for values in rows)


def csvfile(name):
    return pd.read_csv(C / (name + ".csv"))


def df(k, root=M):
    return pd.read_parquet(root / (k + ".parquet"))


def display_actions(z):
    return grid(
        ["Date UTC", "Sens détenu", "Signal", "Motif", "Hausse", "Baisse", "Action", "Motif moteur"],
        [
            [
                utc(r.t),
                ["vente", "aucun", "achat"][int(r.side) + 1],
                ["vente", "aucun", "achat"][int(r.signal) + 1],
                r.motif,
                pct(r.p_up),
                pct(r.p_down),
                r.action,
                r.reason,
            ]
            for r in z.itertuples()
        ],
    )


def videos():
    marks = pd.read_csv(A / "data/marks.csv").set_index("id")
    v = pd.read_csv(P / "inspection.csv").query('policy=="FI"')
    manual = pd.read_csv(P / "manual.csv")
    imposed = pd.read_csv(P / "imposed.csv")
    x = df("baskets", P).query('policy=="FI"')
    signal = v.query("rep=='closed'").set_index("id")
    assert signal.loc["A1", "action"] == "WAIT" and signal.loc["B6", "side"] == -1
    b = signal.loc["A1"]
    rb = manual[manual.id.eq("B6") & manual.branch.str.contains("27 04:00")].reset_index()
    net = rb.net.diff().iat[1]
    dd = rb.drawdown.diff().iat[1]
    cf = imposed.query('rep=="closed"').set_index(["id", "branch"])
    v1 = cf.loc[("BC1", "I")]
    assert v1.reverse and v1.delay_minutes == 2
    nextbuy = (
        df("orders")
        .query(
            "policy=='FI' and t>=1706500800 and action in ['BUY','REVERSE'] and side==1 and status=='filled'"
        )
        .iloc[0]
    )
    init = int(marks.loc["A1", "closed"])
    prices = manual.query('id=="A1"')
    z = grid(
        [
            "Cas",
            "Départ UTC",
            "Fin UTC",
            "Curseur signé",
            "H4 entières / mesurées",
            "Plus bas local",
            "Plus haut local",
        ],
        [
            [
                r.cas,
                utc(r.from_t),
                utc(r.to_t),
                fr(r.cursor_signed),
                f"{r.complete}/{r.intervals}",
                fr(r.local_low),
                fr(r.local_high),
            ]
            for r in pd.read_csv(A / "data/rulers.csv").itertuples()
        ],
    )
    levels = grid(
        ["Repère", "Ouverture UTC", "Disponible UTC", "O", "H", "B", "C", "Niveau début", "Niveau fin"],
        [
            [
                k,
                utc(r.pointed),
                utc(r.closed),
                *[fr(r[n]) for n in ("open", "high", "low", "close", "cursor_start", "cursor_end")],
            ]
            for k, r in marks.iterrows()
        ],
    )
    history = grid(
        ["Panier FI", "Entrée UTC", "Fin UTC", "Sens", "Ajouts", "Sortie", "Frais", "Net"],
        [
            [
                r.basket_id,
                utc(r.fill_time),
                utc(r.exit_time),
                ("vente" if r.side < 0 else "achat"),
                r.adds,
                r.reason,
                fr(r.fees),
                fr(r.net),
            ]
            for r in x[x.fill_time < VIDEO[1] + 86400].itertuples()
        ],
    )
    interventions = grid(
        [
            "Repère",
            "Sens imposé",
            "Sortie FI sur cet état",
            "Action imposée",
            "Après sortie",
            "p opposé",
            "Motif",
            "Délai",
            "Net à 7 j",
            "Écart à E ou N",
        ],
        [
            [
                k,
                "achat" if r.side == 1 else "vente",
                r.main_action,
                branch,
                r.reanalysis_action if pd.notna(r.reanalysis_action) else "—",
                pct(r.reanalysis_p) if pd.notna(r.reanalysis_p) else "—",
                r.reanalysis_reason if pd.notna(r.reanalysis_reason) else "—",
                fr(r.delay_minutes, 0),
                fr(r.net),
                fr(r.difference),
            ]
            for (k, branch), r in cf.iterrows()
        ],
    )
    pinned = grid(
        [
            "Repère",
            "Intervention",
            "Dernier prix d’entrée",
            "Qté",
            "Sortie UTC",
            "Prix",
            "Coût",
            "Net",
            "Repli",
            "Trou",
        ],
        [
            [
                r.id,
                r.branch,
                fr(r.entry),
                fr(r.qty),
                r.exit_utc,
                fr(r.exit),
                fr(r.fees),
                fr(r.net),
                fr(r.drawdown),
                "oui" if r.gap else "",
            ]
            for r in manual.itertuples()
        ],
    )
    end = manual[manual.id.eq("D1")].reset_index()
    days = grid(
        ["Fenêtre isolée", *IDS],
        [[k, *[fr(read(P / "isolated" / k / "summary.json")[p]["net"]) for p in IDS]] for k in "ABCD"],
    )
    text = f"""# Trois vidéos, quatre mouvements

[Ouvrir le rejeu](index.html) · [Première page masquée](pilote.html) · [Synthèse](SYNTHESE.md)

Les résultats sont rétrospectifs. Les films sont représentés par leurs transcriptions. Les bougies et les prix viennent des archives locales. Le fuseau du graphique reste incertain. Les Parquet portent des ouvertures en UTC. J’utilise le même horaire pour les repères vidéo, sans recherche du meilleur décalage. L’échéance affichée à 12 h est observable intégralement à 16 h. La décision et la demande partent alors ensemble. Une simulation à latence d’une minute utilise l’ouverture de 16 h 01. Une vente favorable a un résultat positif lorsque le prix baisse.

La colonne de référence est **FI**, qui autorise les ajouts flexibles et une nouvelle analyse après clôture sur alerte locale. Elle illustre la chronologie. Les neuf portefeuilles restent distincts. La séquence continue commence à plat le 29 décembre à minuit et se prolonge jusqu’au 19 mars inclus. Les vues isolées remettent explicitement le solde à zéro. Elles se terminent au dernier repère local de chaque fenêtre. Les prix de curseur ne servent jamais de demandes.

## Concordance des niveaux

{z}
{levels}
Les écarts aux maxima et minima dépendent de l’heure pointée et du curseur. Le niveau 536 918,19 dépasse notamment le maximum local de la fenêtre B. La mention orale « lundi 4 janvier » et le curseur du lundi 8 sont conservés. Le 4 était un jeudi. Les lacunes des 14 et 15 janvier empêchent de conserver une première ligne sans interruption pendant toute la hausse. Les trous du 30 janvier et du 2 février affectent D.

## 1 · La verte et la baisse

À {utc(init)}, la bougie passe de {fr(marks.loc["A1", "open"])} à {fr(b.price)}. Variations disponibles sur une heure et quatre heures de +{fr(b.move60)} et +{fr(b.move240)}. L’échelle passée vaut {fr(b.scale)}. La rupture haute des douze H4 donne un signal acheteur. Le modèle estime {pct(b.p_up)} de hausse sur {int(b.n_up)} observations et {pct(b.p_down)} de baisse sur {int(b.n_down)}, avec respectivement {int(b.events_up)} et {int(b.events_down)} groupes de succès. Les deux scores sont sous 33 %. **Attente**, aucune vente demandée. La couleur de la prochaine bougie est masquée.

Si une vente était imposée à {utc(init + 60)} au prix de {fr(prices.entry.iloc[0])}, les deux sorties du 31 à 04 h 01 et 08 h 01 donneraient {fr(prices.net.iloc[0])} et {fr(prices.net.iloc[1])} net à 0,25 unité, pour {fr(prices.duration.iloc[0] / 60, 0)} et {fr(prices.duration.iloc[1] / 60, 0)} heures de détention. La règle du curseur commence quatre heures avant la décision. FI n’a aucun panier à clôturer.

## 2 · Les six achats

Voici l’état à l’ouverture avec seulement les clôtures précédentes.

{display_actions(v.query("rep=='pointed'"))}
Voici l’état à la clôture de chaque bougie pointée.

{display_actions(v.query("rep=='closed'"))}
**Aucun des six achats n’est retenu.** Le 31 décembre, la pression vendeuse ne suffit plus à la clôture, sans accord haussier. Les 4, 8 et 10 janvier, la probabilité haussière dépasse le seuil mais le motif requis est absent. Le 18, le signal à minuit lance même une vente. Le 24, le panier est vendeur et le potentiel acheteur estimé reste à {pct(signal.loc["B6", "p_up"])}. Il n’y a pas d’achat à renforcer. Les entrées acheteuses effectivement réalisées à d’autres moments apparaissent ci-dessous. La dernière est soldée le 12 janvier à 16 h 01.

{history}
## 3 · Que change le 24 janvier ?

Dans FI, effet réel d’un ajout acheteur à 16 h égal à zéro puisqu’aucun n’est exécuté. Pour répondre à l’hypothèse, une ligne acheteuse de 0,25 a été imposée le 18 à 04 h 01, après les deux lacunes. À sortie identique le 27 à 04 h 01, ajouter 0,25 le 24 à 16 h 01 apporte **{fr(net)}** net et accroît le repli de **{fr(dd)}**. Le choc de 8 000 passe de 2 000 à 4 000. Si la suite des décisions est recalculée pendant sept jours, l’écart devient {fr(cf.loc[("B6", "ajout imposé"), "difference"])}. Ces résultats dépendent du maintien forcé de la ligne initiale. Ils sont exclus des neuf portefeuilles.

## 4 · Séparer la sortie de l’entrée opposée

- **27 janvier.** FI détient déjà une vente depuis le 26 à 16 h 01, sur une reprise à la baisse, avec p de 37,14 %. Aucun panier acheteur à clôturer. Le 27 à 12 h une cassure de trois H4 justifie une nouvelle vente. L’alerte du 28 à 04 h clôture le panier à 04 h 01. La réanalyse de 04 h 02 ne trouve aucun motif opposé. La nouvelle vente du 28 à 20 h 01 suit une impulsion concordante, avec p de 33,26 %.
- **Alternative du 27.** Si le panier acheteur manuel avait été maintenu, à 00 h une liquidation imposée n’aurait donné aucun signal opposé à 00 h 02. À 04 h, l’alerte locale justifierait de solder, exécution à 04 h 01. À 04 h 02, un nouveau motif de reprise vendeur donne {pct(v1.reanalysis_p)}. Vente admissible à 04 h 03, soit deux minutes après la liquidation, à 528 055,88. À sept jours, l’écart de la réanalyse immédiate à l’attente E vaut {fr(v1.difference)}. Avec confirmation, l’écart vaut {fr(cf.loc[("BC1", "confirm"), "difference"])}. Ces branches reprennent ensuite les décisions de FI.
- **29 janvier.** Les deux extrémités du curseur C sont séparées. À 00 h et 04 h, la position vendeuse réelle reste ouverte. À 08 h, la reprise acheteuse ne déclenche pas de sortie selon les priorités du moteur. La hausse estimée à 26,18 % reste insuffisante. Même avec liquidation imposée à 04 h 01, la réanalyse de 04 h 02 n’a aucun motif acheteur. À 08 h 02, le motif existe et le seuil échoue. L’algorithme ajoute une vente le 30 à 00 h 01, puis liquide au retour des cotations à 07 h 22. Aucune entrée rétroactive n’est possible.
- **4 février.** FI est à plat. La rupture haute à 08 h n’ouvre aucun achat à 26,18 %. Le prochain achat ordinaire de FI dans l’historique continu n’est exécuté que le {utc(nextbuy.fill_time)}. Pour une ligne manuelle du 3 février, la règle du 4 à 08 h conserve et refuse l’ajout car son espérance nette est négative. Clôturer dès 08 h 01 apporte {fr(end.net.iloc[0] - end.net.iloc[1])} de plus qu’attendre quatre heures et {fr(end.net.iloc[0] - end.net.iloc[2])} de plus qu’attendre un jour, à sortie imposée. Sur sept jours avec reprise des règles normales, liquider et attendre le signal ordinaire apporte {fr(-cf.loc[("D1", "M"), "difference"])} de plus que conserver et suspendre les ajouts.

## Contrefactuels à état commun

Seuls les états étudiés ici sont imposés. Les réanalyses utilisent toujours le vrai signal. Les lettres désignent des actions expérimentales sur ce préfixe, même si la règle ordinaire refuserait. Le 24, S, F et N conservent tous la ligne initiale sans la renforcer. La ligne « ajout imposé » force l’achat supplémentaire. M impose le maintien sous surveillance. I, E, confirm et delay imposent la liquidation, suivie respectivement de réanalyse, attente, confirmation inférieure ou réanalyse différée. Le délai est en minutes avant la prochaine entrée quelconque. Le net est la variation de valeur depuis l’intervention jusqu’à sept jours. Une absence de réanalyse spéciale laisse apparaître la première décision ordinaire quand elle est disponible. Les lignes de dates voisines peuvent recouvrir les mêmes mouvements.

{interventions}
## Prix et sorties imposés pour l’analyse

Les instants sont imposés, les prix viennent de la première ouverture admissible. Ces bornes ignorent les sorties ordinaires ou de sécurité, sauf les trous qui liquident au retour de la cotation. La ligne du 3 février est indépendante des achats hypothétiques du 29. La table ne représente aucune performance d’une politique sélectionnée.

{pinned}
## Sensibilité à l’initialisation

{days}
Les courtes fenêtres A, B, C et D sont distinctes du portefeuille général. Le dernier cours disponible sert de liquidation comptable. Le contenu détaillé se trouve dans `artifacts/v3_vol25/pilot/`, notamment `inspection.csv`, `manual.csv`, `imposed.csv` et `imposed_transitions.parquet`. Pour toutes les réévaluations du calendrier principal, voir [transitions.csv](comparaisons/transitions.csv). Un champ vide indique un événement sans objet ou une estimation indisponible. Le net du nouveau panier n’est connu qu’après sa clôture.
"""
    write(W / "VIDEOS.md", text)


def summary():
    levels = csvfile("niveaux")
    run = levels.query('sample=="continuous"').set_index("policy")
    common = levels.query('sample=="all"').set_index("policy")
    assert set(common.index) == set(IDS) and (common.net < 0).all() and (run.net < 0).all()
    contrasts = csvfile("contrastes")
    core = contrasts.query("sample=='all' and block==56")
    outside = contrasts.query("sample=='outside' and block==56").set_index("contrast")
    assert len(core[core.family == "primary"]) == 3
    table = grid(
        [
            "Politique",
            "Net continu",
            "Net / jour complet",
            "Brut continu",
            "Frais",
            "Pire repli",
            "Qté × min",
            "Paniers",
            "Ajouts",
            "Inversions",
        ],
        [
            [
                k,
                fr(r.net),
                fr(common.loc[k, "per_day"]),
                fr(r.gross),
                fr(r.fees),
                fr(r.drawdown),
                fr(r.exposure),
                r.baskets,
                r.adds,
                r.reverse,
            ]
            for k, r in run.iterrows()
        ],
    )
    labels = {
        "flexible_minus_strict": "F moins S",
        "inversion_minus_hold": "I moins M",
        "interaction": "Interaction",
    }
    pairs = grid(
        [
            "Écart",
            "Par jour",
            "IC à 95 %",
            "Jours de divergence",
            "p de Holm",
            "Hors vidéos",
            "IC hors vidéos",
        ],
        [
            [
                labels.get(r.contrast, r.contrast),
                fr(r.effect),
                f"[{fr(r.lo)} à {fr(r.hi)}]",
                r.divergent_days,
                fr(r.p_holm, 3),
                fr(z.effect),
                f"[{fr(z.lo)} à {fr(z.hi)}]",
            ]
            for r in core.itertuples()
            for z in [outside.loc[r.contrast]]
        ],
    )
    stress = csvfile("controles")
    controls = grid(
        ["Témoin", "Essais", "Net / jour", "Écart FI moins témoin", "Repli moyen", "Exposition moyenne"],
        [
            [
                r.name,
                r.n,
                fr(r.per_day),
                fr(r.reference_minus_control),
                fr(r.mean_dd),
                fr(r.mean_exposure),
            ]
            for r in stress.query('reference=="FI"').itertuples()
        ],
    )
    strategy = csvfile("sequentiel")
    rl = grid(
        ["Règle d’alerte", "Graine", "FI", "NI", "F sans réanalyse", "N sans réanalyse"],
        [
            [
                name,
                str(seed) if name in ("DQN", "PPO") else "fixe",
                *[fr(q[q.policy.eq(p)].net.sum()) for p in ("FI", "NI", "FE", "NE")],
            ]
            for (name, seed), q in strategy.groupby(["method", "seed"])
        ],
    )
    effects = csvfile("modeles/effets")
    scores = csvfile("modeles/previsions")
    scores = scores[(scores["subset"] == "all") & (scores.seed == 42)]
    show = grid(
        ["Méthode", "2023 vente", "2023 achat", "2024 vente", "2024 achat"],
        [
            [
                name,
                *[
                    fr(q[(q.year == year) & (q.side == side)].brier.iloc[0], 4)
                    for year in [2023, 2024]
                    for side in [-1, 1]
                ],
            ]
            for name, q in scores.groupby("method")
        ],
    )
    check = read(A / "review/results.json")
    irl = read(A / "sequential/irl_recovery.json")
    tests = read(A / "checks/tests.json")["result"]
    boot = read(P / "validation.json")
    browser = read(A / "studio/browser.json")
    assert browser["valid"] and boot["valid"] and check["valid"]
    pilots = read(P / "summary.json")
    text = f"""# V3 · Faut-il renforcer, conserver ou changer de sens ?

[Ouvrir l’atelier](index.html) · [Revoir les trois vidéos](VIDEOS.md) · [Lire le protocole](../../docs/v3_vol25/PROTOCOLE.md) · [Reprendre la campagne](../../docs/v3_vol25/REPRISE.md)

**Aucun avantage robuste démontré.** Sur le même calendrier, les neuf politiques perdent après les coûts simulés. Liquider à l’alerte limite les pertes observées avec renforcement, mais son intervalle d’incertitude inclut une détérioration. Dans la grille, l’autorisation de retourner immédiatement la position après une alerte locale ne produit aucune opération supplémentaire. L’abstention totale donne zéro.

Les 2 406 903 M1 vont du 4 juin 2020 à la dernière clôture du 31 décembre 2024 à 23 h 59 UTC. Les 98 lacunes représentent 776 minutes. Sur 10 027 interrogations H4 avec M1 de fin, 9 952 bougies sont complètes et 9 932 ont l’historique nécessaire à la structure. Les quatre échéances sans M1 de clôture sont comptées à part. Aucun tick fiable pour produire S1. Les années à partir de 2025 restent fermées.

## Ce que montrent les vidéos

1. **29 décembre à 16 h.** Après la verte, la rupture indique une hausse. Estimations de 29,93 % à la hausse et 27,50 % à la baisse. Aucune ne dépasse 33 %. Le modèle attend et manque la baisse. Le curseur de −21 699,76 mesure des extrêmes.
2. **Six achats envisagés.** Zéro achat sur les six clôtures pointées dans FI. Le 31 décembre puis les 4, 8 et 10 janvier, le motif acheteur requis manque. Le 18 et le 24, FI détient une vente. Des achats à d’autres heures sont visibles dans le journal. Le 14 puis le 15, des cotations manquantes interrompent aussi la trajectoire qu’aurait exigée un maintien continu.
3. **24 janvier.** Aucun ajout acheteur réel. Dans la branche imposant une ligne du 18 janvier et une sortie le 27 à 04 h 01, ajouter une deuxième ligne le 24 à 16 h 01 ferait gagner 3 130,10 supplémentaires au prix d’un repli accru de 473,45. En laissant les règles réagir pendant sept jours, l’écart se réduit à 635,78. S, F et N conservent toutes la ligne sans ajouter sur ce même état.
4. **Retournements.** FI vend dès le 26 à 16 h 01. Si un achat était encore détenu le 27 à 04 h, l’alerte justifierait une liquidation à 04 h 01 puis une vente séparée à 04 h 03 sur reprise baissière estimée à 37,14 %. Le 29, le signal acheteur de 08 h n’atteint que 26,18 %. FI conserve sa vente jusqu’au trou du 30 à 07 h 22. Le 4 février à 08 h, FI est à plat. Pour un achat imposé le 3, sortir au premier prix du 4 après 08 h rapporte 846,94 de plus que quatre heures d’attente, 991,82 de plus qu’un jour d’attente. Le [journal détaillé](VIDEOS.md) distingue les deux repères du 29, les hypothèses manuelles et les délais effectifs.

Le pilote continu FI, depuis le 29 décembre à minuit jusqu’au 19 mars inclus, a exécuté {pilots["FI"]["trades"]} lignes et produit {fr(pilots["FI"]["net"])} net. Il s’agit d’une démonstration sur des cas connus. Le calendrier de la campagne générale inclut également les périodes calmes.

## Les neuf portefeuilles

S exige aussi le seuil à chaque ajout. F vérifie l’avantage estimé de la tranche et le risque sans réexiger 33 %. N n’ajoute jamais. I liquide sur alerte locale et réanalyse le sens opposé. E liquide et attend le signal ordinaire. M conserve et suspend les ajouts. Une rupture de fond s’impose à tous. Une tranche représente 0,25 d’exposition pour un plafond de 1. Le risque est évalué à chaque décision, sans garantie sur le cours d’exécution.

Le montant est une variation du prix pondérée par les quantités. Aucun équivalent monétaire ou point MT5 n’est certifié. Les calculs continus incluent les 1 672 journées observées. La moyenne principale retient les 1 598 journées UTC de 1 440 minutes, y compris celles sans exposition. Les 74 autres restent dans le grand livre. Pour FI, ces jours incomplets apportent {fr(run.loc["FI", "net"] - common.loc["FI", "net"])}. Cela explique l’écart entre le total continu et la moyenne multipliée par le nombre de jours complets.

{table}
[Comptes quotidiens](comparaisons/portefeuilles_journaliers.csv) · [Niveaux et concentration](comparaisons/niveaux.csv) · [Attribution par année, sens et régime](comparaisons/performance_stratifiee.csv) · [Coûts et délais](comparaisons/stress.csv)

## Écarts sur les mêmes journées

Les trois premières lignes sont les hypothèses principales. Le calendrier est rééchantillonné en commun 20 000 fois par blocs circulaires de 56 jours, avec correction de Holm sur les trois tests. Les autres tests constituent une famille secondaire. Le fichier [contrastes.csv](comparaisons/contrastes.csv) donne les blocs de 28 et 84 jours, les coefficients et les écarts de repli et d’exposition. L’exclusion des dates vidéo et des paniers qui les recouvrent laisse 1 564 jours complets.

{pairs}
### 5 · Les motifs généralisent-ils ?

Hors vidéos, le filtre vendeur réussit 124 fois sur 428 observations résolues, réparties sur 28 groupes de succès. Le filtre acheteur réussit 43 fois sur 127, dans 13 groupes. Face aux configurations comparables de la même année et cellule, les écarts de réussite sont +1,70 et −1,38 point de pourcentage. Les écarts nets moyens d’une ligne isolée de taille 0,25 sont +100,65 et −147,74. Aucun avantage de motif ne résiste à la correction de multiplicité. Les groupes et dates ne sont pas interchangeables.

Sur les 28 cellules annuelles évaluables, chacune contient moins de huit blocs de 56 jours. Les probabilités de cas individuels restent fragiles. La [revue indépendante](../../docs/v3_vol25/REVUE_1.md) retire aussi sept groupes M1 recouvrant les vidéos. Cette sensibilité rétrospective laisse 1 546 jours, avec des effets de −1,17, +55,25 et +0,95. Les ventes filtrées passent à 115 succès sur 401. Ces chiffres distinguent exclusion des dates et exclusion des épisodes débordant de ces dates.

La réconciliation V2 retrouve **308** grandes jambes, dont **112** encore accessibles à la confirmation. Le regroupement chronologique donne **69** périodes disjointes. Le calcul V2.2 porte sur les **935** confirmations, dont **793** résolues et **232** succès, soit 29,26 % contre 30,05 % sur 4 143 750 issues directionnelles résolues. Les dénominateurs H4 de V3 sont différents. Voir [les huit catalogues](comparaisons/impulsions.csv), [l’anticipation M1](comparaisons/anticipation.csv), [les motifs](comparaisons/motifs.csv), [la calibration](comparaisons/calibration_reference.csv) et [les sept horizons](comparaisons/horizons.csv).

### 6 · Quelles approches ont été évaluées ?

Seule la règle structurelle avec estimation conditionnelle sur plis antérieurs alimente les neuf comptes. L’évaluation complémentaire couvre 46 méthodes archivées et sept méthodes V3. Elle regroupe 918 172 prévisions directionnelles, 1 111 632 références de voisins et quatre couples année et graine. Les deux graines portent sur les mêmes observations. Les modèles de substitution, les quantiles et les agents de gestion n’ont pas servi à choisir la référence après coup.

Sur {effects.p.notna().sum()} tests de Brier avec information suffisante face à la fréquence de base, {int(effects.significant.sum())} avantage après correction de Holm. Le minimum de p ajusté est {fr(effects.p_holm.min(), 3)}. Les points non résolus à la fin du pli sont censurés. La [table exhaustive](comparaisons/modeles/previsions.csv) détaille couverture, précision, rappel et scores. Voir aussi [survie](comparaisons/modeles/survie.csv), [quantiles](comparaisons/modeles/amplitude.csv), [retrait des unités](comparaisons/modeles/ablation.csv) et [distances](comparaisons/modeles/recherche.csv).

**Une seule hypothèse pour la suite.** Sur des observations réellement inédites, tester si liquider sans réentrée spéciale au premier signal de correction réduit les pertes nettes quotidiennes face au maintien, renforcement flexible inchangé. Fixer FE moins FM, une seule comparaison bilatérale, le même budget et les mêmes règles. Enregistrer l’horloge du serveur et les deux côtés de cotation avant toute observation de résultat. Prévoir au moins 24 blocs complets de 56 jours et rapporter les effectifs réellement discordants, les replis et les coûts. Aucun arrêt anticipé sur un gain. Si l’intervalle contient zéro, garder le verdict indéterminé. Ce projet ne collecte rien et ne déverrouille aucune année. Toute validation nécessitera une autorisation distincte.

### 7 · Le filtre des ajouts change-t-il les résultats ?

À état commun, sur le préfixe de FI, les 52 divergences sur 209 occasions suivies sept jours se partagent en 26 meilleures et 26 moins bonnes pour F. L’écart moyen conditionnel vaut +23,31. Sur le préfixe de FM, 80 divergences sur 425, dont 38 meilleures et 42 moins bonnes pour F, donnent −184,82 en moyenne. Ces fenêtres se chevauchent. Dans les comptes continus, F moins S vaut −3 250,99 avec I et +5 666,30 avec M. Le repli maximal de FI est inférieur de 4 169,55 à celui de SI et celui de FM de 119,87 à celui de SM. L’exposition de F augmente dans les deux cas. Le différentiel quotidien ne permet pas de trancher.

Les {len(csvfile("ablations"))} ajouts des neuf portefeuilles ont été retirés individuellement à sorties fixes et en laissant les décisions suivantes évoluer. La somme des effets avec recalcul ne reconstitue pas le résultat du portefeuille. [Ablations par ligne](comparaisons/ablations.csv) · [Ajouts nuisibles](comparaisons/echecs.csv) · [États avant décision](comparaisons/decisions_divergentes.csv)

### 8 · D’où vient l’écart pendant les corrections ?

Dans les trois lignes S, F et N, I moins E vaut exactement zéro. Les douze inversions des neuf trajectoires sont concentrées sur les 10 et 21 octobre 2024. Toutes suivent une rupture de fond, toutes sont déficitaires. La réentrée spéciale sur alerte locale n’a donc aucun effet identifiable sur ces trajectoires. La différence observée vient entièrement de la liquidation. E moins M vaut +46,09 par jour avec S, +41,86 avec F et +0,39 avec N. Hors vidéos, les valeurs deviennent +45,90, +46,84 et +1,35. L’absence de précision statistique interdit de généraliser. La branche acheteuse imposée du 27 janvier reste une exception pédagogique.

[Réévaluations et refus](comparaisons/transitions.csv) · [Interventions à état commun](comparaisons/effets_locaux.csv) · [Méthode statistique](../../docs/v3_vol25/STATS.md)

## Les témoins exploratoires

{controls}
Sur les 64 permutations de dates appariées, 75 % font au moins aussi bien que FI. Pour les sens tirés aux mêmes dates, la proportion vaut 43,75 %. Les perturbations portent sur le signal ordinaire, les filtres restent ceux du moment. Le témoin N redimensionné selon l’exposition des années passées est proche de FI. La réentrée sans filtre, positive dans cette variante, consomme davantage d’exposition. Son étude descriptive au sein de multiples essais ne valide aucun avantage. L’abstention est ici une comparaison de performance.

## Gestion séquentielle isolée

Net cumulé sur 2023 et 2024, jours partiels inclus. Les colonnes sans réanalyse spéciale suppriment toutes les réentrées spéciales, y compris après rupture de fond. Elles sont propres à l’expérience séquentielle. L’apprentissage ne sélectionne que le maintien ou la liquidation sur une alerte admissible. Les autres actions et la sécurité restent dans le moteur.

{rl}
La variation de PPO sur FI entre les graines 42 et 137, de −1 810,23 à +7 088,38, illustre l’instabilité des résultats. Les 661 alertes FM et NM sont conservées, y compris 125 suivies ultérieurement d’une liquidation sur trou. Seules les trajectoires antérieures à la purge sont ajustées. Les montants de [sequentiel.csv](comparaisons/sequentiel.csv) se rapprochent du grand livre sans pénalité de risque. L’agent n’apprend ni à ouvrir ni à doubler une position. Les signaux de gestion servent à explorer une décision, sans validation prospective.

**IRL humain non évaluable.** Zéro session humaine admissible au démarrage. Sur 1 500 trajectoires synthétiques d’apprentissage et 500 de test, le score de Brier de l’imitation est {fr(irl["direct"]["brier"], 5)} et celui de la première configuration inverse {fr(irl["irls"][0]["brier"], 5)}. Cette vérification de récupération porte uniquement sur conserver ou sortir. Elle ne mesure pas le comportement de l’utilisateur.

## Fiabilité et reproduction

Le contrôle indépendant a rapproché {fr(check["policies"], 0)} portefeuilles, {fr(check["order_checks"], 0)} ordres et {fr(check["total_decisions"], 0)} décisions ou états. Plus grand écart absolu de solde de {check["worst_error"]:.3g}. Les 3 910 valeurs quotidiennes de repli à plat corrigées n’ont modifié ni les ordres ni les soldes. Les 207 contrôles du pilote ont retrouvé les mêmes préfixes sur futur modifié puis tronqué. Les deux reprises de FI retrouvent 91 ordres sans doublon. Parmi 17 324 comparaisons de décisions, le BF16 en change 377 et le FP32 aucune. Les prévisions V3 publiées sont calculées sur CPU en double précision pour les deux réseaux.

La suite locale a renvoyé `{tests}`. Les {len(browser["checks"])} parcours navigateur documentés utilisent Chromium hors ligne sur ordinateur et mobile simulé. [Audit](../../docs/v3_vol25/AUDIT.md) · [Matrice](../../docs/v3_vol25/COUVERTURE.csv) · [Commandes et visite en cinq minutes](../../docs/v3_vol25/REPRISE.md)

## Annexe · Score de Brier, graine 42

Un score plus petit indique une erreur quadratique plus faible. Les bases et couvertures peuvent différer. Un tiret signale une estimation absente. Seuls les tests appariés sur le même support sont employés pour l’inférence.

{show}
"""
    write(W / "SYNTHESE.md", text)


def coverage():
    """L'absence d'une preuve est bloquante pour la publication."""
    names = {1: "Données", 2: "Statistiques", 3: "Prévisions", 4: "Simulation", 5: "Atelier", 6: "Audit"}
    peers = {1: "6", 2: "1", 3: "2", 4: "6", 5: "4", 6: "2 et 3"}
    tests = {1: "data", 2: "stats", 3: "forecast_archives", 4: "engine", 5: "studio", 6: "review"}
    notes = {1: "DONNEES", 2: "STATS", 3: "MODELES", 4: "MOTEUR", 5: "ATELIER", 6: "AUDIT"}
    rows = []

    def add(sec, req, lot, code, path, out, limit="", test=None, status="vérifié"):
        file = Path("src/vol25/v3") / code
        t = Path("tests/v3") / ("test_" + (test or tests[lot]) + ".py")
        doc = D / (notes[lot] + ".md")
        for expected in [file, t, doc, path]:
            if not expected.is_file() or not expected.stat().st_size:
                raise FileNotFoundError(expected)
        rows.append(
            [sec, req, f"{lot} · {names[lot]}", peers[lot], file, t, path, doc, status, out, limit]
        )

    add(
        "0",
        "Profil, registre avant résultats et prix",
        4,
        "paths.py",
        D / "PLAN_EXPERIENCES.json",
        "9 politiques, 2 sens, 3 contrastes",
        "Exécution simulée",
        "orchestration",
    )
    add(
        "0",
        "Empreintes des versions protégées",
        6,
        "operation.py",
        A / "checks/preserved.json",
        "V2 et V2.2 conformes",
        "Deux écarts V1 initiaux conservés",
        "orchestration",
    )
    add(
        "1",
        "Horloges vidéo, ouverture et disponibilité",
        1,
        "data_marks.py",
        A / "data/clock.json",
        "13 repères et 2 horloges",
        "Fuseau vidéo non certifié",
    )
    add(
        "1",
        "Règle et niveaux locaux",
        1,
        "data_marks.py",
        A / "data/rulers.csv",
        "A 11, B 160, C 11 et 12, D 37 intervalles",
        "Niveaux du curseur indicatifs",
    )
    add(
        "1",
        "Pilote vertical A et ajout B6",
        5,
        "first.py",
        P / "first_browser.json",
        "2 révélations via Chromium",
        "Cas connus",
        "orchestration",
    )
    add(
        "1",
        "Continuité et vues isolées",
        4,
        "grid.py",
        P / "validation.json",
        "9 portefeuilles continus et 36 isolés",
        "Fin de suivi au 19 mars inclus",
        "orchestration",
    )
    add(
        "1",
        "Ajouts et retournements imposés",
        4,
        "manual.py",
        P / "imposed.csv",
        "58 branches sur états imposés",
        "Exclues des performances",
        "orchestration",
    )
    add(
        "1",
        "Analyse pas à pas des quatre mouvements",
        5,
        "report.py",
        W / "VIDEOS.md",
        "Ouvertures et clôtures séparées",
        "Transcriptions des trois films",
        "peer_ui",
    )
    add(
        "2",
        "Seuil strict, prix, miroir et censure",
        6,
        "review_market.py",
        A / "review/targets.csv",
        "140 378 résolutions ou censures",
        "Ambiguïtés traitées aux deux bornes",
    )
    add(
        "2",
        "Tendances, corrections, pivots et confirmation",
        2,
        "stats_events.py",
        A / "stats/catalogue.parquet",
        "308 grandes jambes et 112 accessibles",
        "69 groupes disjoints",
    )
    add(
        "2",
        "Anticipation V2 M1",
        2,
        "stats_events.py",
        C / "anticipation.csv",
        "Deux années et deux graines",
        "Alertes corrélées au sein de H4",
        "peer_stats",
    )
    add(
        "2",
        "Décisions H4 et réanalyses intermédiaires",
        4,
        "reference.py",
        A / "market/signals.parquet",
        "10 027 fins H4 et trois horloges auxiliaires",
        "Abstention sur préfixe insuffisant",
        "orchestration",
    )
    add(
        "2",
        "Sept horizons et contacts concurrents",
        2,
        "stats_patterns.py",
        C / "horizons.csv",
        "4 h à 28 jours, deux sens",
        "Les lacunes censurent la cible",
    )
    add(
        "3",
        "Unités complètes et partielles",
        1,
        "data_audit.py",
        A / "data/coverage.csv",
        "21 unités, zéro désaccord sur les contrôles",
        "776 minutes absentes",
    )
    add(
        "3",
        "S1 sans interpolation",
        1,
        "data.py",
        A / "data/availability.json",
        "Aucun tick fiable",
        "Unité indisponible",
        "data",
        "non évaluable",
    )
    add(
        "3",
        "Mèches, cassures, échecs, reprises et ordre",
        1,
        "data.py",
        A / "data/features.parquet",
        "9 952 clôtures complètes",
        "Unités masquées si absentes",
    )
    add(
        "3",
        "Motifs et négatifs proches",
        2,
        "stats_patterns.py",
        C / "motifs.csv",
        "Aucun avantage après Holm",
        "Témoins rétrospectifs",
    )
    add(
        "3",
        "Distances exactes, DTW et représentations",
        3,
        "forecast_data.py",
        C / "modeles/recherche.csv",
        "6 banques V2 vérifiées, rappel 1",
        "Échecs et voisins censurés conservés",
    )
    add(
        "3",
        "Retrait des unités",
        3,
        "forecast_eval.py",
        C / "modeles/ablation.csv",
        "21 retraits par réseau",
        "Pas de réajustement après retrait",
    )
    add(
        "4",
        "Exécution, comptabilité et risque",
        4,
        "engine.py",
        M / "orders.parquet",
        "6 742 demandes, 3 832 lignes et 2 910 paniers",
        "Friction hypothétique",
    )
    add(
        "4",
        "Alertes et changements de sens",
        4,
        "engine.py",
        C / "transitions.csv",
        "38 145 réévaluations, 12 inversions",
        "Deux dates de rupture seulement",
    )
    add(
        "4",
        "Décisions à état commun",
        4,
        "engine.py",
        C / "decisions_divergentes.csv",
        "Horizon local de sept jours",
        "Préfixes chevauchants",
    )
    add(
        "4",
        "Retrait fixe et réexécution complète",
        4,
        "engine.py",
        C / "ablations.csv",
        f"{len(csvfile('ablations'))} retraits doubles",
        "Ne pas sommer les effets de trajectoire",
    )
    add(
        "4",
        "Stress, sortie partielle, réarmement, maintien",
        4,
        "controls.py",
        C / "temoins.csv",
        "220 variantes continues",
        "Témoins exploratoires",
        "orchestration",
    )
    add(
        "4",
        "Attribution et témoin redimensionné",
        2,
        "stats_attribution.py",
        C / "controles.csv",
        "Taille calibrée sur les seules années échues",
        "Expositions voisines et non identiques",
    )
    add(
        "5",
        "Structure, ruptures, régimes filtrés et lissés",
        3,
        "forecast_data.py",
        C / "modeles/regimes.csv",
        "HMM filtré, lissage rétrospectif isolé",
        "Modèle à trois états",
        "forecast",
    )
    add(
        "5",
        "Règles, consensus et modèles tabulaires ou neuronaux",
        3,
        "forecast_archives.py",
        C / "modeles/previsions.csv",
        "46 méthodes V2 et 7 V3",
        "Certaines règles sans probabilité",
    )
    add(
        "5",
        "Étalonnage et risque concurrent",
        3,
        "forecast_math.py",
        C / "modeles/survie.csv",
        "Trois issues à sept horizons",
        "Supports distincts",
        "forecast",
    )
    add(
        "5",
        "Quantiles et recul adverse",
        3,
        "forecast_eval.py",
        C / "modeles/amplitude.csv",
        "Couverture 10 à 90 % et pertes quantiles",
        "Censures séparées",
    )
    add(
        "5",
        "Arrêt, hiérarchie, DQN, PPO et récompenses",
        4,
        "sequential.py",
        C / "sequentiel.csv",
        "24 comptes, 661 alertes sources",
        "Choix binaire hors décisions prioritaires",
        "peer_ui",
    )
    add(
        "5",
        "Imitation et IRL sur données isolées",
        4,
        "sequential.py",
        A / "sequential/irl_recovery.json",
        "1 500 simulations et 500 tests",
        "Uniquement maintien et liquidation",
        "orchestration",
    )
    add(
        "5",
        "Démonstrations humaines",
        5,
        "web/notebook.js",
        A / "studio/browser.json",
        "Collecte vérifiée, aucun corpus admissible",
        "IRL humain non évaluable",
        "studio",
        "collecte seule",
    )
    for k, req, js, proof, note in [
        (1, "Rejeu, règle, pas et zoom", "replay", "guide.png", "21 unités"),
        (2, "Chronologie des décisions", "main", "history.png", "92 891 décisions principales"),
        (3, "Panier, prix moyen et grand livre", "main", "transitions.png", "États rapprochés"),
        (4, "Comparaison et retraits", "compare", "matrix.png", "Neuf scénarios et variantes"),
        (
            5,
            "Voisins, branches, scores et sources",
            "explain",
            "models.png",
            "Quatre couples année et graine",
        ),
        (
            6,
            "Carnet, saisie et exports",
            "notebook",
            "browser.json",
            "Aller-retour JSON, CSV et Markdown",
        ),
        (
            7,
            "Aveugle, mobile, clavier et réseau",
            "main",
            "blind.png",
            "256 sessions, quatre pas chacune",
        ),
        (
            8,
            "Fiches de liquidation et de réanalyse",
            "compare",
            "transitions.png",
            "Décisions et exécutions distinctes",
        ),
        (9, "Matrice et raccourcis vidéo", "compare", "matrix-mobile.png", "Trois effets reproduits"),
    ]:
        add(
            f"6.{k}",
            req,
            5,
            "web/" + js + ".js",
            A / "studio" / proof,
            note,
            "Chromium local et mobile simulé",
            "peer_ui" if k in [2, 3, 8] else "studio",
        )
    add(
        "7",
        "Réconciliation V2 et V2.2",
        2,
        "stats_events.py",
        A / "stats/reconciliation.json",
        "232 succès sur 793 confirmations résolues",
        "Fréquences M1 et H4 distinctes",
    )
    add(
        "7",
        "Calendrier et coûts continus",
        2,
        "stats_blocks.py",
        C / "portefeuilles_journaliers.csv",
        "1 672 jours dont 1 598 complets",
        "74 jours incomplets séparés",
    )
    add(
        "7",
        "Intervalles, contrastes et multiplicité",
        2,
        "stats_blocks.py",
        C / "contrastes.csv",
        "114 effets contrôlés, 20 000 réplications",
        "Résultats indéterminés",
        "peer_stats",
    )
    add(
        "7",
        "Concentration, exposition et répartition",
        2,
        "stats_attribution.py",
        C / "performance_stratifiee.csv",
        "Analyse par sens, régime et pli",
        "Pas de répétition des règles déterministes",
    )
    add(
        "7",
        "Masquage du futur et témoin de fuite",
        6,
        "review_market.py",
        A / "review/leaks.json",
        "207 tests du pilote et fuite artificielle détectée",
    )
    add(
        "7",
        "Audit indépendant de l’exécution",
        6,
        "review_ledger.py",
        A / "review/accounts.csv",
        "298 portefeuilles vérifiés",
        "3 910 valeurs de repli corrigées",
    )
    add(
        "7",
        "Revue indépendante des modèles et scanners",
        2,
        "stats_review.py",
        A / "stats/review.json",
        "918 172 prévisions contrôlées",
        "Même historique",
        "peer_stats",
    )
    add(
        "8",
        "Ressources, profils et versions",
        6,
        "operation.py",
        A / "checks/doctor.json",
        "64 CPU et quatre L40S visibles",
        "Durée de réservation non déclarée",
    )
    add(
        "8",
        "Parallélisme et reprise par tâche",
        6,
        "controls.py",
        A / "batches/progress.json",
        "238 tâches terminées",
        "Portefeuilles traités chronologiquement",
    )
    add(
        "8",
        "Ajustement, débit et mémoire",
        3,
        "forecast_net.py",
        C / "modeles/entraînement.csv",
        "8 ajustements sur quatre L40S",
        "Graines de sensibilité",
    )
    add(
        "8",
        "Vérification CPU64, FP32 et BF16",
        3,
        "forecast_eval.py",
        C / "modeles/precision.csv",
        "0 et 377 changements",
        "CPU64 retenu",
    )
    add(
        "8",
        "Deux reprises contrôlées du pilote",
        6,
        "review.py",
        A / "review/results.json",
        "91 ordres sans doublon",
        "Même calendrier et même configuration",
    )
    add(
        "9",
        "Lanceur et reprise du profil",
        6,
        "operation.py",
        D / "REPRISE.md",
        "Profil explicite et verrou de processus",
        "Nécessite une allocation locale",
        "orchestration",
    )
    add(
        "9",
        "Rapport et hypothèse prospective",
        2,
        "report.py",
        W / "SYNTHESE.md",
        "Huit questions documentées",
        "Aucune donnée prospective ouverte",
    )
    result = pd.DataFrame(
        rows,
        columns=[
            "section",
            "exigence",
            "auteur",
            "revue",
            "code",
            "test",
            "preuve",
            "documentation",
            "statut",
            "résultat",
            "limite",
        ],
    )
    csv(D / "COUVERTURE.csv", result)


def main():
    ensure()
    videos()
    summary()
    coverage()
    print("Rapports et matrice publiés", W)


if __name__ == "__main__":
    main()
