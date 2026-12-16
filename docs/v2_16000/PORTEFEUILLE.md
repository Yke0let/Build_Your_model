# Portefeuille simulé, sorties et démonstrations V2.1

Le périmètre couvre la section 7 de V2 et la section 4 de V2.1. Les prix sont provisoirement exprimés en unités affichées sur l'axe du cours. La grille de stockage est le centième. Aucun multiplicateur monétaire n’est établi. Toutes les politiques prennent au plus une position fictive de taille unitaire.

## Commandes locales

Depuis la racine, les étapes de rejeu supposent les prix, partitions et prévisions déjà validés pour le profil. Le lanceur vérifie les points de reprise par empreinte et refuse un second écrivain. La commande de reprise complète les dépendances manquantes. Ne pas exécuter ces commandes simultanément pour une même campagne.

```bash
source scripts/v2_env.sh
python -m pytest -p no:cacheprovider -q tests/v2/test_portfolio*.py
python -m vol25.v2 replay --profile smoke
python tests/v2/test_portfolio.py --profile smoke
python -m vol25.v2 resume --profile research
python tests/v2/test_portfolio.py --profile research
```

Après production des prévisions de recherche, une session **manuelle** facultative de collecte peut démarrer ainsi. La commande ne participe à aucune étape automatique.

```bash
source scripts/v2_env.sh
python -m vol25.v2.portfolio_irl --year 2023 --seed 42 --offset 0
python tests/v2/test_portfolio_blind.py
```

## Exécution commune

`src/vol25/v2/portfolio_engine.py` vérifie l’alignement de chaque score sur une clôture M1. Une décision à la clôture de la minute d'indice i remplit à l’ouverture de i+2, avec une minute de latence. Toute entrée sans les deux minutes contiguës est rejetée. Même règle pour une sortie au marché. Les barrières préplacées sont actives dès le remplissage. Elles ont priorité sur un ordre discrétionnaire encore en attente. Une sortie ne provoque jamais une inversion automatique. Une nouvelle position exige une décision postérieure à la barre de liquidation.

Le moteur effectue ses comparaisons sur les centièmes entiers. La barrière adverse vaut 8 000 depuis l’entrée, égalité incluse. La variante objectif exige un déplacement favorable d'au moins 16 000,01. Le maintien standard ignore le seuil comme ordre de sortie et expire après 20 160 bougies M1, ou plus tôt en cas d'invalidation. Le stop mobile recule de 8 000 depuis le meilleur prix des seules barres déjà terminées. À l’ouverture, le prix observé tranche les franchissements et les sauts. À défaut, si l’ordre des deux barrières est indécidable dans une minute, les variantes `fixed_target` et `fixed_target_high` donnent respectivement priorité à l’invalidation et au franchissement.

Le moteur emploie les OHLC M1 sans historique Bid/Ask simultané documenté. Les limites touchées sont supposées servies à leur prix, sauf franchissement dès l’ouverture. Hors ouverture, l’heure de constat est celle de la clôture M1. Le gain et la perte extrêmes ainsi que le drawdown intraposition sont des bornes prudentes sur les mouvements effectivement observables jusqu'à la liquidation. La barre terminale d’une sortie intrabarre ne retient que l’ouverture et le prix de sortie. En cas de trou en position, le portefeuille liquide à la première ouverture observée et marque `gap`. Faute de suite du pli, le moteur valorise au dernier cours et marque `boundary`. Ces liquidations comptables sont des hypothèses. Les étiquettes de premier passage, produites séparément, conservent leur censure. Aucune résolution sur l'année réservée.

`net_cents` soustrait une fois 100 unités par transaction, valeur hypothétique intégrant les frictions. Les sensibilités à 0, 50, 100 et 200 reprennent les mêmes décisions. Le coût d’équilibre est le gain brut moyen, même lorsqu'il est négatif. Le net normalisé utilise l'ATR 14 de M15 à la décision. Une échelle non positive ou indisponible rend cette valeur manquante.

## Expériences comparables

`portfolio.py` exécute un travail CPU par année et graine, jusqu’à quatre processus. Tous les signaux du fichier `signals.parquet` utilisent d'abord la sortie standard. La sélection interne de la politique simple maximise le net sur le dernier tiers des 30 jours précédents, parmi abstention, maintien, cible, stop mobile et retournement confirmé. L’abstention gagne en cas d'égalité avec zéro. Le choix et les gains internes sont dans `simple.json`. Les scores du bloc antérieur sont chronologiques, avec un quantile glissant des sept jours strictement antérieurs et au moins 1 440 observations.

| Expérience | Règle et contrôle |
|---|---|
| `consensus`, `abstain`, modèles | Entrée après clôture M1, ou aucun ordre. Même latence pour les deux sens. |
| `entry_M*_k`, `entry_H4_k` | Les k premières bougies de même sens que l’alerte, entièrement formées après elle. Les bougies sont agrégées à partir de M1 contiguës, avec coupures UTC. k vaut 1, 2 ou 3. Un signal contraire, un trou ou plus de trois jours annulent l’attente. |
| `entry_pullback` | Attendre un repli d’au moins 1 000 depuis la clôture du signal, puis un corps M1 favorable. |
| `shift_1d`, `shift_7d`, `shift_28d` | Réutiliser le signal passé à la même minute civile quand elle existe, sinon s’abstenir. |
| `fixed_*` | Dix sorties sur les entrées effectivement prises par le maintien du consensus. Le code vérifie l’égalité de l’heure et du sens. Aucune réentrée dans l’intervalle ainsi libéré. |
| `portfolio_*` | Rejouer la sortie en autorisant de nouvelles décisions une fois la position close. DQN et PPO choisissent aussi les entrées. Comparer à `portfolio_selected`. |
| `reverse`, `transition`, `time24` | Sortir après une clôture M1 défavorable et un score opposé supérieur de plus de 0,1, ou selon le classifieur M15 décrit ci-dessous, ou à 1 441 minutes pour le témoin temporel du modèle d’arrêt avec latence. |

Pour chaque stratégie, 32 calendriers aléatoires conservent le sens et la durée de chaque position. La zone de tirage admissible est délimitée par les milieux des intervalles libres voisins. Les tirages contenant un trou sont repris jusqu’à huit fois, puis la transaction originale sert de repli explicite. Les témoins liquident à la clôture de la durée imposée, avec les mêmes frais. Le contrôle vérifie l’écart absolu de durée rapporté au calendrier et retient le maximum sur les réplications. Ces calendriers conditionnés par la durée réalisée mesurent l’effet du placement dans le temps. Ils ne représentent pas des stratégies exécutables à l’avance et ne rejouent pas les barrières. Les positions presque continues laissent peu de latitude au décalage. Les colonnes `random_same_entry`, `random_fallbacks` et `random_exposure_delta` documentent cette limite.

Les journées sont en UTC et incluent les jours inactifs. Les résultats d’une bougie sont affectés au jour contenant la seconde précédant son horodatage terminal. Le drawdown de portefeuille porte sur le cumul net réalisé aux sorties. Le drawdown intraposition est calculé séparément. Une réentrée ou une inversion exige une nouvelle entrée dans les 24 heures. Une inversion est dite inutile quand son net est nul ou négatif. Les sorties prématurées sont celles survenues avant un franchissement qui aurait été accessible avec la sortie standard. Le potentiel `remaining` est l'excursion favorable maximale de ce maintien contrefactuel depuis la même entrée. La fraction conservée est le net divisé par ce potentiel, agrégée seulement si celui-ci dépasse 16 000. Ces diagnostics, tout comme l’écart de gain au prix cible, sont calculés après le rejeu et restent hors des états prédictifs.

## Politiques apprises avant le test

`portfolio_rl.py` ajuste deux régressions logistiques par pli, une par sens, à partir de mouvements H4 entièrement observés dans le bloc antérieur. À chaque clôture M15 disposant de 240 minutes consécutives, elles utilisent les deux probabilités du consensus et les déplacements 15 et 240 minutes. Les quatre classes du déplacement signé futur sont le retournement sous −2 000, la correction de −2 000 à moins de −500, la stabilité de −500 à moins de +500 et la continuation à partir de +500. Ce sont des définitions expérimentales. La règle liquide si le retournement est plus probable que la continuation et que le dernier déplacement de 15 minutes est défavorable. Les probabilités, coefficients, effectifs et scores de Brier multiclasse figurent dans `transition.parquet` et `transition.json`. Les horizons voisins se recouvrent.

`DelayedExit` adapte la régression de continuation `ExitPolicy` du kit. Les trajectoires journalières antérieures sont complètes et disjointes. La direction dépend des scores connus avant entrée. Douze décisions espacées de 120 minutes comparent le gain net marqué à la clôture à la continuation prédite. L'état comporte aussi le recul depuis le meilleur cours et les deux scores orientés. Le prix de remplissage retardé sert exclusivement à la récompense d’apprentissage. Après invalidation, l’état et le gain restent absorbants. La première tranche des quatre blocs croissants sert aux politiques auxiliaires. La régularisation ridge vaut 0,1. La parité avec le kit est testée lorsque prix marqué et gain réalisable coïncident. La profondeur de 24 heures et le nombre réduit de jours de calibration limitent la portée de la comparaison à l'échéance de 14 jours.

Comme en V1, les politiques discrètes DQN et PPO emploient Stable-Baselines3 et deux couches de 32 unités. Les poids V1, l’environnement à exposition continue et les coûts en ATR de V1 ne sont pas compatibles avec ce protocole. À la clôture H4, l’état décrit les deux scores, la variation horaire normalisée et la position. Une cible différente de la position courante liquide cette dernière. Il faut une décision ultérieure à plat pour entrer dans l’autre sens. Les 256 pas du profil réduit ou 2 048 pas de recherche réutilisent le bloc antérieur et ne constituent pas une preuve de convergence. Les récompenses sont les variations du net marqué, en multiples de 16 000, coût pris à l’entrée. Chaque préfixe est rejoué par le même moteur et la somme est rapprochée du grand livre final. Les états sans action, les sorties communes et les divergences sont auditables par `rl_actions.parquet`, `rl.json`, `same_exits.json` et les journaux de récompenses. L’audit recharge les deux archives de poids locales et reproduit les décisions et transactions.

## IRL et collecte masquée

`docs/SIMULATION.md` et `src/vol25/rl.py` identifient les démonstrations V1 comme celles d’une règle automatique ou d'un oracle d’apprentissage. Aucune série humaine accompagnée d’une provenance vérifiable en rejeu aveugle n’a été trouvée. Les annotations rétrospectives, les archives V1 et les exemples générés ne servent donc jamais de témoignages humains. L’IRL humaine reste **non évaluable**.

`portfolio_irl.py` présente un seul état disponible à la fois, issu du bloc antérieur `history.parquet`. Chaque session manuelle écrit un nouveau journal JSONL dans `artifacts/v2_16000/blind/`. Les touches a, v et n signifient acheter, vendre et s'abstenir, puis c et s signifient conserver et sortir. q interrompt. L’horodatage de marché indique la disponibilité et la décision simulée. L’horodatage de saisie est conservé séparément. Les entrées invalides, abstentions, interruptions et sorties avant le douzième pas restent dans le journal. Une sortie demandée mais précédée d’un stop ou de la fin de l’historique est signalée comme forcée ou incomplète. La provenance est déclarative. Le journal seul ne prouve ni l’identité ni l’absence de connaissances rétrospectives.

Le contrôle indépendant `tests/v2/test_portfolio_blind.py` rejoue chaque saisie sur la même série sans l’enregistrer à nouveau. Il rejette les horodatages, états ou décisions incompatibles, les erreurs de provenance, les liquidations de substitution et les périodes non admissibles. Il convertit en `ExitDemo` les seuls épisodes terminés par une sortie volontaire servie. Aucune donnée humaine n’est entraînée automatiquement. Le contrôle a trouvé zéro épisode compatible dans le dossier de collecte, voir `artifacts/v2_16000/portfolio_tests/collecte.log`.

Le témoin synthétique emploie le modèle du kit `CausalExitIRL` à trois états et huit dates. La transition est estimée par fréquences lissées sur les 1 500 premiers épisodes. L'évaluation réservée compte 500 épisodes nouveaux. L’imitation directe estime la fréquence conditionnelle de sortie. Le témoin d’arrêt déterministe connaît la récompense simulée. Les observations proviennent d’une politique stochastique à entropie causale maximale. Les résultats concernent les actions simulées et ne mesurent aucune rentabilité.

| Modèle | Brier sur les actions | Erreur absolue maximale des poids |
|---|---:|---:|
| Imitation directe | 0,15632 | s.o. |
| Arrêt déterministe à récompense connue | 0,26313 | s.o. |
| IRL, L2 de 0,001 | 0,15580 | 0,01079 |
| IRL, L2 de 0,05 | 0,15589 | 0,08948 |
| IRL, L2 de 0,001 et 20 % de transition uniforme | 0,15661 | 0,33998 |

Les trois optimisations convergent. Les poids s'écartent sensiblement lorsque la dynamique supposée change malgré une erreur de prévision proche. La récompense reste non identifiable en général. La graine, les transitions et les coefficients sont fournis dans `portfolio/irl_recovery.json`.

## Épreuves du profil réduit

Le premier trimestre 2022 couvre 90 jours UTC, 102 scénarios et 1 291 lignes de transactions répétant souvent les mêmes entrées. Le contrôle ne les assimile pas à des événements indépendants. Les 33 tests de `tests/v2/test_portfolio*.py` couvrent entre autres les miroirs achat et vente, le centième autour du seuil, les trous, les confirmations, les renversements, les corrections, la parité du kit, les décisions après modification du futur et les refus de démonstrations inadmissibles. Les preuves figurent dans `artifacts/v2_16000/portfolio_tests/all-tests.log` et `audit-smoke.log`.

| Stratégie | Positions | Net en unités | Exposition | Drawdown réalisé |
|---|---:|---:|---:|---:|
| Maintien du consensus, retenu en validation | 12 | −8 754,08 | 84,26 % | 31 828,20 |
| Objectif sur mêmes entrées | 12 | −1 194,37 | 60,66 % | 24 599,99 |
| Stop mobile sur mêmes entrées | 12 | −33 114,69 | 21,61 % | 33 114,69 |
| Arrêt appris sur mêmes entrées | 12 | +1 093,29 | 3,25 % | 6 180,99 |
| Arrêt appris avec réentrées | 73 | −12 353,53 | 10,34 % | 23 666,80 |
| DQN complet | 11 | +37 495,62 | 98,76 % | 40 503,56 |
| PPO complet | 16 | −12 600,19 | 88,28 % | 34 785,10 |

Quatre des douze entrées communes franchissent le seuil, une seule conserve plus de 16 000 net en maintien. Le maintien après franchissement coûte ici 7 559,71 unités cumulées face à la cible. DQN dépasse le témoin simple en solde absolu mais reste en retrait de 25,43 unités par jour face aux calendriers appariés, avec un intervalle par blocs de 28 jours de −146,87 à +84,62. Les décisions du classifieur de retournement M15 n’ont modifié aucune des douze dates de sortie standard. Les scores de Brier sont 0,72723 en vente et 0,72053 en achat. Cet essai technique ne démontre aucun avantage exploitable.

Les fichiers de référence sont sous `artifacts/v2_16000/<profil>/portfolio/`. `results.csv` et `costs.csv` rassemblent toutes les variantes par année et graine. Les dossiers `<année>/<graine>/` contiennent le grand livre `trades.parquet`, les nets journaliers `daily.parquet`, les écarts journaliers au témoin `paired_daily.parquet` et les contrôles de politiques. La colonne `mean` est l’excès net quotidien moyen sur ces calendriers. Les tests par blocs et la correction des comparaisons multiples sont dans `../evaluation/paired.csv`.
