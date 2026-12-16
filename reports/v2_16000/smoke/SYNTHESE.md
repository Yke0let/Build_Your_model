# Volatility 25 (1s) · smoke · V2 et V2.1

**Développement exploratoire.** Hypothèse provisoire de 16 000 unités de prix affiché. Aucune conversion MT5 ou monétaire. Données M1 entre 2021-01-01 inclus et 2022-04-01 exclu. Les dates sont en UTC. Les réseaux utilisent cinq branches compressées et actualisent leurs scores toutes les quinze minutes. Les descripteurs des 21 unités et les décisions sont calculés à la minute. 2025 reste verrouillée. Aucun ordre réel.

**Bilan du consensus prédéfini** — 0 résultats nets positifs sur 1 essais année et graine. Sur 102 scénarios, 18 sont positifs dans tous ces essais. Parmi eux, 0 se distinguent du témoin aléatoire apparié au moins une fois après correction de Holm. Les répétitions des règles déterministes et la réutilisation des mêmes dates ne créent pas de nouveaux essais indépendants.

## Faisabilité

Les hauts et bas M1 donnent 70 jambes strictement supérieures à 16 000 au niveau 8 000, dont 31 hausses et 39 baisses. 5 extrêmes terminaux restent sans confirmation. Les retournements de 4 000, 16 000 et 3 ATR, ainsi que les variantes sur clôtures, décrivent les mêmes cours. Les additionner gonflerait les effectifs.

### Retard et potentiel sur les grandes jambes connues après coup

Le délai pivot_open part de l'ouverture de la minute extrême. Le cas confirmed attend une confirmation observable puis la première ouverture strictement ultérieure. H4 attend en plus une, deux ou trois bougies de même sens. Les retards sont en minutes ou en nombre de H4. Les entrées au-delà de l'extrême sont manquées. Les prix des mouvements et des entrées, le pourcentage et l'ATR figurent dans le catalogue et delay_cases.parquet.

| source | delay | denominator | enough | missed | unobservable | before_stop_14d | median_remaining |
|---|---|---|---|---|---|---|---|
| H4 | 1 | 70 | 30 | 0 | 0 | 30 | 14 124,3950 |
| H4 | 2 | 70 | 24 | 0 | 0 | 24 | 12 816,4650 |
| H4 | 3 | 70 | 20 | 0 | 0 | 20 | 11 192,8850 |
| confirmed | 0 | 70 | 31 | 0 | 0 | 31 | 15 000,3100 |
| pivot_open | 1 | 70 | 70 | 0 | 0 | 70 | 22 860,9450 |
| pivot_open | 5 | 70 | 69 | 0 | 0 | 69 | 22 428,2950 |
| pivot_open | 15 | 70 | 62 | 0 | 0 | 62 | 21 890,4150 |
| pivot_open | 30 | 70 | 60 | 0 | 0 | 60 | 21 516,3750 |
| pivot_open | 60 | 70 | 59 | 0 | 0 | 59 | 20 894,1850 |
| pivot_open | 240 | 70 | 48 | 0 | 0 | 48 | 19 510,9700 |
| pivot_open | 480 | 70 | 46 | 0 | 0 | 46 | 17 672,4750 |
| pivot_open | 720 | 70 | 41 | 0 | 0 | 41 | 17 406,1400 |

### Occasions depuis toutes les décisions

Une entrée a lieu à l'ouverture i+2 après clôture de i, avec une minute de latence. L'invalidation est une perte d'au moins 8 000 depuis l'entrée. La limite est de 14 jours. Les intervalles gagnants qui se recouvrent forment un épisode par transitivité et par sens. « all » regroupe l'historique continu. Chaque pli recalcule ses propres épisodes et coupe les trajectoires à sa fin. [Les 48 épisodes directionnels](episodes.csv) se réduisent à 10 groupes temporels lorsque les deux sens sont réunis. Une autre convention, maximisant le nombre de [fenêtres gagnantes disjointes](disjoint.csv) en triant par résolution croissante, en retient 96. Elle utilise le futur et peut fractionner une même tendance. L'indépendance statistique reste inconnue.

| year | side | entries | unavailable | target | adverse | expired | ambiguous | censored | episodes | episode_delay_p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | down | 654932 | 23 | 191805 | 378509 | 19106 | 0 | 65512 | 25 | 11 220,0000 |
| 2022 | down | 129599 | 1 | 31644 | 88501 | 8067 | 0 | 1387 | 5 | 7 354,0000 |
| all | up | 654932 | 23 | 166480 | 416995 | 27072 | 0 | 44385 | 23 | 7 985,0000 |
| 2022 | up | 129599 | 1 | 52850 | 65089 | 9555 | 0 | 2105 | 4 | 12 643,5000 |

Le premier contact est résolu en priorité à l'ouverture connue. Les bornes intrabarres ne sont pas des intervalles de confiance. Incidence Aalen–Johansen sur des entrées espacées d'au moins 28 jours, sensibilité sur les cas résolus et intervalle de Wilson à 95 % sous indépendance. Les trous peuvent censurer sélectivement des trajectoires lentes.

| year | side | cohort | at_risk | aj_low | aj_high | aj_stop_low | survival | complete_rate | wilson_low | wilson_high |
|---|---|---|---|---|---|---|---|---|---|---|
| all | down | 17 | 2 | 0,2353 | 0,2353 | 0,6471 | 0,1176 | 0,2353 | 0,0956 | 0,4726 |
| 2022 | down | 4 | 1 | 0,0000 | 0,0000 | 0,7500 | 0,2500 | 0,0000 | 0,0000 | 0,4899 |
| all | up | 17 | 0 | 0,2941 | 0,2941 | 0,7059 | 0,0000 | 0,3125 | 0,1416 | 0,5560 |
| 2022 | up | 4 | 0 | 0,5000 | 0,5000 | 0,5000 | 0,0000 | 0,5000 | 0,1500 | 0,8500 |

Les excursions jusqu'à la résolution incluent la barre terminale et peuvent surestimer l'excursion réalisable. Le recul suiveur part du meilleur prix. Les succès tardifs surviennent après une expiration à 14 jours et avant 28 jours.

| side | kit_checked | late_14_to_28 | without_stop | trail_low | trail_high | censored_gap | censored_end | mfe_p50 | mae_p50 |
|---|---|---|---|---|---|---|---|---|---|
| down | 0 | 6373 | 256093 | 87017 | 87017 | 64125 | 1387 | 7 564,6750 | 8 012,5900 |
| up | 0 | 22828 | 209624 | 83100 | 83100 | 42280 | 2105 | 7 147,3450 | 8 020,4500 |

### Durées des grandes jambes sur les hauts et bas

| side | duration_p10 | duration_p50 | duration_p90 | cross_delay_p10 | cross_delay_p50 | cross_delay_p90 |
|---|---|---|---|---|---|---|
| -1 | 2 481,8000 | 3 963,0000 | 8 432,8000 | 1 742,4000 | 2 940,0000 | 4 950,4000 |
| 1 | 3 026,0000 | 5 064,0000 | 7 765,0000 | 2 060,0000 | 2 786,0000 | 4 687,0000 |

Les durées et les délais depuis la minute du pivot jusqu’au dépassement sont en minutes. Les colonnes donnent les quantiles 10 %, 50 % et 90 %.

## Détection hors apprentissage

Le consensus prédéfini réunit dix modèles. Les prédictions sont ajustées par sens sur le passé, avec une fenêtre distincte pour les seuils. Un score sans deux classes de calibration reste brut. Les règles discrètes n'ont pas de Brier. Les alertes M1 incluent les répétitions. Le rappel par épisode utilise la première alerte de bon sens encore gagnante. La précision et la courbe précision-rappel excluent les issues non résolues. « pr_auc_ap » est la précision moyenne non interpolée.

| year | seed | side | base | alerts | precision | detected | episodes | episode_recall | fp_week | brier | pr_auc_ap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 42 | down | 0,2468 | 3615 | 0,1927 | 4 | 5 | 0,8000 | 226,8000 | 0,2125 | 0,2176 |
| 2022 | 42 | up | 0,4145 | 1527 | 0,6562 | 2 | 4 | 0,5000 | 40,8333 | 0,2427 | 0,4464 |

2022 · 42 · down · 27 scores sans calibration utilisable Succès par bloc de calibration, toutes graines confondues sur les mêmes observations — 2022 baisse 0/450, 2022 hausse 179/450. Les effectifs très faibles rendent les probabilités instables.

## Conservation à la sortie

Coût unique de 100 unités par aller-retour, simulation OHLC. « hit_rate » désigne un dépassement pendant la position. « net_rate » mesure un résultat liquidé strictement supérieur à 16 000 après coût. « retained » est la moyenne de la fraction nette du potentiel pour les entrées offrant plus de 16 000 jusqu'au stop ou au délai, pertes incluses. Le drawdown du bilan porte sur les positions clôturées. Le temps exposé inclut les périodes perdantes. L'abstention vaut zéro.

| year | seed | trades | gross | net | net_per_day | exposure | max_drawdown | hit_rate | net_rate | retained |
|---|---|---|---|---|---|---|---|---|---|---|
| 2022 | 42 | 12 | -7 554,0800 | -8 754,0800 | -97,2676 | 0,8426 | 31 828,2000 | 0,3333 | 0,0833 | 0,6104 |

### Témoins et méthodes sur les mêmes dates

Les valeurs de cette table correspondent à la première graine de chaque pli. Les dix règles reposent sur les indicateurs V1 et le moteur de liquidation commun V2. Le témoin v1_32 est une régression logistique réajustée sur la cible V2. La grille complète et les deux graines de recherche figurent dans [le livre des résultats](../../../artifacts/v2_16000/smoke/portfolio/results.csv).

| year | seed | name | trades | net_per_day | exposure | hit_rate | net_rate | random_net_day |
|---|---|---|---|---|---|---|---|---|
| 2022 | 42 | hazard | 13 | -229,5337 | 0,9071 | 0,2308 | 0,0769 | -447,6263 |
| 2022 | 42 | lightgbm | 6 | -345,8423 | 0,2889 | 0,1667 | 0,0000 | 113,9537 |
| 2022 | 42 | logit | 15 | -324,1544 | 0,8289 | 0,2667 | 0,1333 | -179,4986 |
| 2022 | 42 | native_32 | 13 | 162,4532 | 0,9090 | 0,3077 | 0,2308 | 300,9686 |
| 2022 | 42 | v1_32 | 17 | -1 003,1077 | 0,9105 | 0,1176 | 0,0588 | -802,2238 |
| 2022 | 42 | with_neighbors | 13 | -320,2082 | 0,7769 | 0,3077 | 0,0769 | -143,6545 |
| 2022 | 42 | rule_body | 10 | 274,4664 | 0,9997 | 0,6000 | 0,1000 | 280,3908 |
| 2022 | 42 | rule_wick | 16 | -869,2253 | 0,9990 | 0,1250 | 0,0625 | -842,1412 |
| 2022 | 42 | rule_engulfing | 15 | -505,8714 | 0,9985 | 0,2667 | 0,0667 | -483,7949 |
| 2022 | 42 | rule_tweezers | 11 | -182,3957 | 0,9996 | 0,3636 | 0,0000 | -170,9881 |
| 2022 | 42 | rule_double_w_m | 16 | -626,5824 | 0,9873 | 0,2500 | 0,0625 | -553,7364 |
| 2022 | 42 | rule_rejection | 14 | 92,2166 | 0,9986 | 0,3571 | 0,1429 | 108,6322 |
| 2022 | 42 | rule_compression | 14 | -199,6074 | 0,9128 | 0,2857 | 0,1429 | 43,7379 |
| 2022 | 42 | rule_breakout | 11 | -181,0744 | 0,9995 | 0,3636 | 0,0000 | -167,5989 |
| 2022 | 42 | rule_momentum | 11 | -357,4031 | 0,9996 | 0,3636 | 0,0000 | -338,8382 |
| 2022 | 42 | rule_mean_reversion | 11 | 383,9579 | 0,9992 | 0,4545 | 0,2727 | 372,6660 |
| 2022 | 42 | abstain | 0 | 0,0000 | 0,0000 | — | — | 0,0000 |

### Sorties sur les mêmes entrées et décisions séquentielles

| year | seed | name | trades | net_per_day | break_even | net_rate | early_exits | post_target |
|---|---|---|---|---|---|---|---|---|
| 2022 | 42 | portfolio_dqn | 11 | 416,6180 | 3 508,6927 | 0,1818 | 0 | 5 |
| 2022 | 42 | portfolio_ppo | 16 | -140,0021 | -687,5119 | 0,0625 | 1 | 4 |
| 2022 | 42 | fixed_hold | 12 | -97,2676 | -629,5067 | 0,0833 | 0 | 4 |
| 2022 | 42 | fixed_target | 12 | -13,2708 | 0,4692 | 0,0000 | 0 | 0 |
| 2022 | 42 | portfolio_target | 17 | -463,2708 | -2 352,6100 | 0,0000 | 0 | 0 |
| 2022 | 42 | fixed_trailing | 12 | -367,9410 | -2 659,5575 | 0,0000 | 4 | 0 |
| 2022 | 42 | portfolio_trailing | 28 | 39,4308 | 226,7418 | 0,1071 | 4 | 3 |
| 2022 | 42 | fixed_reverse | 12 | -229,2531 | -1 619,3983 | 0,0000 | 4 | 0 |
| 2022 | 42 | portfolio_reverse | 22 | 109,0981 | 546,3105 | 0,0000 | 6 | 0 |
| 2022 | 42 | fixed_target_high | 12 | -13,2708 | 0,4692 | 0,0000 | 0 | 0 |
| 2022 | 42 | fixed_policy | 12 | 12,1477 | 191,1075 | 0,0000 | 4 | 0 |
| 2022 | 42 | portfolio_policy | 73 | -137,2614 | -69,2264 | 0,0000 | 22 | 0 |
| 2022 | 42 | fixed_transition | 12 | -97,2676 | -629,5067 | 0,0833 | 0 | 4 |
| 2022 | 42 | portfolio_transition | 12 | -97,2676 | -629,5067 | 0,0833 | 0 | 4 |
| 2022 | 42 | fixed_time24 | 12 | 13,8177 | 203,6325 | 0,0000 | 4 | 0 |
| 2022 | 42 | portfolio_time24 | 34 | 191,0941 | 605,8374 | 0,0000 | 9 | 0 |
| 2022 | 42 | fixed_dqn | 12 | -6,7136 | 49,6483 | 0,0833 | 3 | 1 |
| 2022 | 42 | fixed_ppo | 12 | -144,4526 | -983,3942 | 0,0000 | 2 | 2 |
| 2022 | 42 | portfolio_selected | 12 | -97,2676 | -629,5067 | 0,0833 | 0 | 4 |

### Différence quotidienne face aux entrées aléatoires appariées

Les témoins conditionnent sur les directions et durées réalisées. Les écarts incluent les jours sans opération. Les blocs circulaires de 28 et 56 jours couvrent respectivement une et deux fois le plus long horizon. Les intervalles à 95 % sont ponctuels. Correction de Holm des tests unilatéraux calculables du profil, 20 000 tirages. Une série identiquement nulle ou trop courte reste sans test.

| year | seed | mean | lo | hi | p | holm |
|---|---|---|---|---|---|---|
| 2022 | 42 | -91,3295 | -391,3739 | 191,5741 | 0,7275 | 1,0000 |

Sur 119 tests calculables, 0 passent Holm à 5 %. Les graines et méthodes partagent le même historique. Une différence d'exposition, une sortie sur entrée imposée ou une différence face au hasard ne suffit pas à conclure à un gain net reproductible. Aucune rentabilité confirmée. Les coûts et la cotation restent hypothétiques. Une période inédite attestée est nécessaire. L'IRL humain reste non évaluable faute de démonstrations aveugles. Les exemples numérotés sont des tests synthétiques.

[Catalogue et tableaux interactifs](index.html) · [Familles de motifs](../../../artifacts/v2_16000/smoke/families/index.html) · [Voisins tabulaires](../../../artifacts/v2_16000/tab_tests/smoke/index.html) · [Méthode et reproduction](../../../docs/v2_16000/README.md)
