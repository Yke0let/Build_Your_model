# Volatility 25 (1s) · research · V2 et V2.1

**Développement exploratoire.** Hypothèse provisoire de 16 000 unités de prix affiché. Aucune conversion MT5 ou monétaire. Données M1 entre 2020-06-04 inclus et 2025-01-01 exclu. Les dates sont en UTC. Les réseaux utilisent cinq branches compressées et actualisent leurs scores toutes les quinze minutes. Les descripteurs des 21 unités et les décisions sont calculés à la minute. 2025 reste verrouillée. Aucun ordre réel.

**Bilan du consensus prédéfini** — 0 résultats nets positifs sur 4 essais année et graine. Sur 105 scénarios, 11 sont positifs dans tous ces essais. Parmi eux, 0 se distinguent du témoin aléatoire apparié au moins une fois après correction de Holm. Les répétitions des règles déterministes et la réutilisation des mêmes dates ne créent pas de nouveaux essais indépendants.

## Faisabilité

Les hauts et bas M1 donnent 308 jambes strictement supérieures à 16 000 au niveau 8 000, dont 157 hausses et 151 baisses. 27 extrêmes terminaux restent sans confirmation. Les retournements de 4 000, 16 000 et 3 ATR, ainsi que les variantes sur clôtures, décrivent les mêmes cours. Les additionner gonflerait les effectifs.

### Retard et potentiel sur les grandes jambes connues après coup

Le délai pivot_open part de l'ouverture de la minute extrême. Le cas confirmed attend une confirmation observable puis la première ouverture strictement ultérieure. H4 attend en plus une, deux ou trois bougies de même sens. Les retards sont en minutes ou en nombre de H4. Les entrées au-delà de l'extrême sont manquées. Les prix des mouvements et des entrées, le pourcentage et l'ATR figurent dans le catalogue et delay_cases.parquet.

| source | delay | denominator | enough | missed | unobservable | before_stop_14d | median_remaining |
|---|---|---|---|---|---|---|---|
| H4 | 1 | 308 | 111 | 0 | 0 | 111 | 12 814,5500 |
| H4 | 2 | 308 | 87 | 2 | 0 | 87 | 11 388,8550 |
| H4 | 3 | 308 | 69 | 7 | 0 | 69 | 10 330,8600 |
| confirmed | 0 | 308 | 112 | 0 | 0 | 112 | 13 723,0550 |
| pivot_open | 1 | 308 | 297 | 0 | 0 | 297 | 21 541,2000 |
| pivot_open | 5 | 308 | 283 | 0 | 0 | 283 | 21 204,5950 |
| pivot_open | 15 | 308 | 264 | 0 | 0 | 264 | 20 921,1100 |
| pivot_open | 30 | 308 | 249 | 0 | 0 | 249 | 20 513,0950 |
| pivot_open | 60 | 308 | 240 | 0 | 0 | 240 | 19 923,3000 |
| pivot_open | 240 | 308 | 189 | 0 | 0 | 189 | 17 743,5250 |
| pivot_open | 480 | 308 | 163 | 0 | 0 | 163 | 16 444,9150 |
| pivot_open | 720 | 308 | 148 | 0 | 0 | 148 | 15 829,7350 |

### Occasions depuis toutes les décisions

Une entrée a lieu à l'ouverture i+2 après clôture de i, avec une minute de latence. L'invalidation est une perte d'au moins 8 000 depuis l'entrée. La limite est de 14 jours. Les intervalles gagnants qui se recouvrent forment un épisode par transitivité et par sens. « all » regroupe l'historique continu. Chaque pli recalcule ses propres épisodes et coupe les trajectoires à sa fin. [Les 195 épisodes directionnels](episodes.csv) se réduisent à 69 groupes temporels lorsque les deux sens sont réunis. Une autre convention, maximisant le nombre de [fenêtres gagnantes disjointes](disjoint.csv) en triant par résolution croissante, en retient 413. Elle utilise le futur et peut fractionner une même tendance. L'indépendance statistique reste inconnue.

| year | side | entries | unavailable | target | adverse | expired | ambiguous | censored | episodes | episode_delay_p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| all | down | 2406712 | 191 | 540129 | 1478409 | 45935 | 0 | 342239 | 101 | 6 140,0000 |
| 2023 | down | 525324 | 65 | 94498 | 305284 | 0 | 0 | 125542 | 25 | 6 682,0000 |
| 2024 | down | 526826 | 77 | 108226 | 328279 | 42 | 0 | 90279 | 28 | 3 661,5000 |
| all | up | 2406712 | 191 | 705067 | 1313083 | 61127 | 0 | 327435 | 94 | 7 186,0000 |
| 2023 | up | 525324 | 65 | 155653 | 237199 | 3724 | 0 | 128748 | 22 | 5 662,0000 |
| 2024 | up | 526826 | 77 | 167114 | 254244 | 0 | 0 | 105468 | 31 | 5 521,0000 |

Le premier contact est résolu en priorité à l'ouverture connue. Les bornes intrabarres ne sont pas des intervalles de confiance. Incidence Aalen–Johansen sur des entrées espacées d'au moins 28 jours, sensibilité sur les cas résolus et intervalle de Wilson à 95 % sous indépendance. Les trous peuvent censurer sélectivement des trajectoires lentes.

| year | side | cohort | at_risk | aj_low | aj_high | aj_stop_low | survival | complete_rate | wilson_low | wilson_high |
|---|---|---|---|---|---|---|---|---|---|---|
| all | down | 60 | 2 | 0,4492 | 0,4492 | 0,5102 | 0,0406 | 0,4364 | 0,3137 | 0,5673 |
| 2023 | down | 14 | 0 | 0,0000 | 0,0000 | 1,0000 | 0,0000 | 0,0000 | 0,0000 | 0,3903 |
| 2024 | down | 14 | 0 | 0,1429 | 0,1429 | 0,8571 | 0,0000 | 0,1667 | 0,0470 | 0,4480 |
| all | up | 60 | 1 | 0,3123 | 0,3123 | 0,6681 | 0,0196 | 0,3036 | 0,1990 | 0,4334 |
| 2023 | up | 14 | 0 | 0,5469 | 0,5469 | 0,4531 | 0,0000 | 0,4000 | 0,1176 | 0,7693 |
| 2024 | up | 14 | 0 | 0,6786 | 0,6786 | 0,3214 | 0,0000 | 0,6667 | 0,3906 | 0,8619 |

Les excursions jusqu'à la résolution incluent la barre terminale et peuvent surestimer l'excursion réalisable. Le recul suiveur part du meilleur prix. Les succès tardifs surviennent après une expiration à 14 jours et avant 28 jours.

| side | kit_checked | late_14_to_28 | without_stop | trail_low | trail_high | censored_gap | censored_end | mfe_p50 | mae_p50 |
|---|---|---|---|---|---|---|---|---|---|
| down | 2406712 | 13948 | 716451 | 260814 | 260814 | 340191 | 2048 | 6 223,2350 | 8 019,2200 |
| up | 2406712 | 38639 | 917970 | 326301 | 326301 | 324347 | 3088 | 7 965,6150 | 8 007,9600 |

### Durées des grandes jambes sur les hauts et bas

| side | duration_p10 | duration_p50 | duration_p90 | cross_delay_p10 | cross_delay_p50 | cross_delay_p90 |
|---|---|---|---|---|---|---|
| -1 | 1 734,0000 | 3 234,0000 | 7 315,0000 | 1 102,0000 | 2 354,0000 | 4 343,0000 |
| 1 | 1 731,8000 | 4 071,0000 | 8 002,6000 | 1 083,8000 | 2 399,0000 | 4 452,8000 |

Les durées et les délais depuis la minute du pivot jusqu’au dépassement sont en minutes. Les colonnes donnent les quantiles 10 %, 50 % et 90 %.

## Détection hors apprentissage

Le consensus prédéfini réunit dix modèles. Les prédictions sont ajustées par sens sur le passé, avec une fenêtre distincte pour les seuils. Un score sans deux classes de calibration reste brut. Les règles discrètes n'ont pas de Brier. Les alertes M1 incluent les répétitions. Le rappel par épisode utilise la première alerte de bon sens encore gagnante. La précision et la courbe précision-rappel excluent les issues non résolues. « pr_auc_ap » est la précision moyenne non interpolée.

| year | seed | side | base | alerts | precision | detected | episodes | episode_recall | fp_week | brier | pr_auc_ap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2023 | 42 | down | 0,2364 | 79911 | 0,1785 | 11 | 25 | 0,4400 | 1 070,6548 | 0,2356 | 0,1930 |
| 2023 | 42 | up | 0,3925 | 40505 | 0,2031 | 8 | 22 | 0,3636 | 402,4712 | 0,2493 | 0,3419 |
| 2023 | 137 | down | 0,2364 | 78524 | 0,1731 | 12 | 25 | 0,4800 | 1 055,6000 | 0,2356 | 0,1903 |
| 2023 | 137 | up | 0,3925 | 34799 | 0,2263 | 7 | 22 | 0,3182 | 321,7699 | 0,2482 | 0,3486 |
| 2024 | 42 | down | 0,2479 | 19688 | 0,1033 | 17 | 28 | 0,6071 | 267,3962 | 0,2738 | 0,1997 |
| 2024 | 42 | up | 0,3966 | 6277 | 0,1143 | 7 | 31 | 0,2258 | 70,9945 | 0,2890 | 0,3462 |
| 2024 | 137 | down | 0,2479 | 14560 | 0,1063 | 14 | 28 | 0,5000 | 197,1093 | 0,2737 | 0,2019 |
| 2024 | 137 | up | 0,3966 | 3661 | 0,0797 | 3 | 31 | 0,0968 | 45,0219 | 0,2872 | 0,3489 |

Les deux classes de calibration sont présentes pour les modèles ajustés. Succès par bloc de calibration, toutes graines confondues sur les mêmes observations — 2023 baisse 1/573, 2023 hausse 220/525, 2024 baisse 284/534, 2024 hausse 122/621. Les effectifs très faibles rendent les probabilités instables.

## Conservation à la sortie

Coût unique de 100 unités par aller-retour, simulation OHLC. « hit_rate » désigne un dépassement pendant la position. « net_rate » mesure un résultat liquidé strictement supérieur à 16 000 après coût. « retained » est la moyenne de la fraction nette du potentiel pour les entrées offrant plus de 16 000 jusqu'au stop ou au délai, pertes incluses. Le drawdown du bilan porte sur les positions clôturées. Le temps exposé inclut les périodes perdantes. L'abstention vaut zéro.

| year | seed | trades | gross | net | net_per_day | exposure | max_drawdown | hit_rate | net_rate | retained |
|---|---|---|---|---|---|---|---|---|---|---|
| 2023 | 42 | 87 | -279 479,1500 | -288 179,1500 | -789,5319 | 0,8392 | 299 756,0700 | 0,1494 | 0,0575 | 0,4649 |
| 2023 | 137 | 87 | -277 582,1800 | -286 282,1800 | -784,3347 | 0,8402 | 295 344,8100 | 0,1609 | 0,0575 | 0,4132 |
| 2024 | 42 | 88 | -128 224,9700 | -137 024,9700 | -374,3852 | 0,7508 | 191 732,1900 | 0,1591 | 0,1136 | 0,6592 |
| 2024 | 137 | 78 | -228 903,4500 | -236 703,4500 | -646,7307 | 0,6219 | 238 117,1700 | 0,1923 | 0,0641 | 0,4089 |

### Témoins et méthodes sur les mêmes dates

Les valeurs de cette table correspondent à la première graine de chaque pli. Les dix règles reposent sur les indicateurs V1 et le moteur de liquidation commun V2. Le témoin v1_32 est une régression logistique réajustée sur la cible V2. La grille complète et les deux graines de recherche figurent dans [le livre des résultats](../../../artifacts/v2_16000/research/portfolio/results.csv).

| year | seed | name | trades | net_per_day | exposure | hit_rate | net_rate | random_net_day |
|---|---|---|---|---|---|---|---|---|
| 2023 | 42 | hazard | 91 | -545,2788 | 0,9060 | 0,1648 | 0,0659 | -554,1259 |
| 2023 | 42 | lightgbm | 46 | -338,5824 | 0,4409 | 0,1739 | 0,0652 | -356,5333 |
| 2023 | 42 | logit | 91 | -534,7619 | 0,9693 | 0,1978 | 0,0769 | -522,1967 |
| 2023 | 42 | native_32 | 74 | 422,6260 | 0,9603 | 0,2838 | 0,1892 | 459,8133 |
| 2023 | 42 | v1_32 | 76 | 234,6737 | 0,9379 | 0,2632 | 0,1316 | 183,5657 |
| 2023 | 42 | with_neighbors | 88 | -740,9702 | 0,8786 | 0,1591 | 0,0568 | -705,0434 |
| 2023 | 42 | rule_body | 80 | 598,3301 | 0,9993 | 0,3125 | 0,2000 | 622,2729 |
| 2023 | 42 | rule_wick | 90 | 67,5052 | 0,9989 | 0,1889 | 0,1111 | 87,8659 |
| 2023 | 42 | rule_engulfing | 79 | 357,9528 | 0,9984 | 0,2278 | 0,1519 | 384,7319 |
| 2023 | 42 | rule_tweezers | 71 | 719,0303 | 0,9981 | 0,3239 | 0,1831 | 752,1673 |
| 2023 | 42 | rule_double_w_m | 80 | 192,6776 | 0,9781 | 0,2625 | 0,1375 | 306,3293 |
| 2023 | 42 | rule_rejection | 82 | 267,1148 | 0,9959 | 0,2561 | 0,1341 | 270,6941 |
| 2023 | 42 | rule_compression | 72 | 362,6218 | 0,9059 | 0,2778 | 0,1528 | 491,8866 |
| 2023 | 42 | rule_breakout | 88 | 76,2975 | 0,9972 | 0,2386 | 0,1250 | 163,0244 |
| 2023 | 42 | rule_momentum | 86 | 213,5670 | 0,9981 | 0,2442 | 0,1512 | 264,6286 |
| 2023 | 42 | rule_mean_reversion | 80 | 225,8765 | 0,9973 | 0,2875 | 0,1625 | 218,6036 |
| 2023 | 42 | abstain | 0 | 0,0000 | 0,0000 | — | — | 0,0000 |
| 2024 | 42 | hazard | 81 | -315,8055 | 0,7073 | 0,1728 | 0,0988 | -370,4950 |
| 2024 | 42 | lightgbm | 0 | 0,0000 | 0,0000 | — | — | 0,0000 |
| 2024 | 42 | logit | 77 | -89,3832 | 0,7002 | 0,1429 | 0,0779 | 193,9202 |
| 2024 | 42 | native_32 | 77 | -64,4488 | 0,6625 | 0,2078 | 0,1299 | 112,8827 |
| 2024 | 42 | v1_32 | 74 | 499,0705 | 0,7453 | 0,2568 | 0,1486 | 1 125,7711 |
| 2024 | 42 | with_neighbors | 91 | -767,3230 | 0,6918 | 0,1209 | 0,0659 | -945,8295 |
| 2024 | 42 | rule_body | 83 | 813,6528 | 0,9993 | 0,2892 | 0,1446 | 854,1148 |
| 2024 | 42 | rule_wick | 94 | 591,0464 | 0,9991 | 0,2766 | 0,1489 | 613,2778 |
| 2024 | 42 | rule_engulfing | 86 | 707,4353 | 0,9981 | 0,3256 | 0,1163 | 748,7296 |
| 2024 | 42 | rule_tweezers | 88 | 565,5562 | 0,9979 | 0,2841 | 0,1705 | 603,4517 |
| 2024 | 42 | rule_double_w_m | 73 | 893,9461 | 0,9834 | 0,3973 | 0,1918 | 1 047,7518 |
| 2024 | 42 | rule_rejection | 74 | 798,3827 | 0,9968 | 0,3919 | 0,1757 | 800,1662 |
| 2024 | 42 | rule_compression | 83 | 633,1994 | 0,8993 | 0,2892 | 0,2048 | 960,8863 |
| 2024 | 42 | rule_breakout | 96 | 395,1352 | 0,9971 | 0,2500 | 0,1562 | 513,2906 |
| 2024 | 42 | rule_momentum | 82 | 811,1664 | 0,9982 | 0,2927 | 0,1951 | 870,0848 |
| 2024 | 42 | rule_mean_reversion | 76 | 773,2743 | 0,9977 | 0,3421 | 0,1842 | 773,1390 |
| 2024 | 42 | abstain | 0 | 0,0000 | 0,0000 | — | — | 0,0000 |

### Sorties sur les mêmes entrées et décisions séquentielles

| year | seed | name | trades | net_per_day | break_even | net_rate | early_exits | post_target |
|---|---|---|---|---|---|---|---|---|
| 2023 | 42 | portfolio_dqn | 1094 | -82,5328 | 72,4639 | 0,0000 | 319 | 0 |
| 2023 | 42 | portfolio_ppo | 82 | -155,0993 | -590,3811 | 0,0854 | 0 | 20 |
| 2023 | 42 | fixed_hold | 87 | -789,5319 | -3 212,4040 | 0,0575 | 0 | 13 |
| 2023 | 42 | fixed_target | 87 | -629,6518 | -2 541,6428 | 0,0000 | 0 | 0 |
| 2023 | 42 | portfolio_target | 103 | -619,3289 | -2 094,7091 | 0,0000 | 0 | 0 |
| 2023 | 42 | fixed_trailing | 87 | -240,1523 | -907,5355 | 0,0230 | 6 | 7 |
| 2023 | 42 | portfolio_trailing | 158 | -480,1780 | -1 009,2720 | 0,0316 | 11 | 13 |
| 2023 | 42 | fixed_reverse | 87 | -229,0898 | -861,1237 | 0,0460 | 7 | 6 |
| 2023 | 42 | portfolio_reverse | 10291 | -3 105,8177 | -10,1568 | 0,0004 | 1502 | 6 |
| 2023 | 42 | fixed_target_high | 87 | -629,6518 | -2 541,6428 | 0,0000 | 0 | 0 |
| 2023 | 42 | fixed_policy | 87 | 14,6977 | 161,6626 | 0,0000 | 13 | 0 |
| 2023 | 42 | portfolio_policy | 1071 | -427,9121 | -45,8337 | 0,0000 | 162 | 0 |
| 2023 | 42 | fixed_transition | 87 | -789,5319 | -3 212,4040 | 0,0575 | 0 | 13 |
| 2023 | 42 | portfolio_transition | 87 | -789,5319 | -3 212,4040 | 0,0575 | 0 | 13 |
| 2023 | 42 | fixed_time24 | 87 | -241,7362 | -914,1807 | 0,0000 | 13 | 0 |
| 2023 | 42 | portfolio_time24 | 197 | -409,4500 | -658,6256 | 0,0000 | 28 | 0 |
| 2023 | 42 | fixed_dqn | 87 | -0,3720 | 98,4392 | 0,0000 | 13 | 0 |
| 2023 | 42 | fixed_ppo | 87 | -789,5319 | -3 212,4040 | 0,0575 | 0 | 13 |
| 2023 | 42 | portfolio_selected | 10291 | -3 105,8177 | -10,1568 | 0,0004 | 1502 | 6 |
| 2023 | 137 | portfolio_dqn | 669 | -238,8591 | -30,3192 | 0,0000 | 132 | 0 |
| 2023 | 137 | portfolio_ppo | 81 | 113,0489 | 609,4178 | 0,1481 | 0 | 17 |
| 2023 | 137 | fixed_hold | 87 | -784,3347 | -3 190,5998 | 0,0575 | 0 | 14 |
| 2023 | 137 | fixed_target | 87 | -568,6487 | -2 285,7102 | 0,0000 | 0 | 0 |
| 2023 | 137 | portfolio_target | 104 | -589,0493 | -1 967,3366 | 0,0000 | 0 | 0 |
| 2023 | 137 | fixed_trailing | 87 | -260,5369 | -993,0571 | 0,0230 | 7 | 7 |
| 2023 | 137 | portfolio_trailing | 161 | -490,6487 | -1 012,3403 | 0,0311 | 13 | 12 |
| 2023 | 137 | fixed_reverse | 87 | -240,2019 | -907,7438 | 0,0345 | 9 | 5 |
| 2023 | 137 | portfolio_reverse | 9779 | -2 847,1633 | -6,2700 | 0,0004 | 1249 | 6 |
| 2023 | 137 | fixed_target_high | 87 | -568,6487 | -2 285,7102 | 0,0000 | 0 | 0 |
| 2023 | 137 | fixed_policy | 87 | -14,9720 | 37,1863 | 0,0000 | 14 | 0 |
| 2023 | 137 | portfolio_policy | 1175 | -498,0764 | -54,7216 | 0,0000 | 172 | 0 |
| 2023 | 137 | fixed_transition | 87 | -784,3347 | -3 190,5998 | 0,0575 | 0 | 14 |
| 2023 | 137 | portfolio_transition | 87 | -784,3347 | -3 190,5998 | 0,0575 | 0 | 14 |
| 2023 | 137 | fixed_time24 | 87 | -127,4962 | -434,8978 | 0,0000 | 14 | 0 |
| 2023 | 137 | portfolio_time24 | 198 | -255,7037 | -371,3730 | 0,0000 | 31 | 0 |
| 2023 | 137 | fixed_dqn | 87 | 0,7034 | 102,9510 | 0,0000 | 14 | 0 |
| 2023 | 137 | fixed_ppo | 87 | -784,3347 | -3 190,5998 | 0,0575 | 0 | 14 |
| 2023 | 137 | portfolio_selected | 9779 | -2 847,1633 | -6,2700 | 0,0004 | 1249 | 6 |
| 2024 | 42 | portfolio_dqn | 190 | 300,3967 | 678,6590 | 0,0737 | 29 | 29 |
| 2024 | 42 | portfolio_ppo | 0 | 0,0000 | — | — | 0 | 0 |
| 2024 | 42 | fixed_hold | 88 | -374,3852 | -1 457,1019 | 0,1136 | 0 | 14 |
| 2024 | 42 | fixed_target | 88 | -641,4045 | -2 567,6595 | 0,0000 | 0 | 0 |
| 2024 | 42 | portfolio_target | 111 | -456,7093 | -1 405,9065 | 0,0000 | 0 | 0 |
| 2024 | 42 | fixed_trailing | 88 | -162,8075 | -577,1314 | 0,0341 | 6 | 8 |
| 2024 | 42 | portfolio_trailing | 169 | -593,9383 | -1 186,2805 | 0,0178 | 15 | 14 |
| 2024 | 42 | fixed_reverse | 88 | -387,5229 | -1 511,7431 | 0,0795 | 4 | 10 |
| 2024 | 42 | portfolio_reverse | 961 | -783,9291 | -198,5620 | 0,0073 | 57 | 12 |
| 2024 | 42 | fixed_target_high | 88 | -641,4045 | -2 567,6595 | 0,0000 | 0 | 0 |
| 2024 | 42 | fixed_policy | 88 | -117,1964 | -387,4306 | 0,0000 | 14 | 0 |
| 2024 | 42 | portfolio_policy | 396 | -46,6527 | 56,8816 | 0,0000 | 47 | 0 |
| 2024 | 42 | fixed_transition | 88 | -341,8118 | -1 321,6264 | 0,1136 | 0 | 14 |
| 2024 | 42 | portfolio_transition | 92 | -377,2039 | -1 400,6154 | 0,1087 | 0 | 14 |
| 2024 | 42 | fixed_time24 | 88 | -114,0932 | -374,5239 | 0,0114 | 13 | 1 |
| 2024 | 42 | portfolio_time24 | 158 | -71,5050 | -65,6382 | 0,0253 | 19 | 4 |
| 2024 | 42 | fixed_dqn | 88 | -99,4475 | -313,6112 | 0,0000 | 12 | 2 |
| 2024 | 42 | fixed_ppo | 88 | -18,3604 | 23,6375 | 0,0341 | 10 | 4 |
| 2024 | 42 | portfolio_selected | 111 | -456,7093 | -1 405,9065 | 0,0000 | 0 | 0 |
| 2024 | 137 | portfolio_dqn | 143 | 236,9399 | 706,4336 | 0,0000 | 39 | 0 |
| 2024 | 137 | portfolio_ppo | 0 | 0,0000 | — | — | 0 | 0 |
| 2024 | 137 | fixed_hold | 78 | -646,7307 | -2 934,6596 | 0,0641 | 0 | 15 |
| 2024 | 137 | fixed_target | 78 | -408,3667 | -1 816,1823 | 0,0000 | 0 | 0 |
| 2024 | 137 | portfolio_target | 91 | -314,2667 | -1 163,9736 | 0,0000 | 0 | 0 |
| 2024 | 137 | fixed_trailing | 78 | -149,8073 | -602,9422 | 0,0256 | 9 | 6 |
| 2024 | 137 | portfolio_trailing | 134 | -506,6477 | -1 283,8287 | 0,0149 | 13 | 7 |
| 2024 | 137 | fixed_reverse | 78 | -406,1728 | -1 805,8879 | 0,0641 | 1 | 14 |
| 2024 | 137 | portfolio_reverse | 608 | -546,2138 | -228,8063 | 0,0082 | 13 | 14 |
| 2024 | 137 | fixed_target_high | 78 | -408,3667 | -1 816,1823 | 0,0000 | 0 | 0 |
| 2024 | 137 | fixed_policy | 78 | -74,3626 | -248,9322 | 0,0000 | 15 | 0 |
| 2024 | 137 | portfolio_policy | 329 | -194,0190 | -115,8388 | 0,0000 | 29 | 0 |
| 2024 | 137 | fixed_transition | 78 | -588,4524 | -2 661,1996 | 0,0641 | 0 | 15 |
| 2024 | 137 | portfolio_transition | 86 | -642,1909 | -2 633,0450 | 0,0581 | 0 | 15 |
| 2024 | 137 | fixed_time24 | 78 | 14,9886 | 170,3310 | 0,0000 | 15 | 0 |
| 2024 | 137 | portfolio_time24 | 128 | -125,1906 | -257,9668 | 0,0078 | 16 | 1 |
| 2024 | 137 | fixed_dqn | 78 | -3,7573 | 82,3694 | 0,0000 | 15 | 0 |
| 2024 | 137 | fixed_ppo | 78 | -621,0295 | -2 814,0614 | 0,0641 | 0 | 15 |
| 2024 | 137 | portfolio_selected | 91 | -314,2667 | -1 163,9736 | 0,0000 | 0 | 0 |

### Différence quotidienne face aux entrées aléatoires appariées

Les témoins conditionnent sur les directions et durées réalisées. Les écarts incluent les jours sans opération. Les blocs circulaires de 28 et 56 jours couvrent respectivement une et deux fois le plus long horizon. Les intervalles à 95 % sont ponctuels. Correction de Holm des tests unilatéraux calculables du profil, 20 000 tirages. Une série identiquement nulle ou trop courte reste sans test.

| year | seed | mean | lo | hi | p | holm |
|---|---|---|---|---|---|---|
| 2023 | 42 | -77,0398 | -163,8645 | 9,6631 | 0,9585 | 1,0000 |
| 2023 | 137 | -78,3331 | -159,6023 | 2,8930 | 0,9699 | 1,0000 |
| 2024 | 42 | 0,7741 | -199,2518 | 213,5138 | 0,4857 | 1,0000 |
| 2024 | 137 | -37,7639 | -229,6041 | 159,0573 | 0,6439 | 1,0000 |

Sur 978 tests calculables, 20 passent Holm à 5 %. Les graines et méthodes partagent le même historique. Une différence d'exposition, une sortie sur entrée imposée ou une différence face au hasard ne suffit pas à conclure à un gain net reproductible. Aucune rentabilité confirmée. Les coûts et la cotation restent hypothétiques. Une période inédite attestée est nécessaire. L'IRL humain reste non évaluable faute de démonstrations aveugles. Les exemples numérotés sont des tests synthétiques.

[Catalogue et tableaux interactifs](index.html) · [Familles de motifs](../../../artifacts/v2_16000/research/families/index.html) · [Voisins tabulaires](../../../artifacts/v2_16000/tab_tests/research/index.html) · [Méthode et reproduction](../../../docs/v2_16000/README.md)
