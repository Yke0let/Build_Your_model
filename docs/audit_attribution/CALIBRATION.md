# Pourquoi 1 sur 573 puis 284 sur 534 en baisse

**La calibration reflète deux courtes périodes très différentes.** Celle du pli 2023 est prise en octobre 2022. Elle n'inclut qu'un succès. Celle du pli 2024 est prise en octobre 2023. Ses 284 succès appartiennent à trois épisodes. La fréquence sur les minutes résolues des années de test est beaucoup plus proche entre années, 23,64 % puis 24,79 %. Le consensus gelé sous-estime cette fréquence en 2023 et la surestime en 2024. L'écart de calibration ne démontre aucune amélioration de la détection.

## Reproduire ou reprendre

Depuis la racine ouverte, après contrôle des archives et calcul des comptes.

```bash
source scripts/audit/env.sh
python scripts/audit/inputs.py
python -m vol25.audit.accounts
python -m vol25.audit.calibration
python -m pytest tests/audit/test_calibration.py -q -p no:cacheprovider
```

[Reconstruction des cohortes](../../src/vol25/audit/calibration.py) · [Reconstruction des tests et revue des comptes](../../src/vol25/audit/calibration_holm.py) · [Tests](../../tests/audit/test_calibration.py) · [Sorties](../../artifacts/v2_16000/audit_attribution/calibration/). L'exécution vérifie les empreintes héritées et le protocole V2.2. Les deux étapes enregistrent dans `.checkpoints/` les empreintes de leurs entrées et de leurs sorties. La seconde exécution a réutilisé les deux étapes, voir `journal.jsonl`. Le contrôleur de comptabilité exige les sorties scellées de `accounts`. Deux fils CPU pour les journaux, aucun entraînement.

## Décisions retenues

Les heures indiquent des clôtures UTC. Dans [splits.split](../../src/vol25/v2/splits.py), le bloc réservé à la calibration va du 3 octobre inclus au 2 décembre exclu de l'année précédente, soit 60 jours. Le réglage des seuils occupe les 30 jours suivants. La marge avant ce réglage retire les 40 321 dernières minutes calendaires, soit 28 jours et une minute de latence. Le bloc de 60 jours complet ci-dessous est un contrôle rétrospectif borné au début du réglage.

La baisse réussit si, depuis le prix d'ouverture de M1 i+2, le prix baisse strictement de plus de 16 000 avant de remonter de 8 000 ou plus, sous 20 160 M1. Corps et mèches sont observés à la clôture. Le premier contact à l'ouverture départage un éventuel double contact. Le statut 1 est le seul positif. Le statut 2 marque une invalidation et 0 une expiration complète. La calibration écarte les censures et ambiguïtés. Cette étiquette n'inclut aucun frais. Le gain réalisé relève du livre des transactions. Un trou interrompt l'observation et peut censurer les trajectoires lentes. Les contrôles coupent chaque suivi de test à la fin du pli. Aucune issue résolue n'atteint la borne réservée de 2025.

| Étape baissière | Pli 2023, total | Succès / résolues | Pli 2024, total | Succès / résolues |
|---|---:|---:|---:|---:|
| Toutes les M1 des 60 jours | 86 370 | 38 / 67 510 | 86 363 | 24 260 / 62 106 |
| Après marge | 46 049 | 37 / 36 431 | 46 058 | 16 931 / 36 482 |
| Après purge des deux sens | 43 939 | 37 / 34 325 | 41 578 | 16 931 / 32 006 |
| Après filtre d'issue | 34 325 | 37 / 34 325 | 32 006 | 16 931 / 32 006 |
| Première résolue puis une sur 60 | 573 | 1 / 573 | 534 | 284 / 534 |
| Année de test complète | 525 389 | 94 498 / 399 782 | 526 903 | 108 226 / 436 547 |

Sur les 60 jours, 5 puis 9 minutes n'offrent aucune barre d'entrée complète admissible. Les 18 855 puis 24 248 censures baissières comprennent 9 614 puis 19 720 suivis interrompus avant la limite et 9 241 puis 4 528 atteignant la limite. Zéro double contact ambigu à cet horizon. La purge contrôle les fins d'observation à 28 jours et retire tout groupe gagnant à 14 ou 28 jours partagé avec la marge, dès qu'un des deux sens l'exige. Les dates recalculées correspondent exactement à `splits/<année>.npz`. Quatre entrées indisponibles sont retirées dans chaque pli. Les chevauchements haussiers retirent en plus 2 106 puis 4 476 invalidations baissières. La purge fait passer la fréquence 2024 des cas résolus de 46,41 % à 52,90 %. L'essentiel du décalage existe avant ce filtre. Après purge, les 9 614 et 9 572 censures sont toutes dues à des interruptions. En supposant toutes les censures négatives puis toutes positives, les fréquences compatibles après purge vont de 0,08 à 21,96 % et de 40,72 à 63,74 %. Ces bornes de couverture n'ont aucune interprétation de confiance statistique.

[scoring.calibrate](../../src/vol25/v2/scoring.py) échantillonne les rangs 0, 60, 120, etc. dans la suite des issues résolues de chaque sens. L'écart de temps peut dépasser une heure. Sensibilité descriptive en décalant le rang initial sur les 60 valeurs possibles, sans recalibrer. En 2023, 23 décalages n'auraient donné aucun succès et 37 en auraient donné un seul. En 2024, on en compte 273 à 288 selon le décalage. En hausse, les échantillons réellement retenus ont 220 succès sur 525 puis 122 sur 621.

| Pli | Clôtures retenues en baisse UTC | Invalidations | Expirations | Groupes de succès | Poids en nombre de lignes |
|---|---|---:|---:|---:|---|
| 2023 | 04/10/2022 06 h 28 au 30/10/2022 19 h 46 | 562 | 10 | 1 | 1 |
| 2024 | 03/10/2023 00 h 00 au 31/10/2023 20 h 57 | 250 | 0 | 3 | 139, 77, 68 |

Les groupes sont les unions transitives des intervalles [entrée, résolution[ des seuls succès, reconstruits pour chaque population et chaque direction. Aucun poids correctif par épisode dans la calibration V2. Le premier groupe par taille pèse 48,94 % des positifs du pli 2024. En regroupant toutes les fenêtres résolues retenues, positives et négatives, on trouve seulement deux puis trois ensembles disjoints, avec jusqu'à 231 puis 135 fenêtres ouvertes simultanément. Ni ces ensembles ni les jours ne garantissent l'indépendance. Le volume apparent de minutes ne justifie aucun intervalle binomial naïf. Les graines réutilisent les mêmes dates.

## Niveaux, variabilité et transformation des scores

Les quantiles portent sur le prix de clôture et l'écart-type en unités de prix des 60 derniers incréments M1 de clôture, diviseur 60, calcul arrêté à la décision. Une fenêtre coupée par un trou est exclue de la seule mesure de variabilité. Les variables sont descriptives. Aucun ajustement sur le prix ou la volatilité n'a été effectué.

| Baisse | Prix P10 / médiane / P90 | Volatilité P10 / médiane / P90 | Support de volatilité |
|---|---|---|---:|
| Retenues pour 2023 | 335 440 / 346 098 / 353 113 | 103,93 / 118,19 / 133,19 | 572 / 573 |
| Retenues pour 2024 | 439 287 / 462 505 / 475 040 | 137,37 / 156,60 / 176,25 | 532 / 534 |
| Test 2023 | 416 604 / 450 448 / 491 486 | 131,90 / 152,82 / 176,06 | 523 643 / 525 389 |
| Test 2024 | 479 385 / 534 072 / 597 389 | 153,56 / 181,56 / 213,22 | 525 233 / 526 903 |

Un seuil absolu de 16 000 représente 4,62 % puis 3,46 % des deux prix médians de calibration. La volatilité en valeur absolue augmente également. Deux blocs concentrés sur quelques épisodes ne permettent pas d'isoler leurs effets du sens des trajectoires.

La chaîne V2 borne le score dans [0, 1], puis dans [10⁻⁶, 1−10⁻⁶] pour le logit. Chaque méthode hors fréquence historique et chaque sens dispose d'une transformation logistique gelée, `sigmoïde(intercept + pente × logit(score))`. L'ajustement historique utilisait une logistique pénalisée de paramètre C égal à 0,05. En cas de classe unique ou d'échantillon vide, le score reste brut. Le pli de recherche 2023 a un positif baissier, ce qui évite ce repli de justesse. Parmi dix membres du consensus, aucune pente baissière négative en 2023, puis deux et trois selon la graine en 2024. Une pente négative inverse le classement du membre. Le consensus moyen est calculé **après** les dix transformations. Les deux directions sont distinctes et leur somme n'est pas contrainte. Le seuil d'alerte est le quantile 0,99 par direction sur les 30 jours suivants, franchissement strict, conflit résolu par le plus fort score et abstention en cas d'égalité.

| Pli / graine | Moyenne brute retenue | Moyenne transformée retenue | Seuil baisse | Score moyen en test résolu | Brier brut en test | Brier transformé en test |
|---|---:|---:|---:|---:|---:|---:|
| 2023 / 42 | 0,28650 | 0,00176 | 0,001835 | 0,001764 | 0,21301 | 0,23555 |
| 2023 / 137 | 0,29890 | 0,00176 | 0,001831 | 0,001759 | 0,21956 | 0,23556 |
| 2024 / 42 | 0,26832 | 0,53184 | 0,596496 | 0,532709 | 0,20257 | 0,27378 |
| 2024 / 137 | 0,27174 | 0,53183 | 0,596265 | 0,532845 | 0,20041 | 0,27373 |

Un Brier plus faible indique moins d'erreur quadratique. L'écart descriptif est défavorable à la transformation dans les quatre lignes baissières. Les tests sont déjà connus. Aucun seuil n'a été sélectionné sur ces résultats. Les valeurs en test proviennent de [classification.csv](../../artifacts/v2_16000/research/evaluation/classification.csv), séries `uncalibrated` et `consensus`. Les scores bruts des lignes retenues viennent des tableaux `tab`, `neural` et `witness` de recherche. Les transformations proviennent de `scores/<année>/<graine>/calibration.json`, les seuils de `thresholds.json` au même endroit.

Dans le dossier de sortie, `stages.csv` détaille effectifs, fenêtres et bornes, `purge.csv` les exclusions successives, `phases.csv` la sensibilité au point de départ, `keep.csv` les 2 253 lignes et scores par graine, `episodes.csv` leurs regroupements par étape, `ranges.csv` les distributions par classe, `transform.csv` les paramètres et `bins.csv` la fiabilité apparente sur les observations de calibration. Les courbes hors échantillon du rapport sont celles de [evaluation/calibration.csv](../../artifacts/v2_16000/research/evaluation/calibration.csv).

## Famille économique V2 d'origine

[analysis.paired](../../src/vol25/v2/analysis.py) définit 127 écarts par pli et graine. Le calcul ci-dessous repart des séries `daily.parquet` et `paired_daily.parquet`. Une date sans opération vaut zéro dans les deux livres concernés lorsqu'aucune liquidation n'y a lieu. Le jour comptable est celui de la seconde précédant la sortie. Le témoin de [portfolio.matched](../../src/vol25/v2/portfolio.py) est la moyenne de 32 calendriers conservant les durées réalisées et les sens. Les calendriers de repli peuvent garder la transaction source. Ce conditionnement rétrospectif limite l'attribution au calendrier.

| Référence | Noms par pli | Lignes sur deux années, deux graines et deux blocs | Calculables | Significatives à 28 j | Significatives à 56 j |
|---|---:|---:|---:|---:|---:|
| Calendrier aléatoire apparié | 105 | 840 | 818 | 7 | 7 |
| `fixed_hold` à entrées imposées | 9 | 72 | 64 | 0 | 1 |
| `portfolio_selected` | 8 | 64 | 56 | 3 | 2 |
| `consensus` | 5 | 40 | 40 | 0 | 0 |
| Total | 127 | 1 016 | 978 | 10 | 10 |

Les cinq scénarios comparés directement au consensus sont `with_neighbors`, `common_threshold`, `uncalibrated`, `v1_32`, `native_32`. Bootstrap circulaire des différences quotidiennes sur 365 ou 366 jours, 20 000 tirages par série, même graine pour une même longueur dans le pli, dernier bloc tronqué. L'IC à 95 % est ponctuel, par les quantiles 2,5 et 97,5 %. La p-valeur **unilatérale** d'origine vaut `(1 + nombre de moyennes rééchantillonnées moins la moyenne observée au moins égales à celle observée) / 20 001`. Les 38 séries nulles sont exclues de Holm. Les 20 rejets se trouvent exactement au plancher de simulation, p = 1/20 001 et Holm = 978/20 001 ≈ 0,04890. La résolution Monte-Carlo limite leur interprétation.

| Pli / graine | Scénario | Référence | Blocs significatifs | Écart / jour | Net du scénario / jour |
|---|---|---|---|---:|---:|
| 2023 / 42 | portfolio_policy | aléatoire | 28, 56 | +763,10 | −427,91 |
| 2023 / 42 | portfolio_ppo | portfolio_selected | 28, 56 | +2 950,72 | −155,10 |
| 2023 / 42 | portfolio_trailing | portfolio_selected | 28, 56 | +2 625,64 | −480,18 |
| 2023 / 137 | fixed_trailing | fixed_hold | 56 | +523,80 | −260,54 |
| 2023 / 137 | portfolio_policy | aléatoire | 28, 56 | +772,32 | −498,08 |
| 2023 / 137 | portfolio_time24 | portfolio_selected | 28 | +2 591,46 | −255,70 |
| 2023 / 137 | portfolio_time24 | aléatoire | 28, 56 | +516,25 | −255,70 |
| 2024 / 42 | portfolio_policy | aléatoire | 28, 56 | +723,85 | −46,65 |
| 2024 / 42 | portfolio_time24 | aléatoire | 28, 56 | +611,06 | −71,51 |
| 2024 / 137 | portfolio_policy | aléatoire | 28, 56 | +432,19 | −194,02 |
| 2024 / 137 | portfolio_time24 | aléatoire | 28, 56 | +423,40 | −125,19 |

Les 20 lignes représentent 11 combinaisons distinctes année, graine, scénario, référence. Toutes les stratégies correspondantes restent déficitaires. `holm.csv` publie les 1 016 lignes et `holm_summary.csv` leur décomposition. La reproduction indépendante retrouve l'intégralité de [paired.csv](../../artifacts/v2_16000/research/evaluation/paired.csv). Les deux tailles de bloc et les deux graines partagent les dates. Les 978 tests appartiennent à l'évaluation de recherche antérieure. Le protocole fixe les familles de méthodes, coûts et blocs, sans attester une préinscription exhaustive des 127 noms. Les 8 192 randomisations de sens, les diagnostics de représentation complémentaires et les nouvelles familles bilatérales V2.2 relèvent d'analyses distinctes. Les effectifs et distributions de calibration sont descriptifs et n'ajoutent aucun test.

## Revue croisée des comptes

Le contrôleur indépendant compare toutes les colonnes originales des 78 062 lignes de recherche après attribution des identifiants physiques. Il recalcule les prix nets au centième, la latence, les deux événements stricts et les comptes de chacun des 420 livres journaliers. Sur les variantes imposées, il vérifie l'identité des entrées, des sens et des prix et reconstitue les différences au jour commun d'entrée pour les 72 lignes de contraste et la correction de Holm associée. Tous ces contrôles concordent. Les IC de la famille d'origine et ceux de la nouvelle analyse répondent à des conventions temporelles différentes. Cette revue n'établit aucun prix Bid/Ask négociable. Les six tests automatisés couvrent borne temporelle, censure au trou, ambiguïté, ordre du filtrage, dépendance des fenêtres, traitement des scores et correction multiple.

