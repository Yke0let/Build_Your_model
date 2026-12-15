# Impulsions et règles de chandeliers

La source métier locale est le cahier des charges, sections 3 à 5. L’inventaire initial ne contenait aucun script témoin, document de réflexion supplémentaire ou image annotée. Les exemples de configurations sont des hypothèses de recherche.

## Reproduire l’étude

Dans l’environnement installé à la racine, exécuter les commandes suivantes.

```bash
python -m vol25.events
python -m pytest -q tests/test_events.py tests/test_rules.py
```

La première commande lit `configs/events.json`, prend 2022 pour le quantile et les appariements, puis calcule les résultats sur les ouvertures M1 de 2023. Elle écrit dans `artifacts/quant`. La chaîne intégrée `python -m vol25 prepare` utilise les paramètres principaux de `configs/protocole.json`.

## Table des décisions et étiquettes

Une ligne correspond à chaque clôture M1 disponible. L’identifiant est l’heure Unix de décision en secondes, pour le seul instrument et la seule cadence du protocole. Pour la barre d’indice i, la décision se situe à son ouverture plus 60 secondes. La première ouverture strictement postérieure est celle d’indice i+2. Toute minute manquante entre décision, entrée et résolution invalide la trajectoire concernée. La cible se fonde sur le niveau OHLC exporté, sans spread hypothétique. Les frais sont appliqués dans la simulation.

`labels` évalue séparément chaque sens à partir de cette ouverture. La référence initiale est l’ATR moyen des quatorze M15 clôturées, figé à la décision. La cible est deux ATR. Une excursion défavorable d’un ATR ou un recul d’un ATR depuis le meilleur niveau atteint invalide le sens. Les horizons sont de 30, 60 et 240 minutes, comptés dès la minute d’entrée. L’ouverture de chaque minute est traitée avant les extrêmes. Si l’ordre des extrêmes peut changer l’issue, la trajectoire reste incertaine. Cela inclut un recul possible depuis un niveau juste inférieur à l’objectif dans la minute où celui-ci est atteint. Un échec ultérieur certain lève l’incertitude sur le succès.

| Champ | Interprétation |
|---|---|
| `y` | +1 pour hausse propre, −1 pour baisse propre, 0 si échec des deux directions, manquant sinon |
| `status` | up, down, neutral, ambiguous, simultaneous, gap, censored ou invalid |
| `up_reason` et `down_reason` | objectif, limite adverse, recul, expiration, ambiguïté ou donnée insuffisante |
| `label_end` | dernière résolution des deux directions, à la clôture de la barre concernée |
| `up_minutes` et `down_minutes` | nombre de barres jusqu’à la résolution du sens, toutes causes confondues |
| `*_mfe`, `*_mae`, `*_pullback` | amplitudes de prix. Les extrêmes de la dernière barre donnent des bornes supérieures si leur ordre est inconnu |
| `hard_negative` | cas neutre ayant atteint au moins 75 % de l’objectif avant invalidation par recul ou limite adverse, à la résolution M1 |
| `episode_id` | début de la première position du groupe de succès de même direction dont les intervalles se chevauchent par transitivité, −1 ailleurs |

Pour les métriques par épisode, l’identifiant est calculé dans l’ordre temporel. Un intervalle commence à l’entrée et se termine, borne exclue, à la résolution. La fin de série laisse la cible manquante si un sens n’a pu être résolu. Les cibles censurées restent dans la couverture. Le test synthétique de stagnation distingue leur statut d’un résultat neutre. Les configurations non standard autorisant les deux objectifs déclenchent le statut `simultaneous`.

`partitioned_labels` ajoute uniquement au générateur de cibles les H+1 lignes de contexte futur nécessaires. Il retire le recouvrement avant de reformer les groupes. `reference=True` active une implémentation Python examinant des ordres d’extrêmes distincts. Les tests manuels et le test de partition vérifient la concordance avec le noyau Numba.

## Catalogue rétrospectif

`catalogue` suit les clôtures en cherchant un mouvement initial d’au moins un seuil de recul, puis le meilleur extrême et le premier retournement de ce même seuil depuis l’extrême. La référence est fixée au pivot de départ. Le retournement termine un mouvement et initialise la recherche inverse à partir du sommet ou creux atteint. Un trou coupe l’épisode. Le champ `confirmed_at` est absent si le retournement n’est pas encore observé.

Chaque départ glissant du pivot au pic est évalué à chaque horizon, avec son propre seuil de départ et une fin plafonnée au pic. Les fenêtres imbriquées du même segment et du même sens sont condensées en une ligne. `hits_H` dénombre les départs réussis et `excursion_H` conserve leur excursion maximale, tous départs inclus. `start_index`, `peak_index` et `end_index` renvoient à la trame d’entrée. La clé du catalogue est l’heure de clôture du pivot. Cette clé est propre au catalogue. Les liens avec les décisions utilisent le temps et le sens.

La vitesse est la variation absolue par minute. L’accélération compare les vitesses orientées des deux moitiés, divisées par la moitié de la durée. La volatilité préalable utilise les 30 variations logarithmiques antérieures. L’efficacité de Kaufman est l’amplitude divisée par la somme des variations absolues. Le recul maximal est calculé séparément sur les clôtures du départ au pic. Le rendement logarithmique conserve son signe. Les instantanés de `snapshots` utilisent la dernière clôture avant la barre du pivot et celles situées 5, 15 et 60 minutes plus tôt. Une jointure exacte laisse les données absentes manquantes. Ils ne constituent jamais un filtre des décisions.

Exemple de consultation locale des faux départs haussiers avec précurseurs associés.

```python
import pandas as pd
episodes = pd.read_parquet("artifacts/quant/swings.parquet")
selection = episodes.query("direction == 1 and family == 'failed_breakout'").nlargest(20, "speed")
avant = pd.read_parquet("artifacts/quant/snapshots.parquet")
print(selection[["episode_id", "start_time", "amplitude", "speed"]].merge(avant, on="episode_id"))
```

## Règles et mesures

Les règles signées sont calculées sur les seules clôtures connues. Corps et mèches sont divisés par la hauteur de la bougie, avec silence si la hauteur est nulle. Avalement et pince comparent deux corps et deux extrêmes. Les configurations M/W exigent deux extrêmes proches dans deux fenêtres disjointes puis le franchissement de la ligne intermédiaire. Le rejet et la rupture utilisent le canal des 20 minutes précédentes. La compression porte sur cinq minutes. Le momentum compare le mouvement à cinq minutes à la hauteur moyenne, et le retour à la moyenne utilise le score centré-réduit sur vingt observations antérieures. Une interruption réinitialise les conditions de profondeur. Les paramètres de `RuleConfig` et `Scale` se sérialisent en JSON.

Dans `artifacts/quant/results.json`, 525 389 ouvertures de 2023 donnent les mesures suivantes.

| Horizon ATR | Décisions résolues | Hausses | Baisses | Groupes de succès | Négatifs difficiles |
|---|---:|---:|---:|---:|---:|
| 30 min | 518 410 | 14 872 | 14 365 | 3 168 | 10 992 |
| 60 min | 517 986 | 51 986 | 51 185 | 4 661 | 58 465 |
| 240 min | 517 931 | 72 275 | 72 040 | 4 778 | 91 815 |

Le calendrier de cette étude est défini par les ouvertures. L’étude longue retient les **décisions** de l’année civile et conserve le contexte de la minute précédente. Les résultats aux frontières peuvent différer d’une décision. La couverture à 60 minutes est de 98,59 %. Le seuil relatif de 0,1 % donne 15 119 ambiguïtés, contre zéro sous le seuil ATR sur cet échantillon. Le quantile 60 % des ATR de 2022 donne 5 768 groupes à 60 minutes. La conversion en points reste bloquée faute de spécification vérifiée. Le mode points exige explicitement la taille du point.

Le catalogue 2023 contient 4 349 mouvements impulsifs, 2 373 faux départs assez amples, 3 366 mouvements sous le seuil et 14 segments inachevés sans succès observé. Les 106 002 appariements de `training_pairs.parquet` sont des exemples de diagnostic issus de 2022. On recherche parmi 64 échecs voisins en distance euclidienne après standardisation, avec séparation supérieure à 240 minutes. Cette distance ne quantifie aucune probabilité.

Les résultats détaillés des dix règles, dans les deux sens, figurent dans `artifacts/quant/rules.csv`. Exemple pour le corps haussier, 88 330 signaux évaluables dont 79 516 faux signaux, soit environ 221 par 1 440 minutes résolues. Cette fréquence ne mesure aucun gain après frais. Sur les 5 000 premières lignes de 2023, la vérification de parité a pris environ 1,22 s pour la référence Python et 0,0045 s pour le noyau déjà compilé. Il s’agit d’une mesure ponctuelle.
