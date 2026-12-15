# Revue indépendante des fenêtres de 90 jours

## Conclusion

Le contrôle du 15 décembre 2026 reproduit les 244 comparaisons de `extension-90-v1`. Un seul résultat passe le test de Holm à 5 %, pour `cross_no_H4` en 2023 avec la graine 42. Son gain disparaît avec l’autre graine et sur la fenêtre de 2024. Parmi les 122 couples méthode et graine, deux dégagent un gain net sur les deux fenêtres au coût de 0,1 ATR. Aucun ne le conserve au coût de 0,2 ATR. Ces résultats exploratoires ne justifient aucune ouverture de la période réservée de 2025.

## Intégrité et dates

Le programme de revue a comparé le condensat du plan et des deux scripts avec celui de la campagne, puis vérifié les 55 entrées, les 722 fichiers gelés, les 24 fichiers de résultats et les quatre marqueurs de fin. Le journal contient quatre tâches terminées sur quatre cartes distinctes. La concaténation des quatre tableaux Parquet et le recalcul de Holm reproduisent le CSV final.

Chaque fenêtre commence le 6 janvier à 00 h UTC, après le bloc initial de cinq jours. La borne de fin est exclue. Les deux graines partagent les mêmes observations. Les jours recoupent les études annuelles du projet. Le plan de l’extension a été établi après consultation des résultats du développement.

| Fenêtre UTC | Graine | Décisions M1 | Résolues | Transactions simulées |
|---|---:|---:|---:|---:|
| 6 janvier – 6 avril 2023 | 42 | 129 567 | 128 434 | 15 235 |
| 6 janvier – 6 avril 2023 | 137 | 129 567 | 128 434 | 17 231 |
| 6 janvier – 5 avril 2024 | 42 | 129 571 | 127 452 | 11 027 |
| 6 janvier – 5 avril 2024 | 137 | 129 571 | 127 452 | 11 269 |

Les calendriers présentent respectivement 33 et 29 minutes manquantes. Chaque modèle emploie les poids et le seuil du pli du 1er janvier de l’année correspondante. Le script de production écrit les probabilités avant de construire les cibles. Les dernières résolutions sont antérieures à la fin du bloc. La revue réutilise les prévisions individuelles archivées et recalcule les quatre combinaisons à partir des 35 composantes, sans réentraîner les réseaux.

## Contrôles de calcul

Le contrôle reconstruit l’ATR à partir des quarts d’heure complets et réinitialise ses fenêtres après les trous. Il reprend la fonction de labellisation commune et confronte 3 608 lignes à son implémentation de référence, réparties sur huit sous-fenêtres. Les deux années fournissent respectivement 539 et 543 épisodes baissiers, 594 et 592 épisodes haussiers.

Les 31 614 836 triplets de probabilités sont normalisés. La revue recalcule les pertes logarithmiques, le score de Brier, la précision moyenne par direction, les rappels par épisode, les fausses alertes et les délais. Le classement dit « budget » conserve les 630 meilleurs scores de chaque direction sur les 90 jours. Ce classement rétrospectif peut regrouper de nombreuses décisions le même jour. Sur 488 classements, 54 ne contiennent aucune cible résolue. La précision est alors manquante. Les transactions suivent uniquement le seuil gelé lorsque l’ATR est disponible.

Les 541 309 alertes produisent 54 762 transactions sur des méthodes qui se recouvrent. Le contrôle reconstitue les instants, les prix, la direction, les durées, les barrières et les gains avec une seule position à la fois. Les gains nets au coût de 0,1 ATR concordent exactement. L’écart maximal de toutes les métriques est de 5,69 × 10⁻¹⁴, arrondi par excès.

Pour chaque bilan, les 32 calendriers aléatoires conservent la direction, la taille unitaire et la durée de chaque position. Les entrées sont tirées dans des intervalles disjoints. Les contrôles rejettent les trous de cotation et les ATR indisponibles. Après huit nouveaux essais infructueux, 1 576 positions sur 1 752 384 reprennent l’entrée observée, soit 0,09 %. La sortie aléatoire se fait à la clôture après la durée réalisée. L’écart mesure donc l’effet combiné de l’entrée et de la sortie, conditionnel à des durées déjà connues. La moyenne des calendriers est fixée avant le bootstrap.

## Origine des résultats

Les gains ci-dessous sont cumulés en ATR sur 90 jours. Les colonnes de 2023 et 2024 portent sur des poids ajustés séparément avant chaque fenêtre.

| Méthode | Graine | Net 2023 à 0,1 | Net 2024 à 0,1 | Net 2023 à 0,2 | Net 2024 à 0,2 |
|---|---:|---:|---:|---:|---:|
| `cross_no_H4` | 42 | +32,75 | −14,31 | +10,95 | −20,41 |
| `transformer` | 42 | +18,63 | −4,92 | +12,63 | −15,92 |
| `siamese` | 42 | +2,63 | +9,00 | −14,67 | −13,20 |
| `bert` | 137 | +7,06 | +3,43 | −26,24 | −18,27 |

Sur les 244 bilans, 22 sont positifs à 0,1 ATR et huit à 0,2 ATR. Douze ne déclenchent aucune transaction. Le consensus `stacking` a un net négatif dans les quatre blocs. Les deux couples positifs sur les deux fenêtres ont chacun une valeur p corrigée de 1 sur chacune des fenêtres. Les 173 transactions de `siamese` en 2023 sont toutes baissières, les 222 de 2024 toutes haussières. Pour `bert` en 2023, le solde des 60 premiers jours atteint −16,15 ATR, puis les 30 derniers jours produisent +23,21 ATR.

Pour `cross_no_H4` en 2023, graine 42, les 171 positions haussières dégagent +34,27 ATR et les 47 baissières −1,53 ATR. Le gain net quotidien de +0,364 ATR se compare à −0,129 ATR pour les calendriers aléatoires, soit un écart de +0,493 ATR par jour. Le modèle sans H4, avec la graine 137, perd 48,14 ATR sur ces mêmes jours. Le test compare la variante à des entrées aléatoires. Il ne mesure pas l’effet causal du retrait de H4.

## Pourquoi les deux critères statistiques diffèrent

Les 244 séries d’écarts journaliers ont été reproduites exactement. Le bootstrap de contrôle somme des fenêtres circulaires explicites de sept jours, avec un dernier bloc de six jours. Pour les 20 000 réplications de départ, les valeurs p brutes sont identiques et l’écart maximal des bornes est inférieur à 10⁻¹⁵ ATR par jour. Quinze tests ont une valeur p brute inférieure à 0,05. Holm corrige les 244 tests de l’extension ensemble.

Le test unilatéral centré compte les moyennes rééchantillonnées au moins égales au double de l’écart observé. La borne simultanée publiée est le quantile inférieur de niveau 0,05/244 des moyennes rééchantillonnées. Ces calculs utilisent des queues opposées et deux corrections différentes. Une distribution asymétrique peut ainsi conduire à des décisions distinctes.

| 2023, graine 42 | Valeur p brute | Valeur p de Holm | Borne inférieure simultanée en ATR/jour |
|---|---:|---:|---:|
| `cross_no_H4` | 0,000050 | 0,012199 | −0,01647 |
| `transformer` | 0,001250 | 0,303735 | +0,02248 |

Pour la première ligne, aucune des 20 000 réplications ne franchit le seuil du test centré. La correction d’une unité donne 1/20 001. La seconde ligne est la seule borne simultanée positive. Aucun bilan ne satisfait les deux critères à la fois. Le quantile simultané initial repose sur environ quatre observations de queue.

## Sensibilité après observation

Ces calculs supplémentaires ciblent les deux lignes précédentes et ne modifient aucun résultat officiel. Un million de réplications sont effectuées par combinaison avec des blocs de 3, 7 et 14 jours. À sept jours, la comparaison donne les résultats suivants.

| Méthode | Calendriers | Valeur p brute | Borne simultanée en ATR/jour |
|---|---:|---:|---:|
| `cross_no_H4` | 32 d’origine | 0,000040 | −0,03129 |
| `cross_no_H4` | 2 048 nouveaux | 0,000050 | −0,05294 |
| `transformer` | 32 d’origine | 0,000920 | +0,01342 |
| `transformer` | 2 048 nouveaux | 0,000163 | +0,04697 |

Pour `cross_no_H4`, les six bornes restent négatives. Pour le Transformer, les deux bornes deviennent négatives avec des blocs de trois jours. Changer de témoins modifie aussi sa valeur p. Les témoins supplémentaires emploient la graine 20261215. Le fichier de sensibilité fournit une correction de Bonferroni sur 244 à titre indicatif. Les deux variantes ont été choisies après lecture des résultats et ces essais ne constituent aucune confirmation indépendante.

## Reproduction

Depuis la racine du projet, exécuter la commande suivante sans l’option d’optimisation Python afin de conserver les assertions.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv-clean/bin/python -u scripts/revue_extension.py
```

Les sorties sont dans `artifacts/final_review/`. Le fichier `extension.json` contient les contrôles globaux et la décomposition des résultats par sens et par période de 30 jours. `extension_errors.csv` détaille les écarts des 244 bilans et `extension_sensitivity.csv` les douze comparaisons supplémentaires. Le journal de l’exécution de revue est conservé dans `extension.log`.
