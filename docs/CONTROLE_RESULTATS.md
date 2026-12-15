# Contrôle indépendant de la campagne recherche-v2

Le 15 décembre 2026, le relecteur des résultats a vérifié les sorties de la campagne terminée, l’exécution sur les quatre GPU et la cohérence du rapport français. Les calculs ont été faits hors ligne, sur CPU, sans ajuster les paramètres. Les indicateurs statistiques recalculés à partir des prévisions gelées respectent la tolérance de 10⁻⁸. Le rejeu des réseaux sur CPU fait l’objet d’une mesure distincte ci-dessous.

## Ce que les fichiers permettent de vérifier

Les 1 127 empreintes distinctes contrôlées correspondent aux fichiers de la campagne ou à ses entrées. Le manifeste gelé contient 722 fichiers de résultats et 55 entrées. Le journal des étapes complète cette liste. Les graphiques intégrés au HTML correspondent aux quatre fichiers PNG, les liens pointent vers des exports existants et les empreintes du code de rapport, du manifeste, des politiques et du banc matériel correspondent à la provenance enregistrée.

Le journal du planificateur indique 176 lancements supplémentaires après l’interruption. Le décompte retient une seule fin par tâche logique. On retrouve 51 variantes, deux dates de départ et deux graines, soit 204 tâches distinctes de trois époques. Chaque tâche a un fichier de poids, des probabilités normalisées de dimension attendue et une empreinte correcte. Les quatre GPU ont achevé respectivement 53, 51, 50 et 50 tâches en comptant leurs dernières fins. La durée murale entre la fin des contrôles et la fin des réseaux, interruption incluse, est de 315,11 secondes. Cela représente 2 330,65 tâches logiques par heure sur cette campagne.

## Comparaison sur les blocs courts

Le programme de contrôle du premier relecteur a été relancé sur les résultats définitifs. Les prévisions sont alignées sur toutes les décisions admissibles. Les résultats futurs sont masqués dans les tableaux d’inférence. Les voisins utilisés proviennent de l’apprentissage, leur espacement minimal atteint 93 minutes et leurs identifiants d’épisode positif ne se répètent pas. Les fréquences de famille ont été recalculées sur les cibles résolues de chaque bloc d’observation.

| Début UTC | Graine | Décisions | Résolues | Prévisions toutes méthodes | Exécutions tous scénarios |
|---|---:|---:|---:|---:|---:|
| 1er janvier 2023 | 42 | 7 188 | 6 876 | 438 468 | 2 205 |
| 1er janvier 2023 | 137 | 7 188 | 6 876 | 438 468 | 2 208 |
| 1er janvier 2024 | 42 | 7 200 | 7 140 | 439 200 | 1 994 |
| 1er janvier 2024 | 137 | 7 200 | 7 140 | 439 200 | 2 130 |

Au total, 1 755 336 distributions à trois classes et 8 537 transactions simulées ont été examinées. Les 61 modèles de prévision et les 86 scénarios utilisent les mêmes périodes. Les pertes logarithmiques, scores de Brier et précisions moyennes par sens présentent un écart maximal de 2,78 × 10⁻¹⁷ par rapport aux tableaux publiés. La reconstitution des gains nets, y compris les quatre hypothèses de coûts, diffère d’au plus 3,56 × 10⁻¹⁵ ATR.

Chaque bloc ne couvre que cinq jours calendaires. Le premier contient 26 épisodes baissiers et 40 haussiers. Le second en contient 27 et 33. Les graines réutilisent ces observations. Leur somme ne donne pas d’épisodes indépendants supplémentaires. Le seuil de 385 épisodes par sens et le nombre de jours requis pour deux blocs de sept jours ne sont pas atteints. La plus faible perte logarithmique moyenne des blocs courts, 0,6277 pour la fréquence historique, reste un constat descriptif.

## Comparaison sur années entières

Chaque variante de référence est comptée une seule fois par année. Pour chaque ensemble de poids, les résolutions maximales précèdent la coupure d’apprentissage, la marge temporelle est respectée et les fenêtres s’arrêtent au plus tard à la frontière de 2025. Les 164 bilans comprennent 243 017 exécutions sur des variantes qui se recouvrent.

Un nouveau calcul a reconstruit les 32 calendriers de chaque bilan à partir des transactions et des barres M1 de développement. Il utilise le même flux aléatoire pour vérifier que chaque appariement respecte les positions non chevauchantes, le sens, la taille et la durée. Le bootstrap a été réimplémenté avec une table explicite de fenêtres circulaires de sept jours et 20 000 tirages par bilan. Chaque valeur p a été reproduite exactement. Les bornes à 95 % et la borne simultanée diffèrent de moins de 3,11 × 10⁻¹⁵ ATR par jour. La correction de Holm recalculée donne une valeur minimale de 0,270586. La meilleure borne inférieure simultanée est nulle, pour une abstention.

Un seul bilan annuel est positif au coût conventionnel de 0,1 ATR. Aucun n’est positif à 0,2 ATR. Aucune des 82 combinaisons de configuration et de graine n’est positive les deux années. Pour les politiques évaluées en 2024, 12 projections sur 16 sont totalement abstentionnistes. Une projection nulle peut coexister avec une faible exposition dans le portefeuille continu natif.

Le témoin économique conditionne la durée à la durée observée, puis clôture à l’issue de cette durée. L’écart porte donc sur l’entrée et la sortie combinées. L’incertitude de la moyenne des 32 calendriers reste conditionnelle à ces tirages. La borne de Bonferroni à 0,05/164 repose sur environ six valeurs dans la queue empirique de 20 000 tirages. Une décision proche de cette limite justifierait davantage de réplications. Ici, l’échec du critère de gain net sur les deux années suffit à écarter les variantes de référence du protocole.

## Rejeu du détecteur sur CPU

Le script `scripts/detecteur.py` recharge les poids, les calibrateurs et le seuil gelés des 35 modèles du consensus. Il ouvre le fichier de référence après la dernière prédiction. Sur les 7 200 décisions du bloc du 1er janvier 2024, graine 42, le rejeu par lots de 128 reproduit les 207 alertes haussières, les 13 baissières, les 6 980 abstentions et les 20 colonnes de risque. L’écart absolu entre probabilités vaut 0,00000809 en moyenne et 0,000579 au maximum. Une inversion du classement hausse/baisse reste sous le seuil. Six scores de référence sont à moins de 0,000579 du seuil de 0,345190. La concordance des signaux est donc établie pour ce bloc seulement.

Une seconde inférence CPU sur les séquences archivées retrouve les probabilités du flux à 6,67 × 10⁻¹⁶ près. La recomposition à partir des probabilités archivées par réseau retrouve exactement la référence. Remplacer dans le consensus CPU les seules sorties du LSTM par celles de la campagne réduit l’écart maximal à 0,0000323. Ce contrôle localise l’essentiel du pic dans l’inférence du LSTM. Pour ce réseau, les sorties CPU sont identiques par lots de 128 et de 256, tandis que l’écart maximal entre CPU et GPU à lot identique atteint 0,00177 avant calibration. Les traces `artifacts/final_review/detector.json` et `artifacts/final_review/lstm.json` détaillent ces mesures.

## Test final et reproduction

Le manifeste réel et un manifeste artificiel portant un indicateur d’admissibilité positif ont tous deux produit un refus avec `consumed=false` dans un répertoire de contrôle isolé. La vérification des empreintes des historiques bruts n’exige aucun calcul de performance en 2025. Ces vérifications établissent le refus sur les données actuelles. Elles n’établissent pas l’existence d’une évaluation prospective admissible.

Les programmes et traces sont dans `artifacts/final_review/`. Le script de contrôle utilise `artifacts/data/review_report.py` comme module, ce qui laisse les traces précédentes intactes. La commande suivante régénère les vérifications statistiques du tableau, sans écriture dans la campagne gelée. Le contrôle complémentaire du détecteur est indépendant de cette commande.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-clean/bin/python artifacts/final_review/verify.py
```

| Trace | Vérification |
|---|---|
| `hashes.json`, `trials.json` | Empreintes, registre et affectation des cartes |
| `previous_check.json` | Scores, calendriers, voisins, familles, HTML et provenance |
| `annual.json`, `annual_errors.csv` | Bootstrap indépendant et erreurs par bilan |
| `frozen_refusal.json`, `forged_refusal.json` | Refus du test final réel et tentative de forçage |
