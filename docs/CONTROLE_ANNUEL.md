# Contrôle indépendant du rejeu annuel

Le 15 décembre 2026, le contrôle CPU de `annuel-v1` retrouve les 312 comparaisons économiques et les 244 comparaisons de perte logarithmique. **Aucun des 156 couples scénario et graine ne présente de gain net strictement positif durant chacune des deux années**, au coût de 0,1 ATR comme au coût doublé. Les onze écarts significatifs au seuil de 5 % après correction de Holm correspondent tous à une perte nette. Ils indiquent une perte moindre que celle des calendriers appariés. Huit de ces onze lignes proviennent des deux règles déterministes `rule_rejection` et `rule_mean_reversion` répétées sur les deux années et les deux graines. Les graines changent les calendriers de référence sans rendre indépendantes les observations du marché.

La plus petite valeur p économique ajustée vaut 0,0062398752. Aucune amélioration de la perte logarithmique quotidienne sur la fréquence historique n’est significative. La plus petite valeur p ajustée de cette seconde famille vaut 1. L’étude reste exploratoire. Les périodes de cinq et de quatre-vingt-dix jours déjà examinées sont incluses dans ces années de développement.

## Reproduction

Depuis la racine et avec les fichiers de la campagne présents, lancer le script sans carte graphique. Deux processus traitent les années en parallèle. Les tenseurs de probabilités sont lus par mémoire mappée, sans charger de poids de modèles.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 0-3 .venv-clean/bin/python -m pytest -q tests/test_controle_annuel.py
taskset -c 0-3 .venv-clean/bin/python scripts/controle_annuel.py
```

Le [journal de contrôle](../artifacts/verify/annuel.json) n’est remplacé qu’après succès. Vérifier le code de sortie et l’empreinte de `results.csv` avant de le réutiliser. Les six tests isolés couvrent le refus d’années hors développement, la correspondance avec des tirages explicites de blocs circulaires sur 14, 365 et 366 jours, les ex æquo de Holm, la série nulle et une altération de la moyenne.

## Couverture et ordre

| Année UTC | Graine | Clôtures M1 | Cibles résolues | Transactions simulées, tous scénarios | Retours à la date observée dans les tirages |
|---|---:|---:|---:|---:|---:|
| 2023 | 42 | 525 389 | 517 987 | 149 384 | 11 322 |
| 2023 | 137 | 525 389 | 517 987 | 157 899 | 10 840 |
| 2024 | 42 | 526 903 | 520 150 | 134 031 | 9 068 |
| 2024 | 137 | 526 903 | 520 150 | 132 873 | 9 308 |

Le total de 128 379 624 prévisions compte chaque horodatage disponible pour les 61 méthodes et les deux graines. Chaque prévision est un triplet de probabilités. Les 574 187 transactions additionnent des simulations distinctes et ne forment pas un portefeuille unique.

- Le contrôle confronte le protocole aux valeurs annoncées, recalcule la clé des trois scripts d’exécution et vérifie la signature du gel, ses fichiers et les onze sorties de chaque tâche. Les dates, graines, index de méthodes et index de scénarios sont confrontés aux fichiers correspondants.
- Le CSV suit l’ordre 2023 puis 2024 et, dans chaque année, 42 puis 137. Les 78 scénarios sont triés par nom pour chaque tâche. Les matrices de probabilités et de perte quotidienne suivent les 61 noms de prévisionnistes triés. La matrice des écarts de gain suit les 78 scénarios triés. Les colonnes de signaux sont lues par nom.
- Les clôtures M1 vont du 1er janvier à 00 h 00 inclus au 1er janvier suivant exclu. Le script reproduit les ouvertures M1 avec une journée préalable et reconstruit l’ATR de quatorze barres M15 complètes, avec réinitialisation aux ruptures. Il vérifie les cibles, les dates de disponibilité, les dates de résolution et les bornes des transactions. La période réservée à partir de 2025 reste hors champ.
- Chaque prédiction doit être finie, positive ou nulle et normalisée. Les alertes sont dérivées des seuils de janvier. Les sept variantes reprennent les signaux de l’empilement avant application des règles d’entrée ou de sortie. Les vingt diagnostics par règle et par sens sont recalculés par tâche. Le taux `false_per_day` de ces diagnostics rapporte les erreurs à 1 440 décisions résolues, tandis que `fp_jour` des prévisionnistes emploie les jours calendaires.
- Le recalcul couvre la perte logarithmique, le score de Brier, la prévalence, la précision, la précision moyenne par niveau de score, les rappels par épisode et les avances. La mesure des sept meilleures probabilités de chaque jour et de chaque sens utilise un classement rétrospectif. Les décisions non résolues sont retirées seulement après la sélection. Cette mesure ne définit pas une règle d’entrée disponible en temps réel.

## Estimations et limites

Le contrôle reconstruit les dates et prix d’entrée, les coûts, les gains, les statistiques de risque et les écarts journaliers à partir des transactions. Le coût doublé de 0,2 ATR est appliqué à transactions fixes. Chaque calendrier conserve le sens et la durée observés dans un intervalle sans chevauchement. La sortie aléatoire utilise le dernier cours de clôture de la durée appariée. Après huit nouveaux tirages infructueux en présence de ruptures ou d’une échelle indisponible, 40 538 entrées aléatoires sur 18 373 984 reprennent la date observée, soit environ 0,221 %. Ces calendriers conditionnels ne sont pas des politiques de négociation.

Pour chaque couple d’année et de graine, une matrice indépendante compte les occurrences de chaque date dans 50 000 tirages de blocs circulaires de sept jours. Le produit matriciel avec les séries quotidiennes reproduit les moyennes, les quantiles à 2,5 % et 97,5 %, la borne inférieure simultanée et les tests unilatéraux centrés. Les corrections de Holm sont recalculées séparément sur les 312 écarts économiques et les 244 écarts de perte. Le nombre fini de tirages impose un plancher de 1/50 001 pour les valeurs p brutes.

La relecture de `scripts/annuel.py` confirme la sauvegarde des probabilités et signaux avant la construction des cibles. Le contrôle réutilise le lecteur M1, le générateur de règles et le calcul de cibles du projet. Il confronte ce dernier à sa version de référence lente sur trois extraits par année. Les tests statistiques et les mesures économiques et prédictives sont recalculés indépendamment. Les contrôles d’exécution portent sur les transactions inscrites. Ils ne simulent pas une deuxième fois toutes les décisions d’entrée refusées et ne reconstituent pas l’ordre intrabougie sans ticks.

## Répétition du calcul

Le premier pilote a perdu la liaison avec ses processus après production des sorties individuelles. La reprise a produit un résumé complet des quatre tâches. Le [rapprochement des passages](../artifacts/annuel-first/parity.json) donne 38 fichiers identiques sur 44. Les matrices de probabilités, de pertes journalières et les tableaux de mesures diffèrent pour 2023 avec la graine 137 et pour 2024 avec la graine 42. Après alignement par année, graine et nom, six cellules de trois lignes du CSV diffèrent. L’écart absolu maximal vaut 6,94 × 10⁻¹⁸ sur une borne de perte. Les signaux, transactions, écarts de gain et valeurs p concordent. L’identité bit à bit des probabilités n’est donc pas établie.
