# Sensibilité au choix des sorties du témoin annuel

**Cinq des onze écarts passent de positifs à négatifs** lorsque les signaux sont décalés et que le témoin emploie les mêmes barrières. Six restent positifs. Aucune de ces onze stratégies ne dépasse les 32 décalages et toutes ont un net simulé négatif au coût de 0,1 ATR. La forte différence observée avec le témoin initial dépend donc du calendrier et des règles de sortie retenus.

## Périmètre et protocole

La revue porte sur six méthodes, les années civiles 2023 et 2024 et les graines 42 et 137. Ces 24 bilans comprennent les onze lignes qui passent Holm au seuil de 5 % sur les 312 bilans de l’étude principale. La sélection intervient après observation des résultats. Ce contrôle descriptif conserve les conclusions du test principal et n’ajoute aucune valeur p.

Le témoin initial conserve la durée réalisée de chaque position, son sens et sa taille. Il déplace son entrée dans un intervalle contraint, puis sort à la clôture après cette durée. Le second témoin décale le calendrier des alertes de plusieurs jours entiers sur une grille UTC, avec retour au début de la même année. La minute du jour et l’ordre circulaire des signaux sont préservés. Les alertes tombant dans des trous de cotation sont perdues. La volatilité et les prix proviennent du nouveau jour.

Pour chaque année, 32 décalages distincts sont tirés sans remise parmi les jours non nuls avec la graine NumPy composée de 20261215 et de l’année. Toutes les méthodes et graines partagent ces décalages. Le simulateur habituel impose la latence d’une minute après décision, une position à la fois, une cible à 2 ATR, un stop à 1 ATR, une durée maximale de 60 minutes et un coût de 0,1 ATR par aller-retour. Le décalage zéro retrouve pour les 24 lignes le gain, le nombre de transactions et l’exposition d’origine à 10⁻⁹ près.

Les 768 simulations décalées changent les durées et les entrées admissibles. Le nombre moyen de transactions par bilan varie de −2,29 % à +6,59 % par rapport à l’original, soit des écarts compris entre −0,623 et +0,181 transaction par jour. L’exposition varie de −1,75 à +0,54 point de pourcentage. Ce témoin ne permet donc pas d’isoler l’effet causal des seules sorties. Le bouclage annuel en fait un diagnostic rétrospectif.

## Onze bilans significatifs selon le test principal

Les trois colonnes de performance sont en ATR par jour. Les écarts représentent le net observé moins le net moyen du témoin. La dernière colonne compte les décalages dont le net est strictement inférieur au net observé. Les deux règles déterministes donnent les mêmes transactions pour les deux graines, ce qui permet de regrouper les lignes. Les deux valeurs d’écart initial suivent l’ordre des graines 42 puis 137.

| Année | Méthode | Graine | Net observé | Écart initial | Écart après décalage | Décalages dépassés sur 32 |
|---|---|---|---:|---:|---:|---:|
| 2023 | `cross` | 137 | −0,072 | +0,163 | +0,015 | 21 |
| 2023 | `cross_no_M15` | 137 | −0,135 | +0,194 | −0,010 | 13 |
| 2023 | `rule_mean_reversion` | 42 et 137 | −2,519 | +1,243 / +1,258 | +0,052 | 18 |
| 2023 | `rule_rejection` | 42 et 137 | −2,347 | +0,962 / +0,994 | −0,121 | 10 |
| 2024 | `concat_no_H1` | 42 | −0,152 | +0,334 | +0,115 | 28 |
| 2024 | `rule_mean_reversion` | 42 et 137 | −2,579 | +1,105 / +1,120 | −0,022 | 13 |
| 2024 | `rule_rejection` | 42 et 137 | −2,250 | +0,781 / +0,799 | +0,010 | 15 |

Le consensus `stacking` reste déficitaire dans les quatre bilans. En 2023 les écarts face aux décalages sont de −0,008 et +0,105 ATR par jour pour les graines 42 et 137. En 2024 ils atteignent −0,024 et −0,067. L’ensemble des 24 bilans donne onze écarts positifs face aux décalages. Les répétitions déterministes entre graines et les calendriers partagés empêchent d’interpréter ces nombres comme autant de confirmations indépendantes.

## Reproduction et traces

Le calcul vérifie les empreintes des signaux de `annuel-v1` contre l’instantané `annuel-first`. Après la seconde exécution annuelle, les quatre fichiers de signaux conservent les mêmes empreintes. Les deux CSV de 312 lignes concordent après tri à 10⁻⁹ près. Trois lignes présentent des différences numériques sur les statistiques de perte prédictive, au plus 6,94 × 10⁻¹⁸. Les mesures économiques sont identiques.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv-clean/bin/python scripts/temoin_sorties.py
.venv-clean/bin/python -m pytest -q tests/test_temoin_sorties.py
```

Dans `artifacts/temoin_sorties/`, `shifts.csv` contient les 792 simulations, dont 24 contrôles sans décalage. `sensitivity.csv` donne les 24 comparaisons, le coût doublé, les changements de fréquence et les variations d’exposition. `summary.json` et `rerun.json` consignent les empreintes des deux exécutions. Les journaux `run.log` et `tests.log` accompagnent les résultats. Les neuf tests couvrent notamment les trous de calendrier, l’année bissextile, les sorties, la position unique et la vérification du décalage zéro.
