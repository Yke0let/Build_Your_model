# Préfixes V4, calendrier et traçabilité

## Reproduction locale

Depuis la racine, après la préparation des vues V4 et, pour la dernière commande, après le catalogue du lot 2. Exécutions vérifiées sur les deux périmètres.

```bash
source scripts/v4/env.sh
python -m pytest -q -p no:cacheprovider tests/v4/test_scales.py
python -m vol25.v4.scales --probe --workers 4
python -m vol25.v4.scales --workers 4
python -m vol25.v4.scales_events
```

Le filtre optionnel `--run main` ou `--run wide` ne traite qu’un périmètre. Le verrou du répertoire `artifacts/v4_motifs/{main,wide}/scales` protège les étapes. Les mêmes commandes reprennent après contrôle SHA-256 des entrées et des sorties. Chaque fichier est remplacé atomiquement. Attendre la fin attestée par `.checkpoints/scales.json` ou `.checkpoints/events.json` avant réutilisation. Une interruption en cours d’étape impose de recalculer cette étape. Le journal `journal.jsonl` distingue exécution et réutilisation.

## Construction des données disponibles

Le code `src/vol25/v4/scales.py` contrôle les dates et segments dans la vue V4 avant lecture des prix. Il applique également les exclusions élargies de `quarantine.json`. Une bougie M1 marquée T décrit [T − 60 s, T[. La dernière de ces minutes est observable à T. Aucune donnée S1 n’est interpolée. La fonction `native` regroupe les M1 entières et consécutives du même segment. Les bornes reprennent `vol25.data._bounds` en UTC. W1 débute le dimanche à 00 h, MN le premier jour civil à 00 h. La première bougie d’une unité dont l’ouverture précède le début du segment est incomplète et ignorée.

L’ordre des 21 unités est M1, M2, M3, M4, M5, M6, M10, M12, M15, M20, M30, H1, H2, H3, H4, H6, H8, H12, D1, W1, MN. Les profondeurs sont 5, 10, 20, 50, 100 et 200. Les indices commencent à zéro. Les heures sont en secondes Unix UTC, les prix en centièmes entiers. Les fichiers NPY sont lisibles sans objets Python avec `np.load(..., mmap_mode="r", allow_pickle=False)`.

| Sortie relative à scales | Dimensions et interprétation |
|---|---|
| `bars_{U}.npy` | Toutes les bougies complètes de U. Colonnes ouverture UTC, disponibilité UTC, O, H, L, C et segment. Toujours filtrer sur le segment et la disponibilité. |
| `{U}.npy` | [N, 200, 4] OHLC clos aux N lignes de `grid.parquet`, ordre chronologique, historique aligné à droite. Bourrage nul à gauche. |
| `available.npy`, `end.npy` | [N, 21] nombre de bougies closes depuis la coupure et disponibilité de la plus récente. |
| `mask.npy`, `start.npy` | [N, 21, 6] présence et heure de la première ouverture de chaque profondeur. Zéro si absente. |
| `partial_start.npy`, `partial_ohlc.npy`, `partial.npy` | [N, 21], [N, 21, 4] et [N, 21, 6]. Ouverture, OHLC provisoire jusqu’à T puis corps et mèches divisés par la largeur, 1 000 × log(C/O), fraction du temps écoulé, présence. La vraie ouverture et toutes les M1 jusqu’à T sont exigées. Aucun doublon à la clôture exacte. |
| `descriptors.npy`, `turn.npy` | [N, 21, 6, 28] descripteurs FP32 sur les bougies **closes** et [N, 21, 6] date du dernier changement de signe. Consulter le masque avant toute utilisation. |
| `contract.json`, `coverage.csv` | Ordres exacts des axes et colonnes, contrôles de troncature, effectifs de chaque combinaison par partition et profondeur. |

Le vecteur de `describe` résume les corps et mèches moyens et récents, la position de clôture, la tendance et les variations de prix, l’accélération et le produit des variations successives rapporté à leur énergie, les changements de signe, la compression du dernier quart, l’amplitude, l’efficacité directionnelle, les replis et rebonds et les âges des extrêmes. Les écarts sont normalisés sur le seul préfixe, largeur moyenne bornée à un centième. La première variation part de la première ouverture. Les suivantes sont des différences de clôtures. Une inversion exige deux variations consécutives de signes strictement opposés. Le dernier décalage d’inversion, en multiples de quatre heures, compare à profondeur égale l’unité à sa voisine plus fine. Il est positif si l’inversion de l’unité étudiée survient après celle de sa voisine. `lag_observed` exige deux inversions observées. Aucun ajustement ni étiquette n’intervient ici. Les niveaux et volatilités se trouvent séparément dans la grille.

## Vérifications et limites

30 tests passés. Le contrôle indépendant réagrège les durées fixes avec le pilote. Les tests couvrent le dimanche, février bissextile, les coupures de partitions, la quarantaine, la troncature, le remplacement du futur et la suppression du segment antérieur. Sur les données réelles, une décision par unité et périmètre a été recalculée en tronquant à cette décision puis avec jusqu’à 1 440 M1 futures extrêmes. OHLC, partialités, horodatages, masques et descripteurs internes sont identiques. Les liaisons entre unités utilisent ensuite seulement les deux horodatages contemporains. L’égalité du masque commun M5, H1 et H4 à profondeur 20 avec `prefix20` est vérifiée sur toute la grille.

Le petit lot de 46 080 M1 et 192 H4 a demandé environ 0,12 s de calcul séquentiel par périmètre, hors lecture et écriture. Pic du processus avec chargement de la vue complète de 586 Mio. Les projections CPU de `probe.json` sous-estiment la durée totale incluant démarrage, transferts, sorties et empreintes. Quatre processus spawn, files bornées et lectures mappées ont donné 26,69 s puis 25,17 s pour les étapes complètes.

| Périmètre | M1 | H4 interrogées | H4 complètes | Préfixe pilote train / cal / test | Branches avec au moins un cas train / cal / test |
|---|---:|---:|---:|---:|---:|
| principal | 2 070 198 | 8 624 | 8 554 | 3 183 / 1 052 / 3 047 | 115 / 113 / 108 sur 126 |
| élargi | 1 989 844 | 8 289 | 8 223 | 3 183 / 1 052 / 2 791 | 115 / 113 / 108 sur 126 |

Ces dénominateurs précèdent le filtre de contexte et de suivi. En test principal, H4 à 200 bougies couvre 101 décisions, W1 à 5 bougies en couvre 68 sur 3 990, MN aucune aux six profondeurs. Les 11 mois complets de l’ensemble de la série principale ne produisent aucune chaîne d’au moins cinq mois exploitable en test. Les fenêtres proches se recouvrent.

## Départs, reprises et entrées tardives

**Analyse rétrospective uniquement.** `src/vol25/v4/scales_events.py` joint les huit catalogues et les fenêtres du lot 2. Aucun fichier de cette étude n’entre dans la prédiction. `events.parquet` lie les identifiants des mouvements aux dates de leurs préfixes. `depart` s’arrête à l’ouverture de la minute du pivot, avant ses prix. `pivot_confirme` va jusqu’à sa confirmation. `reprise` inclut les reprises de grande amplitude ou rattachées à un grand parent. Les autres phases suivent les ouvertures simulées H4 dans la jambe. La phase tardive commence quatre heures après confirmation.

Pour une ligne d’identifiant `moment` et une unité de rang j, lire `edge, count = event_index[moment, j]` dans `event_index.npy`. Si `count >= profondeur`, la tranche de `bars_{U}.npy` est `[edge-profondeur:edge]`. Les groupes sans observations restent visibles dans `event_coverage.csv`. Chaque moyenne pondère également les fenêtres disponibles du groupe. Les colonnes signées sont orientées dans le sens **connu rétrospectivement** du mouvement.

Le principal contient 45 779 liens pour 10 899 instants dont 1 747 départs, 1 784 reprises et 26 959 liens H4 tardifs. L’élargi en compte 43 915 pour 10 423 instants. Plusieurs catalogues et phases peuvent partager un même instant. Exemple principal sur 20 H4, mode extrêmes M1 et seuil de retournement 8 000, en test. La tendance signée moyenne au départ est −0,289 pour les baisses (48 préfixes sur 69) et −0,182 pour les hausses (56 sur 76). En phase tardive elle atteint +0,516 et +0,515 (499 sur 626 et 782 sur 901). Ce contraste dépend du choix rétrospectif de la jambe. Seule l’évaluation sur grille avec témoins peut mesurer une valeur prédictive.
