# Revue croisée du lot 3 par le lot 5

Révision des implémentations `src/vol25/v4/classic.py`, `classic_distances.py` et `classic_shapes.py`, puis contrôle indépendant des sorties `artifacts/v4_motifs/{main,wide}/classic`. Le programme `tests/v4/test_stats_audit.py` ne charge aucun module de calcul V4, du kit ou d'entraînement. La fonction `classic_audit` vérifie les archives sur les deux périmètres, avec les profondeurs H4 de 5, 10, 20, 50, 100 et 200. Les comptes figurent dans `artifacts/v4_motifs/stats/reproduction.json`.

| Vérification | Principal | Sensibilité | Constat |
|---|---:|---:|---|
| Méthodes × toutes les dates | 30 × 8 624 | 30 × 8 289 | Aucun doublon, représentants antérieurs à 2022 |
| Matrix Profile, distance et plus proche voisin par recherche exhaustive | 36 | 36 | Concordance |
| DTW avec matrice dynamique intégrale sans élagage, bande 4 | 36 | 36 | Même voisin et même coût à la tolérance numérique |
| Affectations HDBSCAN ultérieures recalculées depuis les médoïdes et rayons | 13 181 | 12 025 | Aucune divergence |
| Candidats shapelets de découverte | 1 512 | 1 512 | Paires disjointes, maturité avant le 22 mars 2021 |
| Localisations de shapelets ultérieures recalculées | 132 | 118 | Position et activation conformes |

Les 36 requêtes de chaque méthode de distance correspondent à six dates espacées par longueur. La bibliothèque complète de découverte est parcourue à chaque fois. Sur toutes les requêtes renseignées, le voisin réel `matrix_t` ou `dtw_t` et son suivi théorique de 20 161 minutes précèdent strictement le début du préfixe. Le représentant de classe `ref_t` caractérise un groupe figé après découverte. Il peut donc être postérieur à une observation interne d'entraînement. Les attributions de découverte servent à l'ajustement et les décisions évaluées n'utilisent que la bibliothèque figée.

La largeur de bande est fixée et les bornes de Keogh n'éliminent qu'un candidat dont le minorant dépasse la meilleure distance. Les 72 requêtes de revue par méthode complètent les contrôles du kit du lot 3. Elles ne constituent pas une double exécution indépendante de toutes les paires.

Le rattachement HDBSCAN hors échantillon est une approximation par rayon et médoïde. L'indice de Rand ajusté après retrait de semaines passe de 0,952 à 20 bougies à −0,00584 à 200. L'accord du substitut avec les groupes d'origine à 200 atteint seulement 0,183. Les motifs de cette profondeur restent exploratoires. Les rayons conservent le bruit. Les tirages internes de signes des shapelets utilisent cinq blocs. Tous les résultats des gagnants internes après la seconde correction de Holm sont égaux à 1. L'exploration de leurs contre-exemples reste utile, aucune séparation stable n'est établie.

La méthode des formes classiques étudie les clôtures H4 normalisées. Les 21 unités et la géométrie des chandeliers sont traitées par les autres branches. La revue n'a pas décelé de fuite temporelle dans les calculs ou les archives contrôlés. L'absence d'écart sur ces vérifications ne garantit pas tous les cas hors corpus.

## Reproduction

Depuis la racine locale, la commande suivante recalcule les vérifications, sans nouvel ajustement.

```bash
source scripts/v4/env.sh
python tests/v4/test_stats_audit.py
```
