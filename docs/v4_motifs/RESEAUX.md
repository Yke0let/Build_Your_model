# Représentations apprises et fusion de la V4

Le protocole de découverte figé se trouve dans `PROTOCOLE.md`. Tous les réseaux de ce lot sont des analyses exploratoires. Le contraste principal porte sur les motifs du pilote. Il n'y a ni sélection de la meilleure graine, ni lecture des vidéos, ni initialisation avec les poids des versions précédentes.

## Données et séparation temporelle

Chaque vue `artifacts/v4_motifs/{main,wide}/deep/inputs` provient de la grille H4 et des exports d'unités V4. Les observations sont des décisions possibles, avec ou sans impulsion future et avec ou sans signal V3. Les fenêtres discontinues portent un masque. Les bornes exactes de chaque branche sont archivées dans les tableaux `scales/start.npy`, `end.npy` et `partial_start.npy`, à croiser avec `grid.parquet` par position. Les lignes V4 de la grille, ordonnées par disponibilité UTC, déterminent le calendrier. Les deux vues doivent avoir exactement les mêmes préfixes, masques et données de découverte et de calibration avant réutilisation des poids.

`deep_data.encode` définit sur les 20 derniers chandeliers clos de chaque unité le corps signé, les mèches, la variation de clôture depuis la première ouverture et le masque. L'amplitude moyenne cumulée au rang k est bornée à un centième. La variation est divisée en plus par √k. La normalisation est causale au sein du préfixe. Les rangs relatifs des différentes unités ne représentent pas la même durée physique. Toutes les branches sont connues à la décision. La fusion ajoute les corps et mèches de la bougie en formation, son rendement logarithmique en millièmes transformé par asinh, la fraction écoulée et le masque. Cette information n'est jointe qu'après la convolution. Une branche jamais vue en découverte est maintenue nulle en projection.

Dans les deux vues, le contrôle des bornes donne 2 825 dates de découverte admissibles. À cette profondeur, H12 en possède 2 596 et D1 en possède 1 939. W1 et MN n'ont aucune fenêtre de vingt bougies closes sur ces dates. Leurs ablations en fusion mesurent seulement le rôle des partielles observées. Les autres profondeurs relèvent du lot des descripteurs. Ces effectifs décrivent le passé disponible, indépendamment des étiquettes.

## Six encodeurs

La projection additionne 21 blocs linéaires distincts puis applique quatre convolutions causales résiduelles de noyau 3 et de dilatations 1, 2, 4 et 8. La normalisation porte uniquement sur les canaux d'un même rang. La représentation finale a 32 dimensions et une norme unitaire hors vecteur nul. Aucune augmentation ne franchit la décision.

| Méthode | Ajustement en découverte |
|---|---|
| `ae` | Reconstruction des 20 × 21 × 4 valeurs avec masque et goulot de 32 dimensions. Aucune issue. |
| `ts2vec` | Deux découpes contiguës des rangs 1–16 et 5–20, masquage aléatoire de 35 %, contraste hiérarchique temporel et inter-exemples sur la partie commune. Réutilisation de `vol25.discovery_models.hierarchy`. Aucune issue. |
| `siamese` | Poids partagés et couche de similarité sur les écarts absolus. Perte logistique équilibrée sur une paire positive et une négative par ancre retenue. |
| `triplet` | Même ancre et mêmes voisins, perte à marge euclidienne 0,3. |
| `supcon` | Contraste supervisé InfoNCE avec un positif et un négatif difficile par ancre, température 0,15. |
| `fusion` | Lecture des rangs moyen et final avec les partielles. Perte logistique à deux sorties, hausse et baisse. Un double succès est autorisé. |

Les réseaux supervisés voient uniquement les suivis de découverte complets, dans les deux sens. La lecture des cibles d'apprentissage est filtrée avant 2022. Les dates sans suivi complet demeurent disponibles pour l'apprentissage auto-supervisé et pour la projection si leur passé suffit. La banque de `deep_data.mine` utilise toutes les classes du couple (hausse, baisse). Pour chaque ancre, une recherche euclidienne exacte par blocs choisit la forme la plus proche de même couple puis celle de couple différent. Chaque voisin doit avoir une période disjointe de l'ancre, depuis sa première bougie utilisée jusqu'à la fin de sa fenêtre de suivi incluant la latence. Les deux voisins d'une même ancre peuvent se recouvrir entre eux. Les ancres sans l'une des classes requises sont comptées. Les ancrages, voisins, étiquettes et origines sont dans `inputs/pairs.parquet`. Des fenêtres H4 voisines restent dépendantes entre observations.

Deux graines 42 et 137, AdamW avec taux 0,002, lots de 128 et 12 époques fixes. Les familles sont constituées par 12 centres euclidiens ajustés sur les représentations de découverte, cinq initialisations. Le représentant est l'observation de découverte la plus proche du centre parmi les observations qui lui sont affectées. Le retrait et la conservation individuelle de chaque unité utilisent la fusion graine 42 et recalculent les centres de découverte pour cette projection particulière. Il s'agit de 42 ablations à poids gelés. Elles sondent la sensibilité à une entrée manquante et ne mesurent pas l'effet d'un réentraînement sans cette entrée. Une branche isolée absente rend la ligne indisponible. Le score commun et sa politique de repli sont gérés séparément par l'évaluateur.

## Preuves et reprise

Dans `artifacts/v4_motifs/main/deep`, `models/*/training.json` donne la perte par époque, le débit et la mémoire GPU. `state/*/epoch.pt` conserve poids, optimiseur, générateurs et empreinte des entrées. L'ordre des lots est déterministe par graine et époque. Le journal et les marqueurs de `Campaign` V2 protègent contre les doublons et les fichiers incomplets. Un seul processus de calcul par GPU, démarré en mode spawn, exécute un sous-ensemble déterministe des douze tâches. La charge de projection est d'abord mesurée sur un lot artificiel distinct de 256 lignes dans `benchmark.json`. Les inférences de référence emploient des poids entraînés en FP32, convertis en double précision sur CPU. Les variantes FP32 et BF16 sur GPU emploient les mêmes poids et les mêmes centres. La référence CPU64 décide de **toutes** les affectations publiées. La comparaison de précision concerne l'inférence sur des entrées déjà encodées au format float32, sans réentraînement en double précision.

Chaque vue publie les fichiers suivants.

* `assign.parquet` contient l'instant UTC, la méthode, le groupe, la distance et l'instant du représentant. La valeur -2 signale l'indisponibilité. Les deux sens partagent ces appartenances.
* `summary.json`, `parity.csv` et `results/*/parity.json` indiquent les volumes, les divergences de décisions, les distances aux frontières, les petits groupes et le débit par précision. `stability.csv` donne l'indice de Rand ajusté entre les graines sur les appartenances de test.
* `results/*/embedding.npy` et `centres.npy` préservent les représentations principales et tous les centres. Les indices correspondent à `deep_families.variants`.
* `knn.csv` compare les erreurs quadratiques par sens et partition à la forme brute, sans test ni sélection. Même jeu de sept plus proches voisins exacts en taille de banque, budget et calendrier, avec les identifiants de chaque voisin dans `raw.parquet` et `results/*/knn.parquet`. Les scores représentent la moyenne des sept étiquettes de découverte.
* Les comparaisons au contexte, aux groupes simples et aux témoins du protocole utilisent les tables de validation communes. Les exemples voisins ne constituent aucune preuve prospective.

Depuis la racine du projet, l'étape historique est bloquée par `authorize` jusqu'à validation du pilote et des empreintes. La dernière commande sert également à reprendre une interruption.

```bash
source scripts/v4/env.sh
python -m pytest -q -p no:cacheprovider tests/v4/test_deep.py
python -m vol25.v4.deep --profile research-v4-motifs
```

Le contrôle artificiel comporte treize tests. Il vérifie notamment, pour chacun des six réseaux sur CPU, l'égalité exacte de tous les poids finaux entre deux époques continues et une reprise après la première. Les tests couvrent aussi le remplacement et la troncature du futur, le masquage d'une unité, le verrouillage du profil, la recherche des négatifs proches, la séparation des cibles, les centres figés et la projection des 43 variantes de fusion de graine 42. Les résultats artificiels n'entrent dans aucune mesure historique.

