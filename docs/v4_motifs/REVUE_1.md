# Relecture indépendante du lot 1

Le lot 6 a examiné `source.py`, `scales.py`, les tables et les limites de la quarantaine. Le calcul contradictoire de `scripts/v4/atlas_review.py` utilise les intervalles V3 et les M1 admises. Il ne fait appel ni aux fonctions de production de la grille ni aux fonctions d’agrégation des bougies.

## Contrôles effectués

- Retrouver les groupes directs puis étendre les intervalles jusqu’au point fixe sans utiliser les numéros de composantes. Concordance des deux coupures entre partitions et des deux variantes d’exclusion vidéo.
- Vérifier toutes les clôtures, les ruptures de segments et le calendrier H4. Recalculer les volatilités 24 heures et 7 jours et la tendance 24 heures par les différences de logarithmes sur le passé disponible. Aucun écart au-delà de la tolérance.
- Recomposer les bornes UTC, la première ouverture et la dernière clôture de chaque bougie native. Vérifier systématiquement que W1 commence le dimanche UTC et MN au premier jour civil. Contrôler les extrêmes sur un échantillon régulier de 100 bougies par unité ou toutes les bougies si moins de 100 sont observées.
- Vérifier sur chacune des 21 unités et 6 profondeurs les masques de disponibilité et les heures de début et de fin par recherche directe dans les tableaux de clôtures. Recalculer chaque bougie partielle publiée depuis les seules M1 connues.

| Mesure | Principal | Élargi |
|---|---:|---:|
| M1 vérifiées | 2 070 198 | 1 989 844 |
| H4 présentes | 8 624 | 8 289 |
| Contextes admissibles | 5 746 | 5 536 |
| Couples ouverture / clôture | 5 847 177 | 5 620 240 |
| Couples haut / bas échantillonnés | 2 011 | 2 011 |
| Partielles recalculées | 39 061 | 37 640 |
| Masques vérifiés | 1 086 624 | 1 044 414 |

Aucune divergence détectée dans ces contrôles. Les prix de référence sont ceux de la vue M1 autorisée. Leur correspondance avec un flux de courtier réel reste invérifiable. Les hauts et bas natifs sont échantillonnés. La coupure des historiques explique la rareté des longues profondeurs hebdomadaires et l’absence de cinq mois complets consécutifs.

## Reproduction

```bash
source scripts/v4/env.sh
python scripts/v4/atlas_review.py
```

Preuve locale dans `artifacts/v4_motifs/atlas/review1.json`. La relecture ne modifie aucun fichier d’entrée.
