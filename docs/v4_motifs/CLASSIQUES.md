# Lot 3 • Formes H4, récurrences et contre-exemples

## Résultats des calculs de découverte

Les 30 méthodes produisent 194 familles observées distinctes au sens des identifiants méthode × groupe, hors bruit et données absentes. Des groupes de méthodes différentes peuvent décrire les mêmes fenêtres. Les taux et erreurs sur dates ultérieures sont calculés séparément dans les tableaux de validation V4.

| Longueur H4 | Banque de découverte | Test principal avec préfixe | HDBSCAN groupes | Bruit en découverte | Bruit en test | Stabilité ARI | Voisin euclidien identique au DTW toutes partitions |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3 378 | 3 750 | 5 | 1 389 | 1 523 | 0,825 | 7 841 / 8 190 |
| 10 | 3 313 | 3 515 | 2 | 1 729 | 1 810 | 0,903 | 1 958 / 7 848 |
| 20 | 3 183 | 3 047 | 2 | 1 789 | 1 669 | 0,952 | 838 / 7 180 |
| 50 | 2 814 | 1 903 | 2 | 1 899 | 1 035 | 0,942 | 743 / 5 546 |
| 100 | 2 259 | 865 | 8 | 1 403 | 201 | 0,685 | 731 / 3 753 |
| 200 | 1 343 | 101 | 13 | 375 | 0 | −0,006 | 498 / 1 724 |

Les 3 990 H4 de 2023–2024 après purge sont le dénominateur avant exigence de contexte et de suivi. La variante de 200 H4 dispose d'un support très faible, avec un groupement instable. Les 12 sélections internes de shapelets ont toutes une valeur ajustée de 1. Ces familles restent descriptives. Les 1 512 candidats disponibles et les deux sens ont été conservés.

## Calculs et disponibilité

Dossier de chaque expérience sous artifacts/v4_motifs/main/classic et artifacts/v4_motifs/wide/classic. Les temps sont des secondes UTC. Le fichier assign.parquet contient toutes les H4 pour chaque méthode, y compris −2 pour une forme indisponible et −1 pour le bruit. Les prix sont les clôtures H4 en centièmes. Chaque forme est centrée et réduite séparément, avec écart type de population et contrôle des séries constantes. Seules les dates de découverte servent de bibliothèque. Aucune cible n'est requise pour les trois familles non supervisées. Chaque histoire est soumise aux limites de son segment continu. L'ensemble d'apprentissage est partagé par les deux quarantaines et l'égalité exacte des affectations de découverte et de calibration est vérifiée.

- Matrix Profile à jointure AB exacte par lots de 128, puis DTW à coût quadratique, racine en sortie et bande de Sakoe-Chiba de quatre rangs. La dernière clôture candidate plus 20 161 minutes doit être strictement antérieure à l'ouverture du préfixe interrogé. La première date l'emporte en cas d'égalité. Le premier voisin euclidien fournit un plafond exact au DTW. La borne inférieure de Keogh et l'abandon des lignes dont toutes les solutions excèdent ce plafond conservent le minimum. Le profil complet figure dans chaque sous-dossier de longueur, fichier profiles.parquet. La distance publiée est celle du plus proche voisin chronologique. Le témoin euclidien utilise exactement les mêmes dates.
- Pour transformer les récurrences en familles, jusqu'à 12 occurrences de distance minimale par longueur et par métrique sont extraites des profils de découverte, en maintenant au moins une longueur de séparation entre les fins d'ancres. Le voisin antérieur de la requête porte le code de son ancre la plus proche dans cette métrique. Le représentant de chaque famille est le membre de découverte le plus proche de son ancre. Les 138 ancres ainsi obtenues et leurs paires figurent dans recurrences.csv. Le dictionnaire entier est défini à la fin de la découverte. Les affectations de cette période décrivent la bibliothèque et ne valent pas évaluation chronologique interne.
- HDBSCAN du kit sur les seules formes de découverte, minimum dix, avec conservation des identifiants bruts en découverte. Pour les autres partitions, on retient le médoïde le plus proche parmi les groupes à distance au plus égale au quantile 90 % de leurs distances internes au médoïde. Le code −1 est conservé sans médoïde compatible. Le fichier density.csv donne rayons et dates des centres. La stabilité est l'indice de Rand ajusté sur la portion commune après suppression d'une semaine UTC sur cinq en découverte. diagnostics.csv indique aussi l'accord du classifieur par rayon avec les groupes initiaux. Cet accord ne dépasse pas 0,68. Le rattachement est un substitut qui peut mal reproduire une densité non convexe.
- Les shapelets sont des segments de longueur L recherchés dans les min(2L, 200) dernières clôtures. Pour chaque sens, jusqu'à 64 préfixes de succès à 14 jours répartis dans le temps sont appariés à leurs plus proches échecs distincts sans chevauchement des préfixes ni suivis. Les deux segments terminaux alimentent la recherche. Les 100 et 200 H4 à la hausse n'offrent que 58 succès sur le premier pli. L'étiquette du cas source ne détermine pas le signe final de l'association.
- Le premier pli finit avant le 22 mars 2021 avec suivi intégral antérieur à cette date. Le seuil de présence est le premier quartile des distances minimales du pli initial. Le second pli de découverte exige contexte et préfixe intégralement postérieurs à la frontière. Pour chaque candidat, la covariance entre présence et succès est divisée par l'écart type de présence avec plancher 0,05. Le candidat de plus grande valeur absolue est retenu même en cas d'association négative ou très incertaine. Les cinq blocs calendaires de 56 jours donnent 32 renversements de signe, avec maximum absolu sur les candidats simultanément, puis correction de Holm sur les douze sélections. Ce contrôle interne est très peu puissant et suppose la symétrie des contributions par bloc. Les valeurs sont des diagnostics du tri de découverte. L'inférence commune ultérieure est distincte.
- Les localisations dans locations.parquet donnent l'ouverture du segment, sa dernière clôture window_end, la fin du préfixe available_at qui fixe le minimum global et la date du candidat source. Le code 0 signifie absence et le code 1 présence. La recherche examine aussi les échecs et les dates sans signal V3. Les colonnes de sélection sont dans candidates.csv. Les 128 ou 116 candidats par recherche sont la limite du budget. L'étude ne dénombre pas toutes les formes mathématiquement possibles.

## Vérifications et reprise

Les modules classic.py, classic_distances.py et classic_shapes.py sont sous src/vol25/v4. Le pilote a été validé avant la campagne. Le plan de charge initial sur 64 requêtes × 256 candidats par profondeur a estimé 10,57 secondes CPU pour les seules recherches principales, avec une enveloppe de mémoire de 10,95 Gio pour douze processus spawn. La première commande complète a pris environ 18 s sur cette allocation avec les préparations. Le journal du contrôle et les marqueurs par longueur permettent de reprendre sans répéter une longueur validée.

La banque principale présente 79 032 858 couples comparables. La borne inférieure en écarte 52 250 018. La sensibilité élargie donne 75 411 652 et 49 900 256. Par périmètre, 48 vérifications de premier voisin sur banque complète sans élagage, 48 comparaisons de distance DTW avec le kit sur sous-banque et 144 vérifications de localisation de shapelets ont réussi. Le profil euclidien a aussi été comparé au kit sur les 48 requêtes. Le rappel observé sur ces requêtes est de 100 %. La reprise a réutilisé les douze extractions et les deux publications. Les onze contrôles unitaires synthétiques sont isolés des statistiques historiques.

Commandes exécutées depuis la racine du projet.

```bash
source scripts/v4/env.sh
python -m vol25.v4.classic --profile research-v4-motifs
python -m pytest -q tests/v4/test_classic.py
python -m vol25.v4.classic --profile research-v4-motifs
```

Les preuves détaillées sont les journaux classic.log, classic_tests2.log et classic_resume.log dans artifacts/v4_motifs/logs, les fichiers coverage.csv et diagnostics.csv des deux campagnes et le dossier main/classic/control. Le premier essai du test de stabilité concentrait artificiellement tous les exemples dans une seule semaine supprimée. La grille synthétique de ce test a été corrigée pour respecter les pas de quatre heures.
