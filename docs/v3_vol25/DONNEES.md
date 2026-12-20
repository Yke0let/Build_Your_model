# Source et disponibilité en V3

Les fichiers indiqués ici sont dans [artifacts/v3_vol25/data](../../artifacts/v3_vol25/data). Cette couche prépare des observations. Les règles de portefeuille et les résultats financiers sont séparés.

## Horloges et limites

Les exportations M1 et H4 encodent l’ouverture en secondes Unix et portent un champ datetime UTC. L’audit V2 conservé dans `clock.json` n’a relevé aucune discordance de ces horloges. Le serveur de la vidéo n’a pas de métadonnée indépendante. La transcription est interprétée en UTC, bougies datées à l’ouverture, sans recherche de décalage par optimisation. La H4 du 29 décembre 2023 à 12 h est verte de 443 762,90 à 446 594,35. Son haut de 447 015,91 est à 2,44 du curseur initial. À 16 h, cette clôture devient disponible. La première référence d’exécution simulable selon la convention d’une minute de délai est l’ouverture de 16 h 01 à 446 756,79 avant coûts.

La table `marks.csv` distingue 13 repères et note le conflit entre la voix « lundi 4 janvier » et le curseur du lundi 8. Les rôles BC et CD se rapportent aux deux mouvements voisins. `openings.csv` distingue ouverture et clôture pour chaque repère, soit 26 hypothèses couvrant 23 instants. `possible_send` et `possible_fill` sont conditionnels à une décision d’agir. Le prix `reference_open_after` est réservé à l’examen rétrospectif. `clocks.csv` montre les écarts signés aux fourchettes des bougies datées selon les deux conventions. Plusieurs niveaux sont hors fourchette, dont la fin B à 2 640,73 au-dessus du haut de la bougie pointée. Les jonctions gardent les niveaux distincts des vidéos.

| Fenêtre de la règle | Intervalles | H4 complètes | Écart signé du curseur | Minutes absentes |
|---|---:|---:|---:|---:|
| A1 → B1 | 11 | 11 | −21 699,76 | 0 |
| B1 → BC1 | 160 | 158 | +111 658,22 | 12 |
| BC2 → CD1 | 11 | 11 | −22 318,44 | 0 |
| BC2 → CD2 | 12 | 12 | −22 318,44 | 0 |
| CD1 → D1 | 37 | 35 | +45 633,23 | 8 |

`rulers.csv` compte les intervalles de gauche incluse à droite exclue. La [planche des mouvements](../../artifacts/v3_vol25/data/movements.svg) révèle aussi la bougie du dernier repère. Le 31 décembre, la rouge de 04 h se termine à 08 h. Les deux moments sont examinés séparément. Les intervalles du tableau ne déterminent aucune durée de position.

## Reconstitution intégrale

Le manifeste V2.2 vérifie les empreintes SHA-256 des sources V2. Le filtre Parquet sur `research/bars.parquet` exige `time < 1735689540`. La dernière M1 retenue s’ouvre le 31 décembre 2024 à 23 h 58 UTC et se clôt à 23 h 59. Tous les tableaux natifs sont limités avant lecture de leurs valeurs par cette même contrainte de disponibilité. Le premier instant d’ouverture est le 4 juin 2020 à 00 h UTC. `availability.json` et `gaps.csv` comptent 2 406 903 M1 admissibles, zéro doublon, 98 lacunes et 776 minutes manquantes, dont 73 consécutives au maximum. Chaque OHLC est représentable en centièmes de prix. Le seuil strict porte sur 1 600 000 centièmes. Point MT5, pas contractuel, conversion monétaire et données S1 restent indisponibles.

`coverage.csv` compare chaque unité des archives gelées à une reconstruction indépendante par blocs calendaires sur toutes les M1. La semaine commence dimanche UTC et le mois suit le calendrier civil. Aucun écart sur les OHLC complètes, les géométries, âges et masques disponibles, ni sur les six champs partiels des vingt unités supérieures à M1. Une lacune invalide le suffixe du bloc courant. Une unité partielle n’utilise que les M1 clôturées depuis son début et son masque revient à zéro à la clôture.

Sur 10 031 plages H4, 9 952 contiennent exactement 240 M1 distinctes. Quatre n’ont aucune M1 à leur échéance. Les 75 autres restent dans la table avec `H4_mask=0`. Les calendriers, effectifs et masques sont dans `h4_coverage.csv`. Les 10 027 lignes de `features.parquet` ont `t` pour date de décision et `i` pour rang M1 depuis zéro. Une unité indisponible a des valeurs nulles codées par zéro. Toujours consulter le masque.

## Lecture des 799 colonnes

- Deux clés et 362 champs V2 de clôture. Chaque unité expose corps signé, mèches normalisées, rendement logarithmique en millièmes, accélération, étendue relative à la moyenne passée, cassure du canal de vingt bougies antérieures, volatilité passée, éloignement des pivots confirmés après deux bougies, profondeur et durée du repli et du rebond, tendance, masque et âge. Cinq couples comparent les dernières heures de cassure. Une valeur positive indique que l’unité courte a précédé la longue.
- Les 120 champs `partial_` comprennent corps, mèches, rendement intra-bougie, fraction écoulée et masque. Aux échéances H4, M1 à H2 et H4 ont terminé leur bougie. H3 présente 6 665 préfixes valides. Les autres nombres figurent dans `branches.csv`.
- Quinze champs supplémentaires par unité donnent OHLC absolus, heure de disponibilité, longueur signée de la série de couleurs, amplitude, position de clôture dans l’étendue, amplitude rapportée à l’ouverture, deux échecs de cassure et leur différence, deux vitesses et leur différence. Un haut au-delà du canal avec clôture revenue au niveau ou en dessous est un échec haut. Le bas est symétrique. Les deux drapeaux sont conservés si la différence vaut zéro. Les vitesses divisent les déplacements en étendues moyennes par les durées en bougies.

Les trous réduisent les historiques contigus, notamment en W1 et MN où aucun échec de cassure à vingt bougies n’est mesurable ici. Les comptes de motifs sont descriptifs. Les cibles, évaluations et voisins appartiennent aux modules d’expérimentation.

## Reproduire ou reprendre

Depuis la racine, vérifier le journal et le verrou avant chaque reprise. Les étapes validées dont les empreintes concordent sont réutilisées. Les tests couvrent notamment la grille dans les deux sens, les changements de calendrier, les lacunes, une fuite temporelle injectée et les 23 instants des vidéos. À chaque instant la H4 suivante est inversée et son prix doublé puis le futur est tronqué. Les deux contrôles préservent les agrégats, les préfixes observés et les variables H4 dérivées de cette fenêtre.

```bash
source scripts/v3/env.sh
ps -u "$USER" -o pid,etime,cmd | grep '[p]ython -m vol25.v3.data'
ls -la "$V3/data/.checkpoints"
python -m vol25.v3.data_marks && python -m vol25.v3.data && python -m vol25.v3.data_audit
python -m pytest -q -p no:cacheprovider tests/v3/test_data.py
ruff check src/vol25/v3/data*.py tests/v3/test_data.py
```

Résultat local de cette suite, 17 tests réussis.

