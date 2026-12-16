# Revue indépendante du temps et de l’exécution

Le responsable de la reprise a relu les modules écrits par les équipes de découpage, notation et exécution. La revue porte sur les fichiers listés dans `artifacts/v2_16000/controle/review-sources.sha256`. Les tests ne chargent aucun historique du projet. Ils utilisent des cotations fabriquées autour de janvier 2022 et la configuration locale. Chaque expérience écrit dans un répertoire temporaire distinct sous `controle`, supprimé à sa fermeture.

## Corrections vérifiées

- À l’ouverture, un saut au-delà de la cible déclenchait la liquidation à l’ouverture mais datait le premier franchissement à la clôture suivante. Le moteur date maintenant les deux événements à l’ouverture. Sur deux sauts symétriques de 16 000,01, le premier franchissement et la sortie valent tous deux 1 640 995 380 en secondes UTC. Le net s’élève à 15 900,01 dans chaque sens, après 100 unités de coût. Une rupture dans les deux minutes qui séparent la barre de décision de celle d’entrée fait rejeter l’ordre. Voir `review-open.log`.
- Dans le collecteur IRL, une demande de sortie en fin d’historique pouvait recevoir le statut d’exécution malgré une liquidation de fin de bloc. L’auteur a distingué sortie servie, liquidation forcée et fin incomplète. Sur 122 minutes plates, achat suivi d’une demande de sortie à la dernière clôture, le journal porte maintenant `incomplete` et `boundary`. Voir `review-metrics.log`. Cette vérification automatisée n’est pas une démonstration humaine.

## Contrôles et observations

Les huit cas de `tests/v2/test_review.py` couvrent les propriétés suivantes.

| Objet | Épreuve et résultat |
|---|---|
| Découpage | Sur une grille de six heures, un épisode traverse le début de la marge. Une ligne d’apprentissage supplémentaire est bien purgée. Les résolutions précèdent la borne de chaque bloc supervisé. Une marge de 40 320 minutes déclenche un refus pour une latence de 1 minute et un horizon de 28 jours. Modifier tous les succès du test laisse les indices des six blocs et leurs résumés identiques. |
| Séries | Deux séries M1 de 6 000 lignes comprennent la même lacune initiale. La seconde change radicalement à l’indice 4 973. Les descripteurs complets et partiels des 4 973 premières lignes sont égaux. Les tenseurs des 21 unités sont identiques à quatre instants contrôlés. |
| Voisins | La banque reçoit 1 200 fenêtres antérieures et des groupes synthétiques. Pour 93 requêtes avant perturbation, les sept identifiants, distances et votes par sens restent identiques. Tous les identifiants appartiennent à l’apprentissage et les sept groupes sont distincts. Les voisins changent effectivement après la coupure. |
| Scores | Le traitement de calibration et des seuils utilise des fichiers temporaires sans aucune étiquette de test. Chaque entrée du consensus reçoit la même régression logistique témoin ajustée dans le passé. Les 1 573 décisions précédant la perturbation, dont 35 alertes, restent identiques. Après la coupure, 65 signaux changent. |
| Ordres | Les confirmations au retour du prix, M1, M5 et M15 sont comparées. Les ordres envoyés, les entrées remplies et les transactions déjà terminées coïncident. Les sorties, gains et excursions encore futurs d’une position ouverte à la coupure sont exclus de la comparaison. |
| Arrêt différé | Une hausse de 1 000 à la seule barre de remplissage 123 est invisible à la décision sur la barre 121. Le gain réalisé passe de −100 à +900, avec le même état observable. |
| Rejeu et témoins | À prix constant, chaque transaction coûte 100 une seule fois. La somme des récompenses en unités de 16 000 rejoint le grand livre. Les 32 tirages appariés reproduisent le même coût sans repli et sans écart d’exposition. |
| Fuite volontaire | Une variable qui lit la clôture suivante fait échouer la comparaison à l’indice 4 972, exactement une minute avant la perturbation. |

Le test des ordres raccourcit l’horizon à 151 minutes. Le tableau compte chaque scénario séparément. Plusieurs scénarios partagent les mêmes entrées.

| Politique | Entrées remplies avant la coupure | Positions déjà closes |
|---|---:|---:|
| Maintien | 8 | 7 |
| Cible | 8 | 7 |
| Retournement | 17 | 16 |
| Stop suiveur | 8 | 7 |
| Arrêt à la première échéance sans coefficients | 8 | 7 |
| Commandes programmées | 21 | 20 |

## Portée

Cette épreuve vise les interfaces et la chronologie. Les variables de classement des voisins sont des descripteurs, avec des groupes contrôlés. Aucun réseau n’est réentraîné ici. Les scores témoins sont construits pour solliciter le moteur, sans valeur prédictive mesurable sur des données réelles. Les archives de probabilités par méthode sont en simple précision. Pour reproduire une décision très proche du seuil, utiliser les signaux archivés ou les scores du consensus en double précision.

Les témoins aléatoires conservent le sens et la durée réalisée, connus après coup. Ils valorisent la fin de durée à une clôture. Ces calendriers servent de comparaison descriptive et ne constituent pas une politique négociable. Les bougies M1 ne résolvent pas l’ordre des extrêmes intraminute. Le coût ici est hypothétique. L’absence de divergence sur ces cas ne prouve aucune rentabilité.

## Reproduction depuis la racine

```bash
source scripts/v2_env.sh
export CUDA_VISIBLE_DEVICES=""
export RUFF_CACHE_DIR="$PWD/artifacts/v2_16000/cache/ruff-control"
export NUMBA_CACHE_DIR="$PWD/artifacts/v2_16000/cache/numba-control"
sha256sum --check artifacts/v2_16000/controle/review-sources.sha256
ruff check tests/v2/test_review.py
python -m pytest -q -p no:cacheprovider tests/v2/test_review.py
```

Les journaux `review-tests.log`, `review-open.log` et `review-metrics.log` sont conservés sous `artifacts/v2_16000/controle`. Deux avertissements NumPy concernent l’ajout implicite d’un mois à une date mensuelle dans `native._calendar`. Rendre cette unité explicite avant une migration de NumPy.
