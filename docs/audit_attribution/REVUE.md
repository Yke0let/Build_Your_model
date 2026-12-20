# Revue indépendante des décisions V2.2

Les **96 810 864 signaux** des 46 méthodes concordent avec leurs archives. Les **78 062 transactions simulées** des 420 livres de recherche concordent au centième. Ces volumes comptent plusieurs fois les mêmes minutes à travers les modèles, politiques et graines. Le périmètre temporel de test reste limité à 2023 et 2024.

Une précaution importante en découle. Le journal gelé donne l'action officielle. Réappliquer un seuil en double précision à un score déjà arrondi en simple précision modifierait **1 792 587 décisions** sur 73 660 440 tests numériques. La recomposition à partir des sorties brutes et coefficients gelés élimine ces écarts. Les deux alertes du consensus sensibles à cet arrondi sont des ventes de la graine 137 du 14 janvier 2023 à 17 h 43 et du 5 février 2023 à 11 h 30 UTC, toutes deux sans entrée à ces minutes.

## Contrôle par étage

- [Scores et décisions](../../src/vol25/audit/review.py). Vérification des empreintes, des indices de test, de la fin de calibration avant le réglage, du quantile 0,99 sur le bloc antérieur et du seuil gelé. Recomposition des scores des 31 producteurs et des quatre combinaisons numériques en double précision depuis les fichiers bruts et la transformation logistique archivée. Aucun nouvel ajustement. Comparaison des tableaux `probabilities/*.npy` au résultat converti en simple précision, du consensus double à `decisions.parquet` et des décisions à `signals.parquet`. Les dix règles V1 sont relues par leur fonction déterministe d'origine, avec toutes les M1 antérieures. Le scénario d'abstention complète les 46 méthodes. Les commandes de transition, DQN et PPO restent celles des archives.
- [Contrôle en navigateur](../../src/vol25/audit/review_reader.py). Chromium hors ligne décompresse les 516 blocs de scores et les quatre matrices de signaux du rapport local. Les fonctions JavaScript `transform`, `selectedMembers` et `decide` interviennent dans le contrôle vectorisé intégral, avec appel direct à `ratings` sur les 18 060 premiers cas de bloc et de méthode. Zéro action différente sur 73 660 440. Les 523 lectures incluent les deux scripts et la page de contrôle locale. Aucun appel externe et aucune erreur. Le [journal](../../artifacts/v2_16000/audit_attribution/review/reader.json) garde la version du navigateur et les empreintes des scripts. La recette de navigation de l'interface complète constitue un test séparé.
- [Chemins et premiers contacts](../../src/vol25/audit/review_kernel.py). Deux piles de records dirigés sur les hauts et bas M1 retrouvent indépendamment les premiers contacts sur les horizons 14 et 28 jours et s'arrêtent aux lacunes. Les trajectoires en position sont reparcourues directement sur les OHLC, en contrôlant l'heure, la priorité d'ouverture, l'invalidation, l'objectif, le suivi, l'amplitude, le revenu et les coûts, conditionnellement aux indices de liquidation du journal. La revue contrôle les ordres de sortie différés et leurs prix. L'entraînement et la pertinence économique des commandes de sortie ne sont pas revalidés.
- [Horloges et fenêtres](../../src/vol25/audit/review_windows.py). Réconciliation de toutes les étiquettes avec les M1 ouvertes avant le 1er janvier 2025 UTC. Seules les décisions strictement antérieures à cette date sont admises. La dernière clôture peut marquer la borne sans prix postérieur. Comparaison des statuts, censures, durées, épisodes et 368 lignes de classification. Les effectifs annuels sont bornés séparément. Le portefeuille exige en plus une clôture strictement avant la fin de pli pour chaque barre détenue. Cela retire une minute d'ouverture admissible par année au portefeuille par rapport à la dernière observation d'une étiquette.
- [Origines bloquées](../../src/vol25/audit/review_stale.py). Les bougies entièrement postérieures à chaque alerte déterminent l'origine des confirmations V2. Une confirmation prise après la libération du portefeuille reste bloquée si l'origine se situait dans l'intervalle de la position précédente, de sa décision à sa dernière barre incluse. L'identifiant de cette position est conservé.

## Seuils et arrondis

La comparaison des deux scores à leurs seuils respectifs est stricte. Si les deux sont actifs, le score le plus élevé fixe le sens. À égalité active, l'action est neutre. Les 88 035 doubles activations observées ne comprennent aucune telle égalité. Les valeurs suivantes comptent des décisions, indépendamment de la disponibilité du portefeuille.

| Année / graine | Double activation | Égalité à au moins un seuil | Action différente si score arrondi | Dont minute d'entrée archivée | Si seuil également arrondi |
|---|---:|---:|---:|---:|---:|
| 2023 / 42 | 4 933 | 1 125 435 | 297 514 | 10 | 3 |
| 2023 / 137 | 28 297 | 1 116 831 | 304 109 | 5 | 125 |
| 2024 / 42 | 28 100 | 1 719 106 | 686 091 | 47 | 15 |
| 2024 / 137 | 26 705 | 1 527 686 | 504 873 | 5 | 735 |
| Total | 88 035 | 5 489 058 | 1 792 587 | 67 | 878 |

L'arrondi d'un plateau au seuil peut changer de nombreuses décisions simultanément. Les trois plus grands comptes concernent LightGBM (655 015), kit_pair (635 706) et les voisins siamois (161 416). Les 67 entrées potentiellement touchées sont réparties entre kit_pair (56), knn (6) et LightGBM (5). Un nouveau portefeuille libérerait ou bloquerait d'autres positions, donc ce nombre ne mesure aucun changement de gain. Ces essais de sérialisation se distinguent des comparaisons CPU/GPU et ne modifient aucune archive.

[Parité par méthode](../../artifacts/v2_16000/audit_attribution/review/parity.csv) · [Exemples d'arrondi](../../artifacts/v2_16000/audit_attribution/review/rounding.csv) · [Parité Chromium](../../artifacts/v2_16000/audit_attribution/review/reader.csv). Les 1 153 exemples comprennent les 50 premières divergences au plus de chaque méthode et pli ainsi que toutes les divergences tombant sur une entrée réelle du livre simulé. L'indice local `i` commence à zéro dans l'année et `g` désigne la ligne de la grille M1 complète.

## Exécution et coûts

La confrontation des **220 981 320** états sérialisés aux 105 politiques de chaque pli couvre 13 285 211 signaux actifs. Parmi ces derniers, 13 201 073 tombent dans un intervalle déjà occupé et 5 934 portent une origine bloquée. Il reste 142 rejets pour trou de cotation et 78 062 entrées. Les deux graines du consensus perdent chacune une entrée vendeuse à la même clôture du 6 juin 2024 à 03 h 40 UTC. L'absence de remplissage devient observable après la décision.

| Année / graine | Signal consensus | Occupé | Rejet pour trou | Entrées | Sorties sur trou | Liquidations à la borne |
|---|---:|---:|---:|---:|---:|---:|
| 2023 / 42 | 120 416 | 120 329 | 0 | 87 | 26 | 1 |
| 2023 / 137 | 113 323 | 113 236 | 0 | 87 | 26 | 1 |
| 2024 / 42 | 25 965 | 25 876 | 1 | 88 | 22 | 1 |
| 2024 / 137 | 18 221 | 18 142 | 1 | 78 | 20 | 1 |

La clôture i autorise l'ouverture i+2 après 60 secondes. Le brut vaut le sens multiplié par la différence entre le prix de sortie et celui d'entrée. Une déduction unique de 100 unités provisoires par aller-retour réunit les frictions sous l'hypothèse de cours médian. Les journaux ne fournissent pas de véritables prix Bid/Ask d'exécution. Au centième, il faut au minimum 16 000,01 bruts pour le franchissement ou 16 100,01 bruts pour le net strict. L'invalidation intervient à 8 000 de mouvement adverse, égalité incluse. L'ordre de deux contacts dans une même M1 reste inconnu sauf information à l'ouverture. La vérification exclut toute trajectoire intraminute inventée.

[420 lignes de contrôle](../../artifacts/v2_16000/audit_attribution/review/decisions.csv) · [142 rejets](../../artifacts/v2_16000/audit_attribution/review/rejections.csv) · [5 934 origines bloquées](../../artifacts/v2_16000/audit_attribution/review/stale.csv).

## Contrôles croisés

- Sur 4 813 806 couples minute et sens, les 382 sans entrée restent séparés des 669 674 censures avec entrée. Les 1 245 196 succès résolus correspondent à 195 groupes directionnels. Aucun double contact non résolu. Les quatre variantes de confirmation donnent 2 896 alertes exécutables, dont 943 positions admises dans leurs livres. Les 3 237 statuts baissiers et 4 464 statuts haussiers modifiés par la coupure annuelle en 2023 sont censurés dans les décomptes de test.
- Les quatre cohortes de calibration concordent pour la sélection d'une observation résolue sur soixante, la date, le prix, l'issue et l'épisode. La baisse passe bien de 1/573 à 284/534. Les proportions annuelles sur les observations résolues sont 23,64 % puis 24,79 %.
- Les 641 546 écritures des 8 192 simulations historiques et les 286 460 écritures des 1 548 portefeuilles factoriels concordent sur les identifiants, dates, prix d'entrée, frais, expositions et soldes. Les trajectoires isolées qui se chevauchent n'entrent pas dans ce compte de portefeuilles.
- La réapplication de Holm aux valeurs p des tableaux publiés retrouve 20 écarts sur les 978 tests initiaux. Les nouvelles familles comptent respectivement 2/62, 0/288 et 3/72 écarts après correction propre. La correction commune conserve un résultat sur 422, le suiveur à entrées constantes de 2023 graine 137, avec blocs de 56 jours, p ajustée 0,02110. L'effet relatif est +523,80 par jour, mais le solde reste −260,54. La version à 28 jours ne résiste pas à cette correction commune. Ce diagnostic exploratoire ne démontre aucun avantage net indépendant.

[Horloges et dénominateurs](../../artifacts/v2_16000/audit_attribution/review/clocks.csv) · [Synthèse de la revue croisée](../../artifacts/v2_16000/audit_attribution/review/crosschecks.json).

## Reproduction et reprise

Depuis la racine du projet, après vérification des entrées et production des lots de données, comptes, signaux, facteurs et calibration, exécuter les commandes ci-dessous. Le contrôle Python emploie quatre processus au plus. Les manifestes sous `artifacts/v2_16000/audit_attribution/review/.checkpoints/` vérifient les empreintes avant de réutiliser les calculs. Le contrôle Chromium se rejoue lorsque les scripts sont modifiés.

```bash
source scripts/audit/env.sh
python -m vol25.audit.review
python -m vol25.audit.review_stale
python -m vol25.audit.review_windows
.venv-qa/bin/python src/vol25/audit/review_reader.py
python -m pytest -p no:cacheprovider -q tests/audit/test_review.py
ruff check src/vol25/audit/review*.py tests/audit/test_review.py
```

Les [18 tests](../../tests/audit/test_review.py) ont réussi, dont les deux sens miroirs, le centième au seuil, l'arbitrage simultané, l'interruption, la censure, l'occupation, l'origine bloquée, les rejets et les rapprochements globaux. Les trois étapes en cache ont été revérifiées. Les [traces de reprise](../../artifacts/v2_16000/audit_attribution/review/journal.jsonl) et le [journal de tests](../../artifacts/v2_16000/audit_attribution/review/tests.log) sont conservés.
