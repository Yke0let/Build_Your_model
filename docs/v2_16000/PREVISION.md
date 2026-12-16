# Prévisions tabulaires et risques concurrents

Les modules `src/vol25/v2/tab.py` et `tab_risk.py` ajustent les méthodes sur le passé de chaque pli. `tab_review.py` produit une annexe indépendante après le gel des scores. Les décisions et les transactions sont simulées. Les unités sont provisoirement celles du prix affiché. Le seuil est strictement supérieur à 16 000 dans le sens envisagé, avant une excursion adverse d’au moins 8 000. L’horizon principal est de 14 jours. La décision intervient à la clôture M1, avec entrée à l’ouverture de la barre i+2 après une minute de latence et seulement si la série M1 est contiguë. Les prix des bougies ne permettent pas de reconstituer les écarts acheteur-vendeur ou tous les ordres intraminute.

## Reproduire et reprendre

Depuis la racine, contrôler l’activité et les marqueurs avant de relancer la campagne commune, selon [CALCUL.md](CALCUL.md). Le profil réduit couvre janvier à mars 2022 en test. La recherche évalue 2023 et 2024 avec les graines 42 et 137. Aucun prix de 2025 n’est admissible. La CLI commune choisit les cartes pour les autres lots. Les tests et l’annexe s’exécutent sur CPU.

```bash
source scripts/v2_env.sh
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests/v2/test_tab*.py
python -m vol25.v2 resume --profile smoke
CUDA_VISIBLE_DEVICES="" python -m vol25.v2.tab_review --profile smoke
python -m vol25.v2 resume --profile research
CUDA_VISIBLE_DEVICES="" python -m vol25.v2.tab_review --profile research
```

Pour un lancement ciblé, après préparation des données, `python -m vol25.v2 tabular --profile research` ajuste les prévisions. `python -m vol25.v2 predict --profile research` requiert aussi les résultats des réseaux et des témoins. Les sources, marqueurs et résultats des étapes principales relèvent du gestionnaire commun. L’annexe vérifie les marqueurs `prices`, `labels`, `splits`, `tabular` et `scores` au début et à la fin de son calcul. Elle possède son propre verrou et réutilise ses sorties si les empreintes de ces marqueurs, du module, du protocole et des fichiers produits concordent. Son contrôle des entrées repose sur les marqueurs du gestionnaire commun. Les dossiers V1 et le kit restent en lecture seule.

## Comparabilité et chronologie

Chaque ajustement travaille sur les indices triés de `splits/<année>.npz`. La purge retire les observations dont la résolution traverse la frontière, les épisodes recouvrant la marge et les 40 321 dernières minutes avant la séparation des blocs de construction. Les paramètres sont choisis sur la validation interne. La calibration par sens et le choix des seuils ont leurs propres dates antérieures au test. À chaque minute admissible de l’intervalle d’inférence, la méthode produit deux scores ordonnés baisse puis hausse, même si l’issue manque. Ces deux scores sont indépendants et ne sont pas contraints de sommer à un.

- Le plafond est de 1 024 lignes par ajustement sur le profil réduit et de 8 192 en recherche. La sélection est régulière dans l’ordre chronologique. Les méthodes binaires écartent d’abord les ambiguïtés et censures. Les risques concurrents et les banques échantillonnent d’abord tout le train purgé et conservent le suivi partiel. Ces budgets identiques en lignes maximales correspondent à des échantillons, tailles effectives et coûts de calcul différents.
- Les poids de classification répartissent également la masse d’une classe entre ses groupes et conservent l’effectif brut total de la classe. Les groupes positifs suivent l’union transitive des fenêtres de succès du même sens. Les lignes sans épisode positif sont regroupées par journée UTC. La durée de regroupement des négatifs atteint 14 jours pour les réseaux. Un effectif de minutes ne mesure jamais le nombre d’impulsions indépendantes.
- L’inférence tabulaire se renouvelle à chaque clôture M1. Les prévisions des réseaux sont réactualisées à quinze minutes et après les interruptions. Les quatre tâches année × graine de recherche sont distribuées par `vol25.hpc.parallel_map` avec au plus quatre processus et un fil numérique par tâche. Les grandes matrices sont mappées en mémoire. Les ablations partagent une multiplication matricielle. Les requêtes de voisinage et de risques avancent par lots de 16 384 et 32 768 lignes.

## Méthodes et ablations

| Méthode | Calcul et limites |
|---|---|
| `frequency` | Fréquence brute du succès parmi les lignes échantillonnées et résolues d’apprentissage. Référence constante par sens. |
| `logit` | 362 variables, soit 17 attributs par unité sur 21 unités et cinq précédences inter-unités. Centrage et réduction sur le train. Le Brier de validation départage les trois valeurs de C, 0,0003, 0,003 et 0,03. Le cas à classe unique utilise une fréquence lissée par un demi-succès et un demi-échec. |
| `lightgbm` | Classification sur les mêmes lignes. Au plus 70 arbres, sept feuilles, pas de 0,06 et fraction de variables de 0,75. Arrêt après sept tours sans amélioration si deux classes sont présentes en validation. |
| `no_<unité>` | 21 logistiques réajustées avec le C du modèle complet. Suppression de tous les attributs de l’unité ainsi que des précédences qui la citent. Un écart de Brier positif indique une dégradation après retrait. Les unités sont corrélées. Ces écarts descriptifs ne s’additionnent pas. |
| `partial` | Ajout des 120 variables d’état en cours de formation des unités supérieures, calculées sur le passé observable. |
| `without_order` et `short_context` | Le premier retire les cinq précédences M1→M5, M5→M15, M15→H1, H1→H4 et M1→H4. Le second garde corps, mèches, rendement, masque et âge par unité, soit 126 variables. C’est une approximation de contexte court, sans essai exhaustif de toutes les profondeurs de séquences. |
| `logit_3m` à `logit_24m` | Fenêtres calendaires de 3, 6, 12 et 24 mois s’achevant à la dernière décision du train purgé. Le modèle `logit` utilise l’historique croissant disponible au début de chaque pli. Les durées indisponibles figurent dans `summary.json`. |
| `logit_frozen`, `logit_monthly`, `logit_weekly` | Les trois variantes compactes utilisent les 42 rendements et tendances des 21 unités et le C de la logistique complète. Premier ajustement à l’ouverture de l’inférence puis conservation, changement de mois UTC ou période de sept jours depuis cette ouverture. Les mises à jour utilisent uniquement des observations résolues avant la décision, éloignées de plus de 40 321 minutes, hors épisodes déjà connus dans cette marge. Cela peut inclure des observations du début du test à une date ultérieure. Les hyperparamètres, la calibration et les seuils de test restent gelés. |
| `knn` et `kit_pair` | Dix attributs, rendements et tendances M1, M5, M15, H1 et H4. Standardisation historique avec `StandardEncoder` ou projection siamoise tanh du kit à huit dimensions. `PairEncoder` tire des paires de groupes distincts et apprend la cible binaire à 14 jours sur deux ou cinq époques. Le calcul de la banque utilise les groupes de suivi à 28 jours. |
| `hazard` | `DiscreteHazard` du kit, 42 variables, pénalité 0,1 et 45 itérations par intervalle. Les quatre états possibles sont absence de contact, cible, invalidation ou double contact indécidable. L’absence d’une classe dans un intervalle d’apprentissage lui attribue une masse nulle. |

La sélection des périodes, graines et budgets précède les résultats. Les variantes de modèle n’ont pas toutes de sélection d’hyperparamètres. Une logistique déterministe peut être identique entre graines. La répétition ne crée pas de nouvelles années d’observation.

## Incidences, durée et amplitude

Les échéances de 4, 12, 24, 72 heures, 7, 14 et 28 jours sont communes aux trois prévisions concurrentes. L’arbre euclidien exact `cKDTree` utilise au plus douze représentants. Le représentant est la ligne médiane dans l’ordre temporel de chaque groupe du train échantillonné. Toutes les distances et les indices globaux sont conservés. Les groupes sont distincts dans une requête. Les fréquences du voisinage peuvent être très différentes de la fréquence naturelle des décisions M1.

L’incidence d’Aalen–Johansen traite les événements avant les censures à la même minute. La régression conditionnelle masque les inconnues de chaque intervalle. Les incidences cumulées s’obtiennent en ajoutant le produit de la survie antérieure par chaque risque conditionnel. Les tableaux conservent la borne basse de la cible, la borne haute de l’invalidation et la survie. Cette convention attribue les doubles contacts à l’invalidation. La masse totale et la monotonie sont vérifiées. Les identités d’ordre intrabarre ne donnent aucune garantie statistique. Les trois états sont évalués sur les résolutions visibles à la fin du pli, hors ambiguïté avant l’échéance. Une censure informative peut encore biaiser ces comparaisons.

Une incidence sans support reste manquante dans les fichiers détaillés. Lorsqu’aucune ligne n’est encore observée mais que toute la masse a déjà atteint une barrière, l’incidence finale reste identifiable. Sinon, le score de classification à 14 jours reprend la fréquence apprise, avant calibration. Les consultations concernées portent `supported=false`. Une calibration impossible faute de deux classes laisse le score brut. Il faut alors lire ce score comme un classement exploratoire.

Les quantiles 10 %, 50 % et 90 % de l’excursion favorable restante et de la durée utilisent sept feuilles et 18 arbres LightGBM par niveau. Les trois prévisions sont réordonnées par niveau pour éliminer les croisements. L’amplitude est le potentiel jusqu’à invalidation ou jusqu’au terme, bougie terminale incluse. La durée mesure les minutes jusqu’au premier contact ou l’expiration. La cible de correction est un recul d’au moins 8 000 depuis l’extrême favorable jusqu’au premier contact, estimé par régression quadratique sur cet indicateur binaire. Il s’agit d’une approximation de risque sans calibration dédiée. Les observations doivent avoir une trajectoire complète jusqu’à invalidation ou 14 jours. L’évaluation exige en outre que les 14 jours suivant l’entrée se terminent dans le pli. La couverture de l’intervalle 10–90 % se compare à 80 %.

## Lire les résultats

Les chemins suivants sont relatifs à `artifacts/v2_16000/<profil>/tab/<année>/<graine>/`. Chaque sous-dossier `extras/<sens>/` contient les diagnostics d’une direction.

| Fichier | Contenu |
|---|---|
| `<méthode>.npy` | Deux scores bruts, une ligne par indice `infer`. |
| `extras/<sens>/models.joblib` et `summary.json` | Modèles, colonnes, réglages, compteurs de risque, substitutions, mesures de validation et d’erreur, perte quantile et chronométrage. |
| `scores.parquet` | Brier et précision moyenne intégrée aux rappels, avant calibration, sur les décisions de test résolues. |
| `updates.parquet` | Bornes de décision et de résolution par réajustement, effectif et nombre d’épisodes. |
| `ablation.npy` et `ablation.parquet` | Scores bruts des 21 retraits dans l’ordre de `vol25.data.ALL_SCALES`, puis Brier et écarts par unité. |
| `*_bank.npy`, `*_indices.npy`, `*_distances.npy` | Références et consultations sur l’intervalle complet d’inférence. |
| `*_incidence.npy` | Tenseur décision × échéance × état. Les valeurs manquantes sont conservées. |
| `horizons.parquet` et `calibration.parquet` | Scores sur support propre et commun, effectifs et fiabilité par tranche de 0,1, état et échéance. Les scores à chaque horizon sont bruts. La calibration temporelle du parcours commun concerne la cible binaire à 14 jours. |
| `quantiles.parquet` | Prévisions par date d’excursion, durée et correction. |

L’annexe se trouve dans `artifacts/v2_16000/tab_tests/<profil>/`. Ouvrir `index.html` localement. Chaque banque affiche ses alertes et celles de `consensus` et `with_neighbors` dans le même sens. Une minute jointe à plusieurs sources compte une fois dans cette banque. Le consensus de base n’utilise pas les banques. Le consensus enrichi ajoute kNN et quatre banques temporelles. Les alertes propres au siamois du kit restent accessibles séparément. Les tables Parquet donnent la page, le numéro de consultation, les dates, les identifiants, le nombre de groupes, l’effectif encore à risque à 14 jours, les distances et les issues de chaque voisin. Les graphiques montrent uniquement les 30 dernières M1 contiguës au maximum, avec leur propre échelle de prix. L’issue ultérieure de l’alerte reste masquée jusqu’à son affichage volontaire. `common.csv` mesure les six méthodes brutes uniquement lorsque les deux incidences de voisinage et le risque conditionnel sont disponibles. Les résultats opérationnels après calibration et le bilan économique relèvent de `scores/`, `evaluation/` et `portfolio/`.

## Contrôle réduit de janvier à mars 2022

Le calcul tabulaire a pris 17,90 secondes sur le premier passage de la CLI. Il a produit 13 séries de 259 153 couples de scores finis, dont 129 600 minutes de test. Les fenêtres de 6, 12 et 24 mois ne sont pas disponibles sur ce train réduit. À budget de 1 024 lignes, l’entraînement a rencontré huit épisodes positifs en baisse et cinq en hausse. Les deux sens ont choisi C = 0,0003. Le bloc de calibration en baisse ne comporte aucun succès parmi 450 lignes retenues. Les scores baissiers sont donc restés bruts. La calibration haussière comporte 179 succès sur 450 lignes.

| Méthode brute | Brier baisse sur 128 212 issues résolues | Brier hausse sur 127 494 issues résolues | Baisse sur 87 439 dates communes | Hausse sur 106 199 dates communes |
|---|---:|---:|---:|---:|
| Fréquence | 0,19349 | 0,29204 | 0,19228 | 0,28531 |
| Logistique | 0,19575 | 0,30066 | 0,19995 | 0,29724 |
| LightGBM | 0,19425 | 0,31922 | 0,19331 | 0,31269 |
| Risque conditionnel | 0,23928 | 0,38719 | 0,23388 | 0,37707 |
| kNN | 0,21480 | 0,38880 | 0,21827 | 0,38961 |
| Siamois du kit | 0,21985 | 0,37913 | 0,22179 | 0,38175 |

Parmi ces six méthodes, la fréquence obtient le Brier le plus faible dans les deux sens sur ce petit échantillon. Les logistiques compactes figée, mensuelle et hebdomadaire donnent respectivement 0,18459, 0,18961 et 0,18935 en baisse puis 0,26122, 0,27309 et 0,26816 en hausse. Les 21 retraits font varier le Brier de −0,00181 à +0,00354 en baisse et de −0,00140 à +0,00262 en hausse. L’ajout de l’état en formation donne 0,19573 et 0,30209. Les deux graines de recherche et les années suivantes servent à examiner ces écarts. Aucune variante n’est retenue sur ce test.

- La banque contient 137 groupes en baisse et 143 en hausse. Sur les 129 600 minutes testées, l’incidence à 14 jours manque 26 201 fois en baisse et 12 040 fois en hausse pour kNN, contre 21 366 et 13 466 pour le siamois du kit. Les 13 499 consultations de l’annexe incluent 1 079 alertes propres aux banques et 1 430 suivis insuffisants. Les consultations du consensus se recoupent entre banques.
- Les effectifs d’apprentissage utilisables de la régression conditionnelle sont 1 020, 1 010, 959, 836, 492, 178 et 26 en baisse. En hausse ils sont 1 020, 1 009, 949, 770, 411, 124 et 41. Ces dénominateurs se réduisent fortement sur les échéances éloignées.
- Sur 109 440 trajectoires par sens, l’erreur absolue moyenne de la médiane d’amplitude est de 7 748 unités en baisse et 10 880 en hausse. Celle de la médiane de durée est de 4 815 et 5 355 minutes. Les couvertures d’amplitude sont 86,93 % et 69,76 %, celles de durée 74,23 % et 63,33 %. Le Brier du risque de correction vaut 0,08359 et 0,15612. La sous-couverture en hausse limite l’interprétation des quantiles.

## Vérifications et revue croisée

Les **16 tests CPU** de `test_tab.py` et `test_tab_review.py` couvrent les poids, l’échantillonnage, l’exclusion des précédences qui impliquent une unité retirée, le cas à classe unique, la purge stricte, le respect des frontières, les probabilités et la conservation des voisins après perturbation du futur. Les incidences sont comparées au kit sur 80 tirages de douze références avec censures et contacts simultanés. Les tests de consultation contrôlent la fusion par sens, les lacunes, le rejet d’un groupe dupliqué, les fenêtres graphiques, la censure au terme et la comparaison sur dates communes. Les quatre pages du profil réduit ont été relues automatiquement et les douze voisins de chaque consultation ont des dates antérieures à la décision. Le code de navigation a été exercé avec une interface simulée. Le rendu visuel dans un navigateur réel reste à contrôler.

La [revue des réseaux](RESEAUX.md) détaille le contrôle indépendant des banques tabulaires. Sur 1 024 requêtes de test réparties entre les deux méthodes et les deux sens, le rappel exact atteint 100 % et l’écart maximal avec l’incidence du kit vaut 2,97 × 10⁻⁸. En sens inverse, la revue de `neural.py`, `splits.py` et `discovery_models.py` a vérifié l’isolement des étiquettes, l’ajustement du centrage sur le train, les masques de l’attention croisée et le rechargement des poids. Les modèles temporels compressent cinq unités en 32 blocs et la perte auto-supervisée TS2Vec n’écarte pas explicitement les épisodes voisins. Ces différences limitent l’attribution d’un effet à la seule architecture.

## Recherche sur les plis 2023 et 2024

**La fréquence historique reste très difficile à battre sur le Brier brut à 14 jours.** L’étape tabulaire s’est terminée en 90,87 secondes pour les quatre tâches. Les seize méthodes ont été calculées sans exclusion de fenêtre pour chaque année et chaque graine. Les 654 959 et 656 459 décisions d’inférence par graine en 2023 et 2024 comprennent les périodes de calibration, les marges et la fixation des seuils. Les seuls tests comprennent 525 389 et 526 903 minutes. Le tableau donne la moyenne arithmétique des deux Brier par graine sur les mêmes décisions résolues, avant calibration. Les cas sans support de voisinage reçoivent ici le repli sur la fréquence. Un Brier plus bas est préférable.

| Méthode | Baisse 2023 | Hausse 2023 | Baisse 2024 | Hausse 2024 |
|---|---:|---:|---:|---:|
| Décisions résolues par graine | 399 782 | 396 576 | 436 547 | 421 358 |
| Taux de succès observé | 23,64 % | 39,25 % | 24,79 % | 39,66 % |
| Fréquence | 0,18286 | 0,24536 | 0,18664 | 0,24592 |
| Logistique complète croissante | 0,20633 | 0,30650 | 0,22428 | 0,28289 |
| LightGBM | 0,18275 | 0,26196 | 0,18730 | 0,24670 |
| kNN | 0,21081 | 0,34732 | 0,22237 | 0,35365 |
| Siamois du kit | 0,21102 | 0,34158 | 0,22098 | 0,34753 |
| Risque conditionnel | 0,21091 | 0,35779 | 0,22333 | 0,34996 |
| Avec bougie en formation | 0,20396 | 0,30012 | 0,22484 | 0,28117 |
| Sans ordre inter-unités | 0,20634 | 0,30670 | 0,22296 | 0,28249 |
| Contexte court | 0,19556 | 0,26874 | 0,20504 | 0,26070 |
| Historique de 3 mois | 0,21186 | 0,34676 | 0,24884 | 0,32728 |
| Historique de 6 mois | 0,20330 | 0,32494 | 0,21210 | 0,28551 |
| Historique de 12 mois | 0,20739 | 0,31538 | 0,22014 | 0,28862 |
| Historique de 24 mois | 0,20677 | 0,30528 | 0,23254 | 0,29118 |
| Compacte figée | 0,19922 | 0,28283 | 0,21126 | 0,27571 |
| Compacte mensuelle | 0,19542 | 0,28143 | 0,21033 | 0,27287 |
| Compacte hebdomadaire | 0,19570 | 0,28161 | 0,20936 | 0,27204 |

Seul LightGBM affiche un écart favorable à la fréquence sur ce tableau, de 0,00011 sur le pli baissier 2023. Il n’est pas reproduit dans les trois autres colonnes. Les deux actualisations compactes réduisent le Brier par rapport à la variante figée sur chaque colonne. L’ordre inter-unités a un effet faible et de signe variable. Le retrait de W1 améliore le Brier de 0,01099 en hausse 2023 et le dégrade de 0,00069 en hausse 2024. Les 21 écarts par sens, année et graine sont intégralement conservés dans les tables d’ablation. Ces résultats descriptifs ne déclenchent aucun ajustement après test.

### Suivi disponible et risque de calibration

Chaque ajustement binaire retient 8 192 lignes. L’échantillon d’apprentissage couvre 36 épisodes de succès en baisse et 32 en hausse pour 2023, puis 51 et 49 pour 2024. Les banques contiennent respectivement 658 et 622 groupes pour 2023 puis 1 006 et 939 pour 2024. Le dernier intervalle de risque conditionnel n’a plus que 175 et 254 lignes exploitables pour 2023, 199 et 284 pour 2024.

Les blocs dédiés de calibration ne contiennent **qu’un seul succès sur 573 lignes pour la baisse 2023**, contre 220 sur 525 pour la hausse. En 2024, ils en contiennent 284 sur 534 en baisse et 122 sur 621 en hausse. Le fait que l’ajustement baissier 2023 soit techniquement calculable n’établit donc pas sa fiabilité.

Les six prévisions brutes sont aussi comparées sans aucun repli dans [common.csv](../../artifacts/v2_16000/tab_tests/research/common.csv). Les deux graines modifient l’ensemble des requêtes disposant d’un suivi suffisant pour le siamois du kit. Sur les huit combinaisons année, sens et graine, les deux banques et le modèle conditionnel restent moins précis que la fréquence selon ce Brier. L’écart entre fréquence et LightGBM change de signe entre graines sur la baisse 2023. La comparaison porte sur 256 791 à 340 436 décisions communes par combinaison. Cette restriction modifie la population et doit être distinguée de l’évaluation de toutes les décisions émises.

### Fiches de consultation

L’[index hors ligne](../../artifacts/v2_16000/tab_tests/research/index.html) relie 50 pages de graphiques. La [ventilation détaillée](../../artifacts/v2_16000/tab_tests/research/consultations.csv) sépare les années, graines et banques. Les compteurs suivants additionnent les deux graines et les deux banques. Ils ne dédupliquent pas les impulsions ni les minutes entre ces quatre calculs.

| Pli | Consultations | Dont alertes propres aux banques | Sans incidence identifiable à 14 jours |
|---|---:|---:|---:|
| Baisse 2023 | 351 100 | 19 177 | 61 700 |
| Hausse 2023 | 188 514 | 10 216 | 24 835 |
| Baisse 2024 | 86 844 | 0 | 12 485 |
| Hausse 2024 | 31 926 | 11 248 | 2 645 |
| Total | 658 384 | 40 641 | 101 665 |

Les consultations sans suivi suffisant représentent 15,44 % des fiches. En baisse 2024, aucune des deux banques ne produit d’alerte propre. Les consultations correspondantes documentent les décisions des deux consensus. Les scores, les distances et les issues ont des échelles et des rôles différents. En particulier, une distance courte ne démontre aucune probabilité de succès.

### Quantiles et corrections

Les modèles de quantiles donnent les mêmes mesures aux deux graines. L’erreur absolue moyenne est calculée pour la médiane. La couverture est celle de l’intervalle entre les quantiles 10 % et 90 %.

| Pli | Trajectoires complètes | Erreur d’amplitude en unités | Couverture amplitude | Erreur de durée en minutes | Couverture durée | Brier correction |
|---|---:|---:|---:|---:|---:|---:|
| Baisse 2023 | 311 224 | 4 782 | 84,10 % | 2 762 | 78,28 % | 0,04153 |
| Hausse 2023 | 319 626 | 9 946 | 68,69 % | 2 916 | 80,48 % | 0,11138 |
| Baisse 2024 | 364 487 | 6 600 | 79,18 % | 2 398 | 74,92 % | 0,05370 |
| Hausse 2024 | 300 586 | 10 136 | 74,96 % | 2 359 | 74,39 % | 0,08481 |

L’amplitude haussière est estimée avec des erreurs proches de dix mille unités. Les intervalles correspondants couvrent moins de 80 % des trajectoires dans les deux plis. Leur utilisation pour décider d’une prolongation au-delà de 16 000 reste incertaine. Les indicateurs de rentabilité et les comparaisons corrigées par blocs se lisent dans le rapport d’évaluation distinct.
