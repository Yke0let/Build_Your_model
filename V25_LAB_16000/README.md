# Étudier les impulsions de plus de 16 000 après entrée

Ce kit Python autonome sert à vérifier la cible, la recherche de motifs et la décision de sortie dans le projet local. Il ne contient aucune donnée du Volatility 25, aucun connecteur d’ordres, aucun résultat de marché ni modèle entraîné sur l’indice. Les exemples synthétiques produisent des données et des sorties fictives.

**Pour l’intégration**, décompresse l’archive dans le dossier du projet ouvert et donne le contenu de `PROMPT_CODEX_V2_1_LOCAL.md` au Codex de cet IDE. La version locale du projet reste la source de vérité pour les prix, les dates, le calcul des frais et les modèles V1.

## Vérification locale

Les commandes se lancent depuis le dossier extrait contenant ce README. Le kit utilise Python 3.10+ et NumPy 1.24+. SciPy est facultatif pour accélérer certains voisinages par arbre k-d. La vérification fournie a utilisé Python 3.12, NumPy 2.3.5 et SciPy 1.17.0 sur CPU. Utiliser un processus si l’allocation ne permet pas deux processus.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m vol25_v21.demo --workers 2
python -m vol25_v21.demo --workers 2 --null
```

Pour examiner le contrat d’un petit pli, créer un dossier d’exemples neuf. La commande suivante refuse d’écraser une archive de prédictions existante.

```bash
python -m vol25_v21.demo --workers 2 --export exemples
python -m vol25_v21.fold exemples/synthetique_hausse.npz --out predictions_hausse.npz
python -m vol25_v21.fold exemples/synthetique_baisse.npz --out predictions_baisse.npz
```

Les deux processus de la démonstration étudient des sens opposés de la même simulation. Un épisode dure 14 jours à la minute et comporte 84 dates de liquidation espacées de 4 h. Il existe 72 épisodes d’apprentissage puis 24 de contrôle. Le préfixe observable couvre M1, M5, M15, H1 et H4. Les sens ne constituent pas deux échantillons indépendants. L’entrée se fait une minute après la décision, dans cette simulation uniquement.

## Ce qui a été vérifié

Les fichiers JSON de `controles/` conservent les résultats complets de la démonstration. Le score de Brier est la moyenne des erreurs quadratiques entre le score prédit et l’issue binaire. Plus il est faible, plus ces erreurs sont petites sur les observations évaluées.

| Simulation unique | Sens | Fréquence historique | Voisins simples | Siamois | Risques par intervalles |
|---|---|---:|---:|---:|---:|
| Signal ajouté | Hausse | 0,25077 | 0,04134 | 0,08105 | 0,04308 |
| Signal ajouté | Baisse | 0,25521 | 0,07487 | 0,08333 | 0,07461 |
| Marche sans signal | Hausse | 0,18422 | 0,18685 | 0,23617 | 0,20842 |
| Marche sans signal | Baisse | 0,16667 | 0,19124 | 0,31722 | 0,22301 |

Ces contrôles utilisent une graine de simulation et un petit nombre de cas. Leur rôle est de vérifier le fonctionnement. Dans cette réalisation, les trois modèles repèrent le signal introduit et aucun ne bat la fréquence historique sur la marche sans signal. Cette observation ne préjuge ni de leur classement sur l’indice ni de leur rentabilité. Les sorties fictives sont évaluées séparément sur toutes les entrées identiques, avec un coût illustratif de 100 unités et sans latence de liquidation. Le banc n’utilise aucun score d’entrée pour sélectionner ces trajectoires.

## Composants et limites

| Module dans vol25_v21 | Fonction et périmètre |
|---|---|
| `native.py` | `describe` produit 12 attributs par branche clôturée, avec masque. Fournir des OHLC natifs distincts, leur disponibilité et une durée fixe en minutes. Grouper les requêtes en lots. Les absences restent visibles. |
| `labels.py` | `first_passage` utilise les extrêmes par blocs pour rechercher le premier contact sur prix entiers. Retourne la durée et le type du premier événement. Il ne reconstitue pas les ticks, le prix d’ouverture ni l’historique ultérieur de la position. |
| `risks.py` | `incidence` calcule les incidences cumulées empiriques d’Aalen–Johansen, la survie sans contact et l’effectif exposé. Fournir une ligne par épisode. |
| `hazard.py` | `DiscreteHazard` apprend un logit multinomial régularisé par intervalle, sur les variables connues au départ. Pondération totale égale par groupe présent dans l’intervalle. Une cause non représentée reçoit zéro. Surveiller les classes rares et la calibration. |
| `metric.py` | `StandardEncoder` et `PairEncoder` comparent le voisinage standardisé à un réseau siamois à projection partagée entraîné sur des paires positives et négatives d’épisodes différents. |
| `analogues.py` | `PatternBank` purge avant apprentissage, exclut le groupe de la requête, conserve au plus un cas par groupe et retourne une incidence si le nombre de voisins le permet. |
| `fold.py` | Calcule les cibles, la comparaison des quatre approches et les indices des voisins sur un petit pli figé, dans un seul sens. |
| `exits.py` | Arrêt optimal par régression de continuation à rebours avec blocs antérieurs. Décide de conserver ou de liquider une position existante. Compare à l’échéance, aux barrières et à une sortie suiveuse. |
| `irl.py` | IRL discret à entropie causale maximale sur les états de maintien et de sortie. Les démonstrations de test sont isolées des démonstrations de rejeu aveugle. |
| `demo.py` | Simulations indépendantes par épisode, avec ou sans signal imposé, entraînement et sortie, processus par sens via `spawn`. |

L’évaluation complète sur l’historique, la lecture des Parquet, la synchronisation des sessions, la calibration par pli, les modèles temporels du projet, le portefeuille avec latence et les essais GPU relèvent de l’intégration locale. Le kit ne lance aucune tâche sur le cluster.

## Schéma du pli d’entrée

Utiliser une archive NumPy `.npz` sans objets Python, une par direction. Le fichier peut aussi être remplacé en mémoire par un dictionnaire passé à `vol25_v21.fold.evaluate`. Les dates sont des **minutes UTC entières depuis 1970-01-01**. Le jeu de barres doit exclure 2025 et toutes les années suivantes. Vérifier les conversions et les informations disponibles en amont.

| Clé | Type et sens |
|---|---|
| `minutes` | N ouvertures de barres M1 en ordre strict. Les trous interrompent le suivi. |
| `high`, `low` | N extrêmes entiers des prix de liquidation possibles, du bon côté du spread. |
| `entry_index`, `entry_price` | M indices dans les barres et M prix d’entrée entiers. L’entrée précède les extrêmes de sa barre. |
| `decision`, `available` | M dates triées de décision, et dernière disponibilité de l’information utilisée à chaque ligne. Disponibilité au plus tard à la décision, entrée strictement après. |
| `groups` | M identifiants entiers de groupes causaux, distincts entre apprentissage et test. Utiliser des blocs temporels fixés à l’avance si les pivots ne sont connus qu’après coup. |
| `X` | Matrice M × F de descripteurs finis observables avant ou à la décision. Ne pas remplir les manques à l’aide de valeurs futures. |
| `side` | Entier scalaire +1 pour une hausse ou −1 pour une baisse. |
| `unit`, `steps_per_unit` | Chaîne scalaire `price_units` ou `mt5_points`, et nombre entier de pas de stockage dans une unité du seuil. Exemple conditionnel, avec une grille de stockage à 0,01 et une unité de prix entière, mettre 100. Ne jamais déduire le point MT5 des seules décimales. |
| `horizon`, `cutoff` | Durée en M1 et première minute du bloc d’évaluation. Exemples par défaut de la démo, 20 160 minutes et 75 % des épisodes dans le passé. |

Le moteur exige les seuils dans la grille entière. Le lecteur de pli convertit 16 000 et 8 000 en multipliant par `steps_per_unit`. Si le contrat ne se représente pas exactement, affiner la grille avant de commencer. Le moteur ignore l’ordre intraminute quand seuls les extrêmes existent. Il est conservateur même si une ouverture connue pourrait lever certaines ambiguïtés. Le code d’intégration doit traiter ce cas avec les métadonnées réelles.

| Statut | Interprétation |
|---|---|
| 1 | Cible strictement dépassée en premier |
| 2 | Excursion adverse de 8 000 ou plus en premier |
| 3 | Les deux niveaux apparaissent dans la même première barre, ordre indéterminé |
| 0 | Délai intégralement observé sans événement |
| −1 | Suivi interrompu avant la fin, sans événement observé |

Le pli retire de l’apprentissage toute entrée dont la fin de l’horizon atteint ou dépasse la coupure. Les étiquettes finales ambiguës et censurées sont exclues de l’apprentissage binaire du siamois. Les incidences empiriques les conservent. L’estimation suppose que les censures sont non informatives dans la cohorte. Le modèle par intervalles ignore le dernier intervalle partiellement observé. Tester la sensibilité à ce choix, notamment si les trous sont fréquents.

Les bornes basse et haute du score répartissent la masse des contacts ambigus dans les deux ordres possibles. Elles ne mesurent pas l’incertitude statistique. Une valeur manquante indique une couverture insuffisante. Le score de Brier est calculé sur le sous-ensemble commun des décisions résolues sans ambiguïté disposant d’un score pour chaque modèle actif. Contrôler le dénominateur, la couverture et les résultats par épisode avant toute interprétation. Les scores du kit ne sont pas recalibrés.

L’archive de sortie conserve les indices d’origine du test, les durées, statuts, scénarios bas et haut, courbes de risques, échéances et voisins d’origine. La valeur −1 dans les voisins indique un emplacement libre. Conserver les épisodes manqués et les périodes sans transaction pour le rejeu réel.

## Arrêt optimal et IRL

`ExitPolicy().fit(X, net)` reçoit un tableau de forme (épisodes, dates, attributs) et une matrice de gains de liquidation nets identique à `X[:, :, 0]`. Trier les épisodes indépendants et complets par date. Chaque état doit représenter une information réellement observable à cet instant. Pour évaluer une position, appeler `should_exit(t, X_t)` sur l’état présent, ou `predict_exit(X_test)` pour un rejeu. La dernière date impose la sortie. Si un remplissage est retardé, séparer l’estimation présente de la récompense future dans l’adaptateur avant d’utiliser le modèle.

`CausalExitIRL(horizon).fit(transition, features, demonstrations, cutoff=..., model_available_at=...)` reçoit une matrice S × S des transitions si maintien, un tableau S × 2 × F de caractéristiques et des trajectoires `ExitDemo`. Les actions sont 0 pour conserver, 1 pour liquider. La dernière action est obligatoirement une liquidation. Renseigner `states`, `actions`, `available_at`, `decided_at`, `provenance="blind_replay"` et `oracle=False` uniquement pour de vrais rejeux sans futur visible. Garder la même unité de temps et vérifier `converged_` avant toute interprétation. Les contrôles de provenance sont déclaratifs. La récompense inverse n’est généralement pas unique. Les annotations rétrospectives seules ne suffisent pas.
