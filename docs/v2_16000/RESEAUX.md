# Réseaux temporels et familles de précurseurs

Le lot 3 couvre les neuf modèles de `src/vol25/v2/neural.py` et les fiches de `neural_families.py`. Le spécialiste prévision a relu le masquage, le centrage, la validation, la sauvegarde des poids et le filtrage des étiquettes. La contre-expertise des banques tabulaires et des risques figure ci-dessous. Aucun ordre réel. Le calcul retient provisoirement des unités de prix affiché. La cible est strictement supérieure à 16 000 avant une excursion adverse de 8 000 en 14 jours. La dernière ouverture M1 admissible précède le 1er janvier 2025 UTC.

## Reproduire depuis la racine

La CLI commune gère les verrous de campagne et les empreintes. Contrôler le journal et les processus actifs avant de lancer une reprise. La commande `resume` vérifie les étapes déjà validées et effectue le travail restant. Le test CPU supplémentaire est indépendant de la sélection des modèles. Il écrit seulement sous `artifacts/v2_16000/neural_tests/<profil>`.

```bash
source scripts/v2_env.sh
CUDA_VISIBLE_DEVICES="" python -m pytest -q -p no:cacheprovider tests/v2/test_neural*.py
python -m vol25.v2 resume --profile smoke
CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_audit.py smoke
CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_brier.py smoke
python -m vol25.v2 resume --profile research
CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_audit.py research
CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_brier.py research
```

Pour cibler les étapes après préparation des données, `python -m vol25.v2 networks --profile research` ajuste les réseaux et le témoin V1. Le parcours `predict` requiert aussi `tabular`. Les fiches se calculent sous `evaluate` après gel des signaux, avec `replay` pour l’évaluation commune. Les sous-répertoires cités ci-après sont relatifs à `artifacts/v2_16000/<profil>`.

## Représentation et apprentissage

- Les cinq branches prennent les 512 dernières M1 et les 256 dernières M5, M15, H1 et H4 clôturées du magasin natif. La compression en 32 groupes par branche conserve la première ouverture, les extrêmes, la dernière clôture, la somme des log-rendements en millièmes divisée par la racine de la longueur du groupe, le masque et le dernier âge normalisé. Les quatre prix sont centrés sur la dernière clôture observée de la branche et divisés par 16 000. Chaque groupe incomplet devient nul. Les pas des différentes branches correspondent à des profondeurs relatives et couvrent des durées différentes. Cette approximation perd l’ordre intra-groupe, notamment sur H4. Les autres unités et l’état en formation sont traités dans les ablations tabulaires.
- Les données compactes `neural/inputs/<année>/x.npy` et `pack.npz` sont préparées par lots de 512 pour tous les modèles et toutes les graines du pli. Le lecteur mappe les tenseurs. Chaque tâche charge le tenseur compact du pli sur une carte. Le calendrier de prédiction se renouvelle au premier instant, à chaque quart d’heure UTC et à chaque reprise après une lacune. La dernière estimation passée vaut au plus 14 minutes. Les tests de portefeuille restent à la minute. La comparaison avec un modèle recalculé chaque minute inclut donc une différence de cadence.
- Le train et la validation interne exigent deux issues directionnelles résolues. Le sous-échantillonnage temporel est régulier. La validation interne retient jusqu’à la moitié du budget d’ajustement, avec un minimum demandé de 512 observations. Le profil réduit fixe 1 024 exemples, deux époques et la graine 42. La recherche fixe 8 192 exemples, cinq époques et les graines 42 et 137. Les blocs de validation, calibration, choix des seuils et test sont chronologiques. Les marges de construction valent 40 321 minutes. Toutes les minutes de test sont prédites, y compris les cas censurés.
- Les deux sorties sigmoïdes indépendantes suivent l’ordre baisse, hausse. La perte logistique pondère à égalité chaque épisode positif et chaque bloc UTC négatif de 14 jours au sein de sa classe. La masse totale de chaque classe est conservée. Les approches tabulaires regroupent les négatifs par jour UTC. L’optimisation utilise AdamW au taux de 0,002, une norme de gradient plafonnée à 1, des lots de 256 ou de 128 pour TS2Vec, et un arrêt après deux époques sans progrès. La perte logistique non pondérée sur validation choisit l’époque. Les courbes et la meilleure époque figurent dans `neural/<année>/<graine>/<modèle>/metrics.json`.
- Les poids V1 de classification à trois sorties ne correspondent pas à la cible. Les modules V1 LSTM, TCN, PatchTST et Mamba reçoivent une nouvelle couche à deux sorties et sont réentraînés. Le TCN utilise quatre blocs causaux à dilatations 1, 2, 4 et 8. PatchTST emploie sept fenêtres par canal de largeur huit et de pas quatre, avec un Transformer partagé. Mamba garde un seul bloc d’état sélectif diagonal et sa dernière sortie. Ce sont des versions compactes. Le modèle `cross` applique un Transformer par branche et une attention à quatre têtes de M1 vers les cinq états disponibles. Une branche entièrement masquée reste gérée.
- Les quatre encodeurs de 24 dimensions reprennent les convolutions dilatées V1. Le siamois pénalise la distance des paires de même classe et impose une marge de 1 aux autres. Le triplet associe le positif le plus éloigné et le négatif le plus proche avec une marge de 0,3. Ces deux pertes écartent les paires du même groupe et les intervalles inférieurs à 93 minutes. SupCon exclut le groupe de l’ancre du numérateur et du dénominateur avec une température de 0,15. Les pertes sont calculées séparément par sens puis moyennées. TS2Vec emploie deux vues masquées et chevauchantes du même contexte et une perte hiérarchique auto-supervisée. Cette perte n’exploite aucun identifiant d’épisode et peut opposer des fenêtres proches comme exemples distincts. Les pertes auxiliaires n’appliquent pas les poids de la sonde. La sonde logistique est entraînée simultanément sur le vecteur détaché, sans gradient de classification vers l’encodeur.

## Voisins et familles

Les dimensions des représentations sont standardisées sur le train. Pour chaque sens, un exemple par groupe est retenu au plus près de la moyenne du groupe. La recherche euclidienne exacte utilise un arbre `cKDTree` local, avec contrôle par distances exhaustives sur 128 requêtes par banque. Le vote brut vaut `(1 + succès) / (2 + k)` pour sept voisins au maximum. La sélection sur des groupes change la prévalence. Le vote requiert une calibration sur le bloc dédié, et les replis de calibration restent des scores bruts. La direction de chaque alerte est décidée par le parcours commun. Les résultats avec et sans les voisins figurent pour `consensus` et `with_neighbors` dans `evaluation/classification.csv`. Cette seconde comparaison combine les quatre banques apprises et la référence kNN. Les quatre sondes et leurs votes séparés permettent une comparaison complémentaire.

La partition K-means en cinq familles emploie cinq initialisations par essai sur le train. Les prototypes sont les observations réelles les plus proches des centres. Les identifiants sont propres au pli, à la graine et au modèle. Les affectations des modèles sont comparées sur les mêmes 512 contextes du premier train par indice de Rand ajusté, invariant à une permutation des noms de familles. Les fréquences et les écarts à la base sont aussi ventilés par demi-période dans `families/families.csv`. La stabilité d’une partition et la stabilité d’un gain prédictif sont deux mesures différentes.

| Fichier | Lecture |
|---|---|
| `neural/<année>/<graine>/<nom>/neighbors.npz` | Dates par indices globaux, voisins et distances des deux sens pour chaque actualisation, centres, dispersion et affectations. Les indices renvoient à `bars.parquet`. |
| `neural/<année>/<graine>/<nom>/families.json` | Prototypes et exemples historiques gagnants et perdants les plus proches de chaque centre. |
| `families/index.html` | Fiches déroulantes avec prototype, succès, échec et épisode manqué. Les tracés M1 s’arrêtent à la décision, avec au plus 24 bougies contiguës. |
| `families/<année>-<graine>-<nom>.html` | Consultation hors ligne des alertes de la sonde, du vote, du consensus et du consensus enrichi. Chaque consultation montre ses voisins distincts, leurs dates, distances et issues rétrospectives. |
| `families/alerts.parquet` | Détail des consultations, y compris les requêtes répétées à plusieurs minutes et les mêmes signaux de consensus examinés par plusieurs représentations. |
| `families/families.csv` et `stability.csv` | Effectifs, cas difficiles, succès opposés, amplitudes, intervalles, dates d’exemples et stabilité. |
| `neural/summary.json` et `neural/scheduler/journal.jsonl` | Empreintes, affectation des cartes, chronométrage, parité, mémoire et choix d’époque. |

Les taux descriptifs portent sur les minutes de test résolues. L’écart en points de pourcentage compare la famille au taux du pli dans le même sens. Un épisode est l’union transitive des intervalles de succès se recouvrant dans ce sens. Un même épisode peut traverser plusieurs familles. L’exemple manqué est un succès d’un épisode sans alerte correspondante de la sonde sur tout le pli. L’exemple perdant privilégie les amplitudes de 12 000 à 16 000. Le potentiel moyen s’arrête à l’invalidation ou à 14 jours, bougie terminale incluse, sur les seules observations complètes. L’ordre intrabarre est incertain. Les bornes de chaque fiche sont les quantiles 2,5 % et 97,5 % de 20 000 rééchantillonnages appariés par blocs de 28 jours, avec dernier bloc possiblement partiel. Les tirages sans dénominateur sont décomptés dans les colonnes `*_valid` qui donnent le nombre de tirages exploitables. Les intervalles sont descriptifs, sans correction des comparaisons multiples à l’échelle de la fiche. Les conclusions économiques relèvent de l’analyse commune.

## Vérification CPU et revue croisée

Les tests `tests/v2/test_neural*.py` donnent **24 réussites** consignées dans `artifacts/v2_16000/neural_tests/tests-final.log`. Ils couvrent les gradients, les masques, l’horloge, les deux sens, l’absence de voisin répété, les replis, le bootstrap et les graphiques. Une perturbation intégrale des quatre prix M1 après une coupure conserve les séquences antérieures, voisins, votes et décisions d’un siamois gelé. Les quatre encodeurs passent aussi un test de perturbation des tenseurs futurs. Deux avertissements NumPy signalent un futur changement de conversion des mois dans `native.py`. Le contrôle de l’archive HTML vérifie le contenu sérialisé des appels et graphiques. Un essai distinct dans V8 avec les éléments du navigateur simulés a vérifié le dessin des huit graphiques et la navigation aller-retour sur trois alertes par fichier. La trace est conservée dans `graph-navigation.json`. Le rendu sur écran réel reste à vérifier.

Le script reproductible `tests/v2/test_neural_audit.py` vérifie que les marqueurs de reprise sont inchangés entre début et fin. Il réexécute les poids sur CPU pour 512 actualisations de test espacées régulièrement par modèle, puis rejoue calibration, seuils et conflits. Un second contrôle ciblé retient les 512 actualisations de test les plus proches des deux seuils effectifs, sans consulter les issues. Les échantillons peuvent se recouper. Il contrôle que tous les voisins de chaque sens sont des représentants distincts du train et reproduit le vote de chaque minute. Sur l’échantillon régulier, les groupes servent à reconstruire indépendamment leurs représentants et à refaire la recherche exhaustive sur les vecteurs de requêtes recalculés sur CPU. Il masque ensuite séparément les cinq branches sur 512 contextes de validation interne, sans réajustement. Une différence positive de Brier indique une dégradation au masquage. Ce diagnostic mesure une sensibilité et peut refléter le décalage induit par le masque. La validation a déjà servi au choix d’époque. Les ablations réajustées des descripteurs sont rapportées dans le lot prévision.

La revue de `tab.py`, `tab_risk.py`, `splits.py` et du kit a contrôlé les coupures, l’actualisation avec marge, l’ajustement du centrage, le masquage des issues hors pli et la comparaison sur dates communes. Les banques tabulaires utilisent un représentant par épisode sur 28 jours ou journée négative, y compris lorsque le siamois du kit apprend une cible à 14 jours. Le contrôle recalcule les distances exhaustives et les incidences Aalen–Johansen avec `vol25_v21.risks.incidence` sur 256 décisions de test par sens et par méthode. Les cas sans support empirique à 14 jours sont comptés séparément. Les prédictions binaires utilisent alors la fréquence d’apprentissage. Les estimateurs de quantiles exigent des trajectoires complètement observées et un délai complet de 14 jours avant la fin du pli pour leur évaluation.

### Fichiers des contrôles complémentaires

Après gel, chaque profil a son répertoire sous `artifacts/v2_16000/neural_tests/`.

| Fichier | Mesure |
|---|---|
| `parity.csv` | Débit d’inférence en fenêtres par seconde, pic de mémoire PyTorch allouée en Mo, durée de la tâche, contrôle FP32 et BF16 au voisinage des seuils bruts et parité CPU aux seuils effectifs. Les temps d’inférence excluent la création des entrées et les transferts. |
| `distinct.csv` | Reproduction des votes et nombre de requêtes avec voisins d’issues différentes. |
| `mask_validation.csv` | Sensibilité des scores bruts sur validation interne, par branche, modèle, sens, graine et pli. |
| `tab_cross_review.csv` | Rappel et écarts d’incidence sur les témoins du spécialiste prévision. |
| `paired_brier.csv` | Brier sur les mêmes minutes résolues et réduction de la perte par rapport au témoin. |
| `checkpoints.json` | Empreintes des étapes de production lues par le contrôle de parité. |

Le contrôle complémentaire `test_neural_brier.py` utilise une différence de pertes **témoin moins candidat**. Un gain positif correspond à une amélioration. Chaque probabilité archivée est comparée à la fréquence historique du train, sauf la copie du consensus avec seuil commun. S’ajoutent les votes contre leur sonde, le consensus enrichi contre le consensus, le témoin de contexte natif contre le témoin V1 et le siamois du kit contre le kNN. Les tirages appariés par blocs circulaires de 28 jours conservent les jours sans observations résolues et recalculent les dénominateurs à chaque tirage. Les intervalles ponctuels à 95 % proviennent de 20 000 tirages. La correction de Holm porte sur les tests unilatéraux centrés de toutes les comparaisons de Brier calculables du profil. Cette analyse supplémentaire suit le gel des sorties. Elle ne sélectionne aucun modèle et ne vaut pas validation prospective.

## Vérification sur janvier à mars 2022

La campagne réduite contient 129 600 minutes de test, cinq épisodes baissiers et quatre haussiers. L’entraînement des réseaux utilise huit épisodes positifs en baisse et cinq en hausse. Les 259 153 minutes d’inférence représentent 17 278 actualisations. Les quatre cartes ont exécuté neuf ajustements. Le diagnostic numérique cible les 512 sorties les plus proches des seuils bruts du 99e centile de validation par essai. Les 4 608 comparaisons ont donné 74 changements de décision en BF16 et aucun sur CPU FP32. La campagne reste en FP32. Aux seuils effectifs de test, les décisions CPU et GPU concordent sur 4 608 comparaisons régulières et sur 4 608 contrôles proches des seuils. Le bloc de calibration baissier ne contient aucun succès parmi 450 observations retenues. Les scores correspondants n’ont donc pas de calibration empirique.

Les quatre banques apprises ont reproduit les votes sur les 138 224 consultations directionnelles d’actualisation, sans groupe répété. Le rappel comparé à la recherche exhaustive vaut 100 % sur 1 024 requêtes, sans changement de vote. Les mesures cumulées sur ces échantillons donnent 0,81 ms pour l’arbre et 2,24 ms pour la référence brute. Les 40 fiches documentent 91 099 consultations liées à des alertes, toutes avec sept voisins. Quatre blocs temporels et une seule graine limitent l’interprétation. Aucune comparaison entre graines n’est possible sur ce profil.

Sur les deux banques tabulaires, 1 024 requêtes de test ont un rappel de 100 % et un écart maximal d’incidence de 2,97 × 10⁻⁸ sur sept horizons. Parmi elles, 134 n’ont pas de support à 14 jours. Les tables CPU sont conservées dans `artifacts/v2_16000/neural_tests/smoke/`. Le dossier technique `neural_tests/neural` correspond à un essai pilote antérieur et ne participe à aucune conclusion.


Sur les 74 comparaisons exploratoires de Brier du profil réduit, quatre franchissent 5 % après Holm. Il s’agit des votes contre leurs sondes en baisse, précisément le sens sans calibration. Le consensus enrichi donne un écart de +0,00644 en baisse et +0,00021 en hausse face au consensus, avec des valeurs ajustées de 0,140 et 1,000. La durée de 90 jours ne représente qu’un peu plus de trois blocs de 28 jours.

## Recherche 2023 et 2024

Chaque pli utilise les graines 42 et 137 et un échantillon d’apprentissage de 8 192 contextes. Le premier train comporte 38 épisodes positifs représentés à la baisse et 31 à la hausse. Le second en compte 49 et 48. Les calendriers d’inférence, blocs de calibration et de seuils compris, comptent respectivement 654 959 et 656 459 minutes pour 43 698 et 43 805 actualisations. Ces nombres ne désignent pas des essais indépendants.

### Performances et précision numérique

L’étape neuronale a duré 73,28 s, préparation comprise, avec 10, 9, 9 et 8 ajustements sur les quatre NVIDIA L40S. Sur les 36 ajustements, 16 ont retenu la première époque, 7 la deuxième, 4 la troisième, 3 la quatrième et 6 la cinquième. Seuls 13 ont atteint le plafond de cinq époques avant l’arrêt anticipé.

Le tableau donne les médianes des débits d’inférence en fenêtres par seconde sur les quatre couples pli-graine de chaque modèle. Chaque mesure retient la médiane de trois passages après échauffement, avec synchronisation sur GPU. Le pic de mémoire est le maximum PyTorch en Mo sur ces quatre essais. La dernière colonne donne le total des changements de décision en BF16 sur 2 048 contrôles par réseau autour des seuils **bruts de validation**.

| Modèle | GPU FP32 | CPU FP32 | GPU BF16 | Pic Mo | Écarts BF16 |
|---|---:|---:|---:|---:|---:|
| Transformer croisé | 226 850 | 11 999 | 183 138 | 376,1 | 146 |
| LSTM | 3 420 300 | 163 154 | 1 317 494 | 280,7 | 91 |
| Mamba | 1 741 490 | 24 565 | 1 605 821 | 299,1 | 77 |
| PatchTST | 151 775 | 3 712 | 340 627 | 939,7 | 45 |
| Siamois | 2 206 456 | 68 191 | 1 589 810 | 271,5 | 269 |
| SupCon | 2 115 625 | 67 995 | 1 528 785 | 270,7 | 623 |
| TCN | 1 285 321 | 40 511 | 1 044 711 | 280,9 | 104 |
| Triplets | 2 316 477 | 69 352 | 1 658 531 | 271,2 | 919 |
| TS2Vec | 2 111 265 | 69 723 | 1 541 134 | 289,6 | 185 |

Le recalcul GPU FP32 de ces 18 432 fenêtres ciblées conserve toutes les décisions. Le CPU FP32 en change deux pour le LSTM et le BF16 en change 2 459. Les écarts maximaux de score brut face à la prédiction GPU FP32 originale valent respectivement 0,000161, 0,000137 et 0,006059. La concentration de cet échantillon au voisinage des seuils empêche d’extrapoler ces proportions à toute la série. La campagne conserve les scores et signaux GPU FP32 archivés.

Les 32 banques contiennent entre 84 et 129 représentants. La recherche par arbre a retrouvé les mêmes voisins et les mêmes votes que la référence directe sur 4 096 consultations contrôlées, avec 8,72 ms cumulées contre 57,89 ms pour le calcul exhaustif. Ce gain de temps ne comprend ni l’encodage ni la constitution des banques.

### Contrôles aux seuils effectivement appliqués

Le CPU reproduit les 18 432 décisions régulièrement espacées du test. Sur les 18 432 contrôles proches des seuils effectivement utilisés, trois décisions changent pour le LSTM de graine 42, deux en 2023 et une en 2024. Les deux échantillons peuvent se recouper. Le BF16 est resté limité au contrôle des seuils bruts.

Les 1 400 048 consultations directionnelles des représentations apprises sur toute la période d’inférence donnent sept groupes d’apprentissage distincts chacune, dont 1 274 301 avec un mélange d’issues. Le vote est reproduit pour chaque minute. Sur les 16 384 comparaisons directionnelles de test réparties entre ces 32 banques, les vecteurs recalculés sur CPU et la recherche exhaustive donnent un rappel de 100 %, sans variation de vote ni d’alerte.

La règle de production choisit le représentant en minimisant la somme des carrés des écarts au centre du groupe. Prendre la racine avant la minimisation modifie le départage dans quatre groupes de deux observations, dont les distances au centre sont théoriquement égales. Les différences de distance au carré sont de l’ordre de 10⁻¹⁵ ou moins. Cette variante change 43 votes sur 16 384, sans effet sur les alertes contrôlées. Les colonnes préfixées par `alternative_` en conservent le détail.

La contre-expertise des voisins tabulaires sur 4 096 consultations confirme un rappel de 100 % et un écart maximal de 2,97 × 10⁻⁸ avec les incidences du kit sur les sept horizons. Le suivi empirique de 581 consultations est insuffisant à 14 jours. La présence de voisins distincts ne garantit donc pas l’observation de tout l’horizon.

### Répétition des motifs

[Les 160 fiches de recherche](../../artifacts/v2_16000/research/families/index.html) recensent 2 799 045 consultations liées aux alertes, toutes pourvues de sept voisins. Les épisodes, signaux M1 répétés et consensus communs à plusieurs représentations ne doivent pas être additionnés comme observations indépendantes. Dix-huit fiches directionnelles ne retrouvent aucun exemple dans le test. Sur les 138 fiches évaluables dans chacune des deux moitiés temporelles, 35 ont un écart de précision positif dans les deux moitiés et 41 ont un écart négatif dans les deux.

Huit fiches ont un intervalle ponctuel entièrement positif et onze un intervalle entièrement négatif. Une hausse apparente de 60,75 points pour SupCon, famille 3 de 2023, graine 42, ne concerne que 30 minutes d’un seul épisode et d’un seul bloc. Ce cas illustre la fragilité des intervalles conditionnels aux blocs contenant au moins une observation de la famille. Les 24 comparaisons de partitions donnent un indice de Rand ajusté médian de 0,157 entre années à graine constante et de 0,187 entre graines à année constante. Le changement simultané d’année et de graine donne une médiane de 0,103. La reproductibilité des partitions reste faible.

### Sensibilité aux branches

Sur les 72 mesures de validation interne par branche, toutes méthodes, graines, années et directions confondues, le masquage de M1 dégrade 43 Brier et donne une différence moyenne de +0,00603. Les autres résultats sont M5 avec 38 dégradations et +0,00062, M15 avec 36 et −0,00056, H1 avec 28 et −0,00420, H4 avec 21 et −0,00871. Les deux signes existent pour chaque branche. Les écarts sont descriptifs, avec partage de l’historique et de la validation entre essais.

### Comparaison appariée des prévisions

Les fenêtres de calibration de 2023 contiennent 1 succès sur 573 observations retenues en baisse et 220 sur 525 en hausse. Celles de 2024 donnent 284 sur 534 et 122 sur 621. Aucun repli pour classe absente n’a été nécessaire. L’unique observation positive de 2023 en baisse rend la calibration particulièrement fragile.

La fréquence historique correspond au taux d’apprentissage des décisions résolues du sens considéré. La ligne de chaque année et sens est répétée pour les deux graines, sans doubler l’effectif d’épisodes. L’amélioration mesure le Brier du consensus moins celui du consensus enrichi de voisins. Les Brier plus faibles indiquent une meilleure prévision.

| Année | Sens | Graine | Épisodes | Fréquence | Consensus | Avec voisins | Amélioration |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023 | Baisse | 42 | 25 | 0,18286 | 0,23555 | 0,23555 | +0,000004 |
| 2023 | Baisse | 137 | 25 | 0,18286 | 0,23556 | 0,23555 | +0,000004 |
| 2023 | Hausse | 42 | 22 | 0,24536 | 0,24928 | 0,24637 | +0,002909 |
| 2023 | Hausse | 137 | 22 | 0,24536 | 0,24825 | 0,24577 | +0,002472 |
| 2024 | Baisse | 42 | 28 | 0,18664 | 0,27378 | 0,27227 | +0,001504 |
| 2024 | Baisse | 137 | 28 | 0,18664 | 0,27373 | 0,27249 | +0,001234 |
| 2024 | Hausse | 42 | 31 | 0,24592 | 0,28896 | 0,28586 | +0,003096 |
| 2024 | Hausse | 137 | 31 | 0,24592 | 0,28722 | 0,28373 | +0,003488 |

Les huit écarts favorables au consensus enrichi ont une valeur ajustée de 1 après Holm. Les deux consensus ont systématiquement un Brier plus élevé que la fréquence historique. Sur les 320 comparaisons de Brier, deux franchissent le seuil ajusté de 5 %. Le vote triplet gagne 0,000016 face à sa sonde en baisse en 2023 pour la graine 137, avec une valeur ajustée de 0,0319. Le vote SupCon gagne 0,004143 en baisse en 2024 pour la graine 42, avec une valeur ajustée de 0,0160. Aucune méthode ne franchit ce seuil face à la fréquence historique. Le recalcul indépendant des Brier concorde à 7 × 10⁻¹⁵ près avec `evaluation/classification.csv`, avec les mêmes effectifs d’épisodes. Ce résultat ne démontre aucun avantage économique.

Les intervalles, les témoins et les mesures par méthode sont consultables dans [paired_brier.csv](../../artifacts/v2_16000/neural_tests/research/paired_brier.csv). La reproduction des décisions se contrôle dans [parity.csv](../../artifacts/v2_16000/neural_tests/research/parity.csv), les voisins dans [distinct.csv](../../artifacts/v2_16000/neural_tests/research/distinct.csv) et [tab_cross_review.csv](../../artifacts/v2_16000/neural_tests/research/tab_cross_review.csv), les sensibilités dans [mask_validation.csv](../../artifacts/v2_16000/neural_tests/research/mask_validation.csv).
