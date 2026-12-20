# V3 · Quelle part du résultat dépend des ajouts et de l’inversion ?

Le lot 2 mesure les décisions de référence, sans réentraînement. Les archives antérieures sont lues en local. Les unités de résultat sont des unités de prix pondérées par les quantités. La conversion en monnaie ou en points MT5 reste inconnue. Les calculs et journaux sont dans [les tables de travail](../../artifacts/v3_vol25/stats/) et [les exports](../../reports/v3_vol25/comparaisons/).

## Résultat apparié

Sur les 1 672 journées UTC de la trajectoire continue, 1 598 comptent 1 440 minutes. Les 74 autres restent dans les comptes, avec leur résultat réel détaillé dans `portefeuilles_journaliers.csv`. Le fichier `calendrier.csv` expose les masques. Le moteur garde les lignes ouvertes et valorise leur liquidation en fin de journée. Sur les journées complètes, les neuf résultats sont négatifs.

| Politique | Net par jour | Pire repli observé | Quantité × minutes | Jours exposés |
|---|---:|---:|---:|---:|
| SI | −11,99 | 47 836,71 | 156 839 | 569 |
| SM | −58,08 | 129 883,59 | 396 766,75 | 739 |
| FI | −13,83 | 43 667,16 | 174 598,75 | 569 |
| FM | −55,69 | 129 763,72 | 495 824 | 739 |
| NI | −11,46 | 25 235,01 | 117 839,25 | 569 |
| NM | −11,85 | 43 129,39 | 227 275,25 | 741 |
| NE | −11,46 | 25 235,01 | 117 839,25 | 569 |
| SE | −11,99 | 47 836,71 | 156 839 | 569 |
| FE | −13,83 | 43 667,16 | 174 598,75 | 569 |

Le plafond commun laisse de fortes différences d’exposition consommée. Le repli est mesuré depuis le dernier sommet de la trajectoire continue, y compris sur les journées sans position. Dans `niveaux.csv`, les échantillons `all`, `outside`, `continuous` et `incomplete` désignent les jours complets, les jours complets hors vidéos et paniers les recouvrant, tous les jours puis les jours incomplets seuls. La concentration est mesurée par la part des cinq meilleurs jours dans la somme des gains journaliers positifs. Les quantités de décisions portent sur le jour du signal. Les entrées de paniers portent sur le jour du remplissage.

| Contraste | Écart quotidien | Intervalle à 95 % | Jours de divergence | Hors vidéos, 1 564 jours |
|---|---:|---:|---:|---:|
| F moins S | +0,28 | [−21,07 · +20,42] | 100 | −1,16 |
| I moins M | +43,98 | [−58,11 · +147,53] | 540 | +46,37 |
| Interaction | −4,23 | [−37,81 · +30,47] | 71 | +0,94 |

Les trois tests ont une probabilité ajustée de 1,00. Le signal d’un avantage reste indéterminé. La différence provient entièrement de la conduite de liquidation sur les alertes atteintes par I et E. I moins E vaut zéro dans les trois lignes, sans aucune inversion spéciale après alerte locale dans les portefeuilles continus. Les douze ouvertures inverses journalisées correspondent à deux instants de rupture de fond et donnent douze pertes. Ces politiques réutilisent les mêmes prix. L’effet propre de la réentrée spéciale est non identifiable. E moins M vaut +46,09 en strict, +41,86 en flexible et +0,39 sans ajout. FI moins SI vaut −1,84 et FM moins SM +2,39.

### Méthode vérifiable

- `stats_blocks.py` réconcilie le CSV avec le Parquet et vérifie la conservation des soldes. Les coefficients gelés s’appliquent à la matrice complète. Un second calcul avec le lecteur CSV de la bibliothèque standard reconstruit chaque variation depuis les soldes et recalcule les effets par différences simples. `controle.json` contient le résultat. Un calendrier manquant, un scénario indisponible ou un doublon provoque une erreur, sans attribution de zéro.
- Les divergences quotidiennes comptent un jour au plus quand le vecteur des actions à un instant diffère selon les coefficients du contraste. Une absence de réévaluation spéciale sans ordre est assimilée à WAIT pour cette mesure. Les jours avec écart financier non nul sont comptés séparément.
- `contrastes.csv` utilise 20 000 rééchantillonnages circulaires de blocs sur le calendrier, graine 42. Tous les comptes et leurs dénominateurs partagent les mêmes blocs. Les jours masqués gardent leur place et un poids nul. Le dernier bloc est tronqué à la longueur du calendrier. Les bornes sont les quantiles 2,5 et 97,5 %. Le test bilatéral compare la distance à zéro à celle des tirages centrés avec correction d’une unité au numérateur et dénominateur. Les 56 jours couvrent le plafond de détention de 42 jours. Les blocs de 28 et 84 jours et l’exclusion des vidéos sont des sensibilités. Holm traite ensemble les trois tests principaux, puis séparément les seize attributions secondaires, pour chaque bloc et échantillon. Les écarts de risque sont des contrastes sur les replis maximaux de chaque politique et les expositions cumulées.
- `stats_attribution.py` reconstruit la variation journalière de chaque ligne depuis les prix de remplissage, de clôture et de sortie. Les frais sont provisionnés à l’ouverture. Les sommes des valeurs, frais et expositions sont vérifiées par jour, les nets aussi par ligne. `attribution_jour.parquet` et `performance_stratifiee.csv` distinguent année calendaire, sens et régime observé à l’entrée du panier. Chaque strate est rapportée à tous les jours de l’année observée. Les pertes et gains rendus de paniers sont rattachés à leur année de sortie. Les intervalles descriptifs annuels utilisent 2 000 tirages de 56 jours avec moins de huit blocs effectifs. Les graines ne multiplient aucune mesure déterministe.

## Même état, décisions différentes

`paires.parquet` identifie le portefeuille qui fournit le préfixe. Le sens de chaque effet est gauche moins droite. `effets_locaux.csv` compare les états avec sept jours de suivi disponibles. Les trous suivent la liquidation conventionnelle, avec une sensibilité sur les fenêtres sans trou. Sur le préfixe FI, 209 occasions d’ajout ont le suivi requis et F diffère de S à 52 occasions. L’effet moyen conditionnel vaut +23,31, avec 26 conséquences positives et 26 négatives et un repli supérieur de 971,00 en moyenne. Sur le préfixe FM, 80 des 425 occasions diffèrent, avec −184,82 en moyenne et +1 243,13 de repli. Les lignes locales ne s’additionnent pas. L’intervention I après maintien préalable du panier n’est possible que sur une date supplémentaire dans ces essais. Les renversements ultérieurs à une rupture doivent rester distingués de la décision immédiate. Les délais sans rentrée sont bornés par la fin des sept jours.

`apport_ajouts.csv` distingue le retrait à sorties identiques et la réexécution sans cet ajout. `echecs.csv` conserve chaque ajout néfaste selon au moins un calcul, avec son état et ses effets ultérieurs. La somme des effets à sorties fixes fournit l’attribution comptable des lignes. Celle des interventions avec réexécution n’a pas cette interprétation.

`controles.csv` et `stress.csv` utilisent le même masque journalier. Les délais FI de 1 et 7 jours appliqués au signal donnent −35,64 et −36,40 par jour. Avec 64 permutations des dates appariées, 75 % des simulations font au moins aussi bien que FI. Avec des sens tirés aux dates réelles, 43,75 % font au moins aussi bien. Ce sont des fréquences descriptives. FI vaut −5,96 sans coût, −21,70 au double coût et −16,72 à cinq minutes. L’entrée unique dimensionnée sur le passé vaut −13,80 avec une exposition continue de 162 848,16 contre 178 978,50 pour FI. L’abstention vaut zéro.

## Événements et périodes calmes

`stats_events.py` reconstruit les huit catalogues V2 sur 2 406 903 M1 closes avant la réserve et compare chaque jambe disponible de l’ancienne archive. `catalogue.parquet` distingue pivot, confirmation, première traversée, fermeture, relation au parent et reprises. Sur les hauts et bas, les changements de direction à 4 000, 8 000, 16 000 et trois ATR donnent 161, 308, 244 et 288 grandes jambes. Les nombres accessibles après confirmation sont 65, 112, 67 et 91. L’ATR H4 indisponible reprend le repli conventionnel à 8 000 de V2. Les extrêmes sont rétrospectifs. `impulsions.csv` conserve les variantes sur clôture, les fins incomplètes et la vérification de l’invalidation avant 14 jours.

Avec une confirmation à 8 000, la base de 935 alertes contient 793 résolutions et 232 succès, soit 29,26 %, à comparer aux 1 245 196 succès sur 4 143 750 résolutions M1 dans les deux sens, soit 30,05 %. Les 112 jambes accessibles concernent le sommet de leur propre trajectoire. `episodes.parquet` regroupe toutes les fenêtres réussies qui se chevauchent par sens, puis fusionne les deux sens. Les 195 groupes directionnels donnent 69 périodes disjointes. `reconciliation.json` distingue ces populations.

`anticipation.parquet` et `anticipation.csv` reprennent le consensus V2 de chaque graine, pour toutes les minutes signalées et pour le début de chaque suite ininterrompue. Les abstentions figurent au dénominateur des minutes examinées. Le même sens est évalué à la prochaine clôture H4 valide à l’heure prévue, sans obligation d’accord H4. Une H4 indisponible exclut la paire. En 2024, graine 42, les premiers signaux vendeurs intrabougie ont 123 minutes d’avance médiane. Sur 2 110 paires résolues, 252 réussissent en M1 et 245 en H4. Ce nombre de paires surestime largement le nombre d’épisodes indépendants.

## Prévisions et motifs

Les 10 027 interrogations H4 avec une M1 de clôture comprennent 9 952 bougies complètes et 9 932 instants avec historique suffisant pour la règle. `horizons.csv` conserve les sept échéances, expirations, invalidations, disponibilités, deux priorités de contact et censures. `detection_reference.csv` décrit le signal de marché avant l’état du portefeuille. Le rappel porte sur les groupes directionnels M1 qui offrent une occasion H4 avec estimation dans la strate. Les faux positifs sont rapportés aux semaines observées de l’année, y compris les périodes calmes. Le délai porte sur le début du groupe, l’avance sur la résolution du succès. `calibration_reference.csv` compare les prévisions de chaque cellule à leur fréquence ultérieure, leur score de Brier et leur concentration avec 20 000 réplications de blocs de 56 jours. La faible profondeur annuelle interdit une forte conclusion.

`stats_patterns.py` teste séparément seize motifs et deux directions. Les fenêtres hors exemples écartent les 14 jours de suivi et latences avant les vidéos et vingt H4 après, sans modifier le modèle figé sur le passé. `motifs.parquet` expose chaque date et sa classe exclusive, avec priorité au succès puis à l’amplitude de 12 000 à 16 000 avant invalidation, puis au succès opposé. Les données incomplètes restent signalées. « Précurseur H1 » est vide par construction car une cassure H1 courante ne peut précéder la dernière H4 enregistrée. Ce résultat est conservé. La succession réellement observable « confirmation H4 après H1 » complète le test exploratoire.

`motifs.csv` compare chaque présence aux absences de même année, régime de volatilité et signe du déplacement de six H4. Chaque témoin de la cellule reçoit le poids du nombre de présences divisé par le nombre d’absences. Les cellules sans recouvrement sont exclues du contraste. Le net exploratoire d’une ligne de 0,25 est évalué à partir de l’ouverture à +1 minute et de l’ouverture une minute après la résolution, coût 100 par unité. Il s’agit d’observations isolées qui peuvent se chevaucher. Les intervalles descriptifs utilisent 5 000 réplications calendaires de 56 jours à poids fixés, avec Holm sur les 64 emplacements par échantillon, y compris les combinaisons indisponibles dans le décompte conservateur.

Hors vidéos, les signaux filtrés vendeurs réussissent 124 fois sur 428, dans 28 groupes de succès. Les achats réussissent 43 fois sur 127, dans 13 groupes. L’effet moyen sur le net isolé face aux témoins est de +100,65 et −147,74 respectivement. Aucun des motifs évaluables n’établit d’avantage après correction. Cette étude exploratoire ne justifie aucune sélection sur les mêmes dates.

## Reproduire et reprendre

La campagne exige les sorties validées des lots données, référence, portefeuilles et témoins. Les quatre étapes disposent de contrôles d’empreintes indépendants. Le premier lancement a été suivi de deux reprises, dont une après interruption. Les étapes conformes ont été retrouvées dans `journal.jsonl`. Les treize tests ont réussi. La [revue indépendante](REVUE_2.md) nécessite en plus les archives des modèles.

```bash
source scripts/v3/env.sh
ps -u "$USER" -o pid,etime,cmd | grep '[v]ol25.v3.stats'
python -m vol25.v3.stats
python -m pytest -q -p no:cacheprovider tests/v3/test_stats.py
python -m vol25.v3.stats_review
```
