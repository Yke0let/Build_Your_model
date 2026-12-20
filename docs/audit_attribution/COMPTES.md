# Comptabilité et sorties du consensus V2.2

Les **17 entrées communes en 2024** ont le même résultat dans les deux graines. Les cinq gains stricts supplémentaires de la graine 42 proviennent des entrées différentes. La politique de maintien est la même. Sur les quatre lignes, le solde simulé du consensus est négatif, même à coût nul. L’unité provisoire est le prix affiché. Un solde en monnaie, le point MT5, le pas négociable et le spread restent inconnus.

## Reproduction

Depuis la racine, les mêmes commandes vérifient et reprennent le calcul.

```bash
source scripts/audit/env.sh
python -m pytest tests/audit/test_accounts.py -q -p no:cacheprovider
python -m vol25.audit.accounts
```

[Code](../../src/vol25/audit/accounts.py) et [tests](../../tests/audit/test_accounts.py). Le [dossier de sortie](../../artifacts/v2_16000/audit_attribution/accounts/) contient les tableaux cités, les empreintes SHA-256 dans `.checkpoints/accounts.json` et le journal des étapes. Le verrou vérifie l’exclusivité de l’auteur. Le calcul relit les empreintes V2, les décisions, les actions archivées et les paramètres de sortie, avec trois processus CPU au plus. Aucune optimisation du modèle.

Le moteur V2 rejoue les 105 scénarios de chaque bloc. Les rejets, le sens, les indices, les excursions, les ordres, le motif et l’heure de sortie concordent avec les archives. Contrôles directs des horodatages et prix M1, du solde en centièmes, des coûts, des jours et du rapprochement par transaction. Tous les livres concordent sur **78 062 lignes de recherche et 1 291 du pilote**, avec répétitions de stratégies. Les tests isolent les deux sens, l’égalité au seuil, le centième supplémentaire, la latence, le prix modifié, les doubles contacts, les trous, les rejets et les blocs sans support. Le rejeu partage la fonction `ledger` d’origine et ne vérifie pas à lui seul l’ensemble des hypothèses d’exécution.

## Soldes et jours

Une clôture de décision i autorise l’ouverture i+2, 60 secondes plus tard, si la série reste continue. Les deux sens partagent un prix assimilé au milieu de cotation. Le brut vaut le sens (+1 achat, −1 vente) multiplié par la variation de prix. Le coût hypothétique de 100 par aller-retour incorpore les frictions en une seule déduction. Chaque année comprend tous les jours UTC, jours sans transaction inclus. Le journal V2 crédite le jour contenant la seconde précédant la sortie, donc la veille si elle intervient à minuit. La dernière liquidation et le dernier suivi s’arrêtent le 31 décembre 2024 à 23 h 59 UTC.

| Année / graine | Jours | Positions | Brut | Frais totaux | Net | Net / jour | Achats nets | Ventes nettes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2023 / 42|365|87|−279 479,15|8 700|−288 179,15|−789,53|−76 734,11|−211 445,04|
|2023 / 137|365|87|−277 582,18|8 700|−286 282,18|−784,33|−82 519,30|−203 762,88|
|2024 / 42|366|88|−128 224,97|8 800|−137 024,97|−374,39|3 861,51|−140 886,48|
|2024 / 137|366|78|−228 903,45|7 800|−236 703,45|−646,73|−89 100,00|−147 603,45|

Le pilote de 90 jours début 2022, graine 42, donne 12 entrées, 4 franchissements et 1 gain strict. Les deux profils emploient la même grille sur décisions constantes. Les nets quotidiens de `fees.csv` sont séparés par profil.

| Profil / graine | 0 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|
| Pilote / 42 |−83,93|−90,60|−97,27|−110,60|
| 2023 / 42 |−765,70|−777,61|−789,53|−813,37|
| 2023 / 137 |−760,50|−772,42|−784,33|−808,17|
| 2024 / 42 |−350,34|−362,36|−374,39|−398,43|
| 2024 / 137 |−625,42|−636,08|−646,73|−668,04|

## Franchissement, conservation et potentiel

F indique une excursion favorable brute strictement supérieure à 16 000 pendant la position. G indique un net final strictement supérieur à 16 000, donc un brut d’au moins 16 100,01. La colonne V2 `realized_rate` utilise le brut. Ici `realized` suit `net_rate`. Tous les G ont un F sur les deux profils. La conservation est la part des F suivis de G. Le montant des seules pertes sans F exclut les petits gains, également intégrés dans le net sans F.

| Année / graine | F et G | F seul | G seul | Aucun | Conservation | Net sans F | Pertes sans F | F après sortie seulement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|2023 / 42|5|8|0|74|38,46 %|−436 523,05|−470 745,80|3|
|2023 / 137|5|9|0|73|35,71 %|−430 156,93|−469 466,61|3|
|2024 / 42|10|4|0|74|71,43 %|−457 354,18|−495 053,54|8|
|2024 / 137|5|10|0|63|33,33 %|−387 962,37|−412 179,27|3|

`summary.csv` et `pilot.csv` donnent les totaux et chaque sens séparé. `trades.parquet` conserve les colonnes d’origine avec identifiant année-graine-rang physique à partir de zéro. `consensus.csv` et `fixed.csv` isolent les cas liés par `base_id`. Les dates sont en secondes UTC, −1 indique une absence.

- `first_target` date le premier dépassement observé à l’ouverture ou connu à la clôture M1. Une limite préalable peut servir 16 000,01 brut et donc 15 900,01 net. Sur une barre terminale de stop, de cible ou de sortie à l’ouverture, seuls l’ouverture et le prix servi bornent les visites. Un double contact non ordonné favorise le stop, puis la variante `target_high` teste l’autre priorité. Zéro ambiguïté signalée dans les livres de recherche.
- `mfe`, `mae`, `given_back` et `best_net` mesurent l’excursion favorable, l’adverse en valeur positive, le gain rendu depuis le sommet et la borne favorable moins frais. Un extrême intraminute ne garantit pas l’exécution. `first_market_time` est la première ouverture continue au-delà du seuil brut accessible avec la latence V2 après au moins une clôture détenue. `first_exec_time` inclut également la liquidation observée. `best_exec_net` et `best_exec_time` donnent le maximum sur ces prix exécutables en simulation, sélectionné a posteriori. Toutes les positions F du consensus ont une telle ouverture.
- `remaining` est l’excursion du maintien depuis l’entrée avec invalidation V2. `post_peak` et `post_best_net` décrivent séparément le potentiel brut et net depuis le prix initial, uniquement sur les barres entièrement postérieures à la liquidation, sans nouvelle invalidation. Le suivi cesse à la première interruption, à la fin du pli ou après 20 160 minutes depuis l’entrée. `post_reason`, `post_end` et `post_minutes` indiquent la limite. Un suivi vide laisse le potentiel manquant. Une entrée censurée peut encore évoluer en dehors de cette fenêtre.

## Appariement et sorties imposées

`seeds.csv` couvre 105 scénarios. Le signal des dix règles déterministes est identique sur 100 % des décisions. Le consensus coïncide sur 489 572 / 525 389 clôtures en 2023 et 505 759 / 526 903 en 2024. Si au moins un signal est actif, les proportions tombent à 98 961 / 134 778 (73,43 %) et 11 521 / 32 665 (35,27 %). Aucun signal simultanément opposé. Les positions antérieures bloquent de nouvelles entrées. Pour les variantes à entrées imposées, le signal est le sous-ensemble accepté du consensus.

L’appariement de `pairs.csv` exige année, scénario, instant de remplissage et sens identiques. Chaque ligne commune du consensus a les mêmes prix, date de sortie, franchissement, motif et solde.

| Année | Groupe | Entrées | F | G | Net |
|---|---|---:|---:|---:|---:|
|2024|Commun|17|3|2|−26 806,92|
|2024|42 seul|71|11|8|−110 218,05|
|2024|137 seul|61|12|3|−209 896,53|
|2023|Commun|28|4|0|−129 097,78|
|2023|42 seul|59|9|5|−159 081,37|
|2023|137 seul|59|10|5|−157 184,40|

Les politiques suivantes gardent l’entrée, le sens, le prix et les frais du consensus. Le tableau donne le net par jour. Le maintien laisse passer les corrections jusqu’à l’invalidation de 8 000, la fin du délai ou une interruption. L’échéance courte V2 comporte 1 441 barres avec invalidation. Le témoin factoriel V2.2 utilise 1 440 barres sans stop.

| Sortie `fixed_` | 2023 / 42 | 2023 / 137 | 2024 / 42 | 2024 / 137 |
|---|---:|---:|---:|---:|
|hold|−789,53|−784,33|−374,39|−646,73|
|target et target_high|−629,65|−568,65|−641,40|−408,37|
|trailing|−240,15|−260,54|−162,81|−149,81|
|time24|−241,74|−127,50|−114,09|14,99|
|reverse|−229,09|−240,20|−387,52|−406,17|
|policy|14,70|−14,97|−117,20|−74,36|
|transition|−789,53|−784,33|−341,81|−588,45|
|dqn|−0,37|0,70|−99,45|−3,76|
|ppo|−789,53|−784,33|−18,36|−621,03|

`contrasts.csv` compare chaque variante au maintien. Les différences nettes appariées sont affectées au jour UTC d’entrée commun, jours inactifs à zéro. Bootstrap circulaire de 20 000 tirages, blocs de 28 ou 56 jours, dernier bloc tronqué à la longueur annuelle. IC ponctuel percentile à 95 %, p bilatérale sur les écarts absolus centrés, correction de simulation +1. Les 72 lignes comprennent 8 séries nulles et 2 à une seule date différente, sans test. Holm porte sur les 62 tests calculables de cette famille, tous blocs et plis réunis.

Seul le suiveur en 2023 graine 137 reste significatif dans cette famille aux deux longueurs. Écart de +523,80 par jour, IC [244,19 à 806,93] et [271,27 à 785,93], Holm 0,00915 et 0,00310. Son solde est encore de −260,54 par jour. Les politiques à durée raccourcie réduisent l’exposition sans autoriser une entrée supplémentaire. Les deux graines partagent chaque historique et les tests restent exploratoires. Aucune sortie n’assure un gain net récurrent.
