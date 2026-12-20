# Audit V2.2 du calendrier, du sens et des sorties

**La cassure ne démontre aucun avantage directionnel.** Dans les simulations archivées, les témoins obtiennent un résultat au moins aussi bon que le sien dans 61,72 % puis 62,89 % des cas. Le consensus se classe dans les trois derniers rangs des quatre séries. Les comparaisons factorielles ne mettent en évidence aucun avantage du calendrier, du sens ou de la sortie en portefeuille après correction de Holm sur les 72 tests de la famille. Les années déjà étudiées restent exploratoires.

## Reproduction des témoins V2

Les [8 192 tirages](../../artifacts/v2_16000/audit_attribution/factors/draws.csv) ont été régénérés à partir des alertes archivées. Les 8 192 lignes correspondent exactement au Parquet antérieur pour toutes les colonnes historiques. Le [contrôle de parité](../../artifacts/v2_16000/audit_attribution/factors/parity.json) et le [journal de 641 546 transactions simulées](../../artifacts/v2_16000/audit_attribution/factors/draw_trades.parquet) rendent cette vérification traçable.

Les décisions restent celles du test V2. Une graine **[42, année, graine du pli]** réinitialise le générateur NumPy pour chaque série. On tire un signe indépendant, équiprobable, en int8 pour chaque alerte non nulle dans l'ordre d'origine, y compris si le portefeuille refusera l'entrée. On rejoue les positions dans l'ordre. Une sortie différente peut déplacer l'entrée suivante. Les dix règles, `v1_32` et `native_32` sont comptées une fois par année. Pour `consensus` et `with_neighbors`, les deux graines sont conservées. On retrouve ainsi 16 séries par an × 2 ans × 256 tirages.

Tous les montants suivants sont nets par jour civil, en unités de prix provisoires. Le tableau inclut deux dénombrements distincts sur 256. Le rang sur 257 vaut 1 plus le nombre de témoins strictement supérieurs, le centile empirique est la part strictement inférieure. La synthèse des [32 distributions](../../artifacts/v2_16000/audit_attribution/factors/legacy.csv) fournit aussi minima, maxima, centiles, achats, exposition et asymétrie.

| Série | Année | Graine | Observé | Moyenne | 5 % | Médiane | 95 % | Rang | > 0 | ≥ observé |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cassure | 2023 | 42 | 76,30 | 169,84 | −234,02 | 176,55 | 572,96 | 159 | 184 | 158 |
| Cassure | 2024 | 42 | 395,14 | 482,04 | −53,33 | 504,43 | 956,16 | 162 | 238 | 161 |
| Consensus | 2023 | 42 | −789,53 | −13,57 | −338,38 | −39,71 | 334,83 | 257 | 116 | 256 |
| Consensus | 2023 | 137 | −784,33 | −5,13 | −378,73 | 5,49 | 339,18 | 256 | 131 | 255 |
| Consensus | 2024 | 42 | −374,39 | 347,47 | −93,60 | 348,76 | 760,78 | 255 | 232 | 254 |
| Consensus | 2024 | 137 | −646,73 | 201,84 | −173,08 | 220,63 | 549,56 | 257 | 207 | 256 |
| v1_32 | 2023 | 42 | 234,67 | 187,06 | −275,41 | 208,56 | 578,06 | 112 | 195 | 111 |
| v1_32 | 2024 | 42 | 499,07 | 349,17 | −102,77 | 341,42 | 757,26 | 82 | 229 | 81 |

Les proportions positives de la cassure sont **71,875 %** et **92,96875 %**. Les arrondis annoncés de 72 % et 93 % sont exacts. Les centiles empiriques de la règle sont 38,28 % et 37,11 %. Un tirage positif peut gagner beaucoup moins que le résultat observé. Ces fréquences décrivent les simulations, sans fournir un test indépendant.

### Exposition comparable et influence des extrêmes

L'exposition est la somme des minutes entre remplissage et sortie, divisée par 365 × 1 440 ou 366 × 1 440. L'écart vaut le résultat observé moins la moyenne des tirages à ±1 point de pourcentage d'exposition. La colonne redimensionnée multiplie séparément chaque gain témoin par le rapport des expositions observée et témoin avant de soustraire la moyenne. Ce calcul de sensibilité suppose une proportionnalité non démontrée. Conditionner sur le temps effectivement passé en position sélectionne aussi des trajectoires futures.

| Série | Année | Graine | Exposition observée | Moyenne témoin | Nombre comparable | Écart | Écart redimensionné |
|---|---|---:|---:|---:|---:|---:|---:|
| Cassure | 2023 | 42 | 99,72 % | 99,74 % | 256 | −93,54 | −93,48 |
| Cassure | 2024 | 42 | 99,71 % | 99,73 % | 256 | −86,91 | −86,77 |
| Consensus | 2023 | 42 | 83,92 % | 75,04 % | 0 | Indisponible | −771,89 |
| Consensus | 2023 | 137 | 84,02 % | 76,11 % | 0 | Indisponible | −777,22 |
| Consensus | 2024 | 42 | 75,08 % | 65,74 % | 1 | −1 287,20 | −765,45 |
| Consensus | 2024 | 137 | 62,19 % | 57,17 % | 21 | −984,52 | −860,31 |

La cassure présente une forte asymétrie positive des gains unitaires, avec des moments centrés réduits d'ordre trois de 1,94 puis 2,15. L'asymétrie des 256 nets quotidiens des témoins est de −0,07 puis −0,41. En retirant uniquement la meilleure écriture du résultat comptable, la cassure passe à **−67,27** puis **201,84** par jour. En retirant uniquement la pire perte, elle passe à 98,54 puis 417,34. Les moyennes des témoins privés de leur meilleur gain tombent à 17,73 puis 280,24. L'exercice garde le même calendrier et les autres positions. Aucune entrée libérée n'est réinventée. Sur le consensus, retirer la pire perte laisse les quatre soldes négatifs.

## Les onze scénarios positifs et leur dépendance

Les [44 lignes positives](../../artifacts/v2_16000/audit_attribution/factors/positives.csv) proviennent du filtre « net strictement positif sur chaque année et chaque graine » appliqué à toutes les stratégies économiques. Le onzième scénario **v1_32** utilise une régression logistique sur la représentation V1 et la cible V2, voir [reference.py, fonction representation](../../src/vol25/v2/reference.py#L71). Seuls ses signaux archivés interviennent ici. Les décisions, les dates d'exécution, les sens et les montants de ces onze séries sont identiques entre les deux graines pour chaque année.

| Identifiant | 2023 | 2024 |
|---|---:|---:|
| rule_body | 598,33 | 813,65 |
| rule_breakout | 76,30 | 395,14 |
| rule_compression | 362,62 | 633,20 |
| rule_double_w_m | 192,68 | 893,95 |
| rule_engulfing | 357,95 | 707,44 |
| rule_mean_reversion | 225,88 | 773,27 |
| rule_momentum | 213,57 | 811,17 |
| rule_rejection | 267,11 | 798,38 |
| rule_tweezers | 719,03 | 565,56 |
| rule_wick | 67,51 | 591,05 |
| v1_32 | 234,67 | 499,07 |

La [redondance](../../artifacts/v2_16000/audit_attribution/factors/redundancy.csv) est calculée sur 55 paires par an. L'indice de Jaccard divise l'intersection des dates d'alerte par leur union. Pour les entrées, le couple date et sens fait office d'identifiant. L'accord des positions compte les minutes de même sens parmi les minutes où les deux positions sont ouvertes. La minute d'entrée est incluse et la minute de sortie exclue.

- Jaccard médian des alertes de 3,02 % puis 1,41 %. La cassure et le retour à la moyenne partagent 56,53 % puis 56,19 % des dates de leur union, toujours en sens opposés sur ces dates. Leur accord pendant les positions communes est pourtant de 47,94 % puis 59,91 %.
- 39 puis 42 paires sur 55 n'ont aucune entrée commune de même sens. La cassure et le momentum en ont 9 puis 11. Leurs positions concordent pendant 81,30 % puis 83,27 % de leurs minutes communes.
- La durée commune médiane est de 522 831 puis 524 691 minutes. L'accord médian pendant ces minutes vaut 63,15 % puis 71,45 %. Ces règles dépendent donc souvent des mêmes mouvements malgré la rareté des exécutions simultanées. Sélectionnées après examen des résultats, elles ne fournissent pas onze validations indépendantes.

## Diagnostic factoriel r1

Le [protocole commun](PROTOCOLE.md) et le [complément scellé avant calcul](../../artifacts/v2_16000/audit_attribution/factors/method.md) fixent les trois contrastes. La [grille](../../artifacts/v2_16000/audit_attribution/factors/grid.csv) contient 6 séries × 2 modes × 8 combinaisons. La cassure est comptée une fois par année. Les 24 lignes « dates appariées, sens observé » sont non identifiables car les stratégies n'indiquent aucun sens hors de leurs alertes. Les 72 autres lignes indiquent le nombre de répétitions, les alertes communes, les blocages, les refus, les achats, les minutes et les coûts.

### Appariement et exécution

Chaque tirage reproduit sans remise le nombre d'alertes par mois UTC, tranche de quatre heures et classe de volatilité. Le ratio compare l'étendue moyenne haut−bas des 60 M1 closes aux 1 440 précédentes, dans une séquence continue. Ses bornes sont 0,8 et 1,2. Une quatrième classe reçoit l'historique insuffisant ou le dénominateur nul. Les minutes d'alerte peuvent aussi être tirées comme témoins. Ni un trou futur ni une issue connue ne servent au choix. On conserve le même signe aléatoire pour les deux dates d'une paire et les deux politiques. Sur 64 répétitions, la part d'achats tirée par série va de 49,981 % à 50,025 %. Après exécution, elle varie de 48,93 % à 51,66 % selon le portefeuille aléatoire.

Les témoins à dates réelles de cette grille utilisent leurs propres 64 tirages appariés aux témoins de dates et aux deux sorties. Les 256 tirages V2 historiques n'ont pas ces appariements. Les six configurations d'origine reproduisent chaque écriture des livres V2, y compris le motif et les prix de sortie.

Le moteur observe la clôture de i et entre à l'ouverture i+2, soit 60 secondes après disponibilité. Il exige deux pas continus. L'original conserve au maximum 20 160 bougies M1 avec invalidation à au moins 8 000. L'échéance fixe liquide après 1 440 M1 sans stop. Un trou pendant la position provoque la liquidation à la première ouverture de reprise et la borne du pli à la dernière clôture disponible. Le test économique ne prend que les décisions strictement antérieures à la borne. Le livre rattache le gain au jour UTC de la seconde précédant la sortie, y compris si elle survient à une ouverture à minuit.

Les prix sont stockés en centièmes entiers. Pour **525 323** entrées potentielles en 2023 et **526 825** en 2024, l'identité de l'heure de liquidation fixe et l'opposition exacte des gains bruts acheteur et vendeur sont vérifiées. L'hypothèse médiane V2 déduit **100 unités par aller-retour**, spread et autres coûts regroupés. Les stress à 0, 50, 100 et 200 remplacent cette valeur. Aucun prix Bid/Ask individualisé ou ordre intraminute n'est déduit des OHLC.

### Effets en portefeuille

Chaque cellule donne le net quotidien de la variante moins celui du témoin, avec calendrier réel moins apparié à sens aléatoire, sens réel moins tiré aux dates réelles, puis maintien moins échéance à dates et sens réels. Les deux premiers contrastes gardent le maintien. Le blocage chronologique rejette les alertes tant que la position précédente n'est pas liquidée. La prochaine décision admise suit la bougie terminale.

| Série | Année | Graine | Calendrier | Sens | Sortie | Entrées maintien / fixe | Écart de minutes maintien − fixe |
|---|---|---:|---:|---:|---:|---:|---:|
| Cassure | 2023 | 42 | 38,24 | −116,53 | 536,93 | 88 / 370 | 2 896 |
| Cassure | 2024 | 42 | −72,96 | −169,64 | 329,65 | 96 / 371 | 2 633 |
| Consensus | 2023 | 42 | −264,12 | −731,40 | −354,95 | 87 / 182 | 188 368 |
| Consensus | 2023 | 137 | −181,87 | −793,04 | −530,04 | 87 / 181 | 191 873 |
| Consensus | 2024 | 42 | −218,42 | −765,46 | −402,57 | 88 / 133 | 214 345 |
| Consensus | 2024 | 137 | −337,08 | −865,12 | −555,32 | 78 / 115 | 173 307 |

Pour la cassure, l'exposition des deux sorties diffère de moins de 0,56 point. Pour le consensus, l'original reste exposé entre 32,88 et 40,67 points de plus. Sur les dates du consensus, à sens aléatoire, l'exposition est inférieure à celle des dates témoins de 21,76 à 34,36 points. Ces écarts et les entrées libérées par la liquidation rendent le résultat du portefeuille dépendant du parcours entier.

### Trajectoires isolées et incertitude

Le mode isolé exécute toutes les alertes remplissables même si d'autres positions seraient ouvertes. À dates réelles, les deux sorties ont exactement les mêmes entrées et le même coût total. Les expositions peuvent dépasser 1 car les durées se cumulent. Les sommes quotidiennes servent au contraste statistique. Pour apprécier les montants, le tableau donne la différence des gains moyens **par entrée**.

| Série | Année | Graine | Nombre d'entrées réelles imposées | Calendrier | Sens | Sortie |
|---|---|---:|---:|---:|---:|---:|
| Cassure | 2023 | 42 | 80 360 | 6,14 | 88,10 | 604,88 |
| Cassure | 2024 | 42 | 80 119 | −7,14 | 207,01 | 2 328,60 |
| Consensus | 2023 | 42 | 120 394 | −681,56 | −3 673,16 | −2 420,10 |
| Consensus | 2023 | 137 | 113 303 | −815,63 | −3 312,26 | −2 211,23 |
| Consensus | 2024 | 42 | 25 964 | −2 020,49 | −5 426,40 | −3 610,33 |
| Consensus | 2024 | 137 | 18 220 | −1 382,13 | −5 953,28 | −2 781,47 |

Les [72 contrastes](../../artifacts/v2_16000/audit_attribution/factors/contrasts.csv) contiennent les deux variantes, le nombre de jours, les écarts d'exposition, de minutes, d'entrées et de net par entrée, l'effet net **par jour**, ses intervalles et ses valeurs p. On moyenne d'abord les 64 écarts appariés sur chaque jour, en incluant les jours à zéro. Le bootstrap circulaire emploie 20 000 tirages de blocs de 28 puis 56 jours. Le dernier bloc est tronqué à la longueur du calendrier. Les intervalles percentiles à 95 % sont ponctuels. Le test bilatéral centré avec correction +1 peut différer de la décision suggérée par l'intervalle percentile sous asymétrie. Ces tests sont conditionnels aux tirages et aux plis existants. La multiplicité est corrigée par Holm sur les 72 valeurs calculables. La correction commune à toutes les familles appartient au bilan général.

- Aucun des 36 tests en portefeuille n'atteint 5 % après Holm de la famille. La plus petite valeur ajustée est 0,34678. Pour le calendrier de cassure, les intervalles à 28 jours valent [−58,48, 148,78] puis [−193,06, 44,16] et à 56 jours [−45,64, 136,04] puis [−188,90, 40,53].
- Trois des 36 tests isolés franchissent le seuil local, tous défavorables au consensus 2024 graine 42. Le maintien moins échéance donne −256 117 par jour en somme de positions chevauchantes. L'intervalle à 28 jours vaut [−397 515, −115 413] avec Holm 0,02160. À 56 jours, il vaut [−396 974, −113 972] avec Holm 0,03550. Le sens réel moins tiré donne −384 948, avec intervalle à 56 jours [−618 037, −156 373] et Holm 0,03550. À 28 jours, Holm remonte à 0,51672.
- Ces trois tests concernent deux effets sur une même série. Le résultat ne se répète pas sur la seconde graine après correction et les trajectoires se recouvrent fortement. Le gain exploitable du calendrier ou du sens reste non démontré. Les pertes du consensus et les limites de son maintien nécessitent de distinguer la sélection des entrées de leur gestion.

## Sources et reproduction locale

Les [précisions scellées](../../artifacts/v2_16000/audit_attribution/factors/method.sha256) sont contrôlées à chaque démarrage. Les manifestes [legacy](../../artifacts/v2_16000/audit_attribution/factors/.checkpoints/legacy.json) et [attribution](../../artifacts/v2_16000/audit_attribution/factors/.checkpoints/attribution.json) conservent les SHA-256 des entrées, du code et des sorties. Les archives de départ sont sous `artifacts/v2_16000/research/` et `artifacts/v2_16000/directions/research/`.

- [Contrôles de source et de dates](../../src/vol25/audit/factors.py#L46), [simulation V2](../../src/vol25/audit/factors.py#L154), [redondance](../../src/vol25/audit/factors.py#L254), [contrôle des six références](../../src/vol25/audit/factors.py#L378).
- [Strates](../../src/vol25/audit/factors_kernel.py#L28), [liquidations](../../src/vol25/audit/factors_kernel.py#L67), [exécution](../../src/vol25/audit/factors_kernel.py#L113), [frais et jours](../../src/vol25/audit/factors_kernel.py#L141), [blocs et contrastes](../../src/vol25/audit/factors_kernel.py#L167), [grille](../../src/vol25/audit/factors_kernel.py#L217).
- [3 096 résultats détaillés](../../artifacts/v2_16000/audit_attribution/factors/factor_draws.csv), [286 460 transactions factorielles en portefeuille](../../artifacts/v2_16000/audit_attribution/factors/factor_trades.parquet) et [séries quotidiennes des deux modes](../../artifacts/v2_16000/audit_attribution/factors/factor_daily.parquet). Les identifiants associent année, graine, nom, tirage et rang de transaction, à partir de zéro. Dans le factoriel, joindre aussi calendrier, sens et sortie. Le mode isolé conserve les agrégats quotidiens et par tirage. Ses trajectoires détaillées sont recalculables par `execute`.
- [Tests synthétiques](../../tests/audit/test_factors.py) et [réconciliation des livres](../../tests/audit/test_factors_archives.py). Le [journal de tests](../../artifacts/v2_16000/audit_attribution/factors/tests.log) confirme 19 réussites, dont l'égalité des indices absolus des deux plis et la reconstitution indépendante des 72 effets et corrections.

Depuis la racine du projet, la commande de calcul sert aussi à la reprise. Elle acquiert le verrou du lot et réutilise les étapes dont les empreintes concordent. Le moteur utilise au plus six processus CPU, sans entraînement.

```bash
source scripts/audit/env.sh
python -m vol25.audit.factors
python -m pytest -p no:cacheprovider -q tests/audit/test_factors*.py
ruff check src/vol25/audit/factors*.py tests/audit/test_factors*.py
```

Le [journal](../../artifacts/v2_16000/audit_attribution/factors/journal.jsonl) conserve la première interruption due à un accès concurrent au cache Numba sur le stockage partagé. Le processus parent compile désormais les signatures avant d'ouvrir le groupe de travailleurs. Après cette correction, les deux étapes ont abouti. Une nouvelle invocation a confirmé la reprise par contrôle des deux manifestes.
