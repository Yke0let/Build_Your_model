# V2.2 · Détection des impulsions et analogues H4

## Résultat

Sur les 1 672 dates UTC du 4 juin 2020 à fin 2024, dont le premier jour partiel, **935 retournements** d'au moins 8 000 unités de prix provisoires sont observables. Parmi les 935 alertes immédiates exécutables isolément, 232 ont franchi strictement +16 000 avant −8 000 dans le sens choisi et sous 14 jours. Le taux est de **29,26 % des 793 issues déterminées**. Les 142 censures portent les bornes extrêmes sur l'ensemble des 935 à 24,81–40,00 %. La fréquence comparable sur toutes les décisions M1 résolues est de 30,05 %. La précision n'offre aucun avantage établi après correction de multiplicité.

| H4 entières requises | Alertes exécutables | Succès / résolues | Censures | Précision | Écart à la base en points de % | Fausses / sem. | Délai médian min | Détectées à temps / 308 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 935 | 232 / 793 | 142 | 29,26 % | −0,79 | 2,35 | 1 | 112 |
| 1 | 792 | 193 / 687 | 105 | 28,09 % | −1,96 | 2,07 | 443 | 89 |
| 2 | 640 | 164 / 550 | 90 | 29,82 % | −0,23 | 1,62 | 848 | 71 |
| 3 | 529 | 141 / 457 | 72 | 30,85 % | +0,80 | 1,32 | 1 222 | 62 |

Les calendriers sont identiques pour les quatre essais. Les 4 813 806 couples décision-sens incluent les minutes calmes. Sur 4 813 424 entrées possibles, 669 674 sont censurées et 1 245 196 sur 4 143 750 résolues réussissent. Aucun double contact indéterminé dans ce périmètre. Les échecs résolus des quatre variantes comprennent respectivement 546, 482, 373 et 307 pertes à la barrière et 15, 12, 13 et 9 échéances. Les 143, 295 et 406 annulations H4 incluent 16, 26 et 35 lacunes, le solde correspondant à un retournement opposé avant confirmation.

| H4 | Positions | Refus pour occupation | Détectées à temps et exécutées | Net par date | Recul maximal du cumul réalisé |
|---:|---:|---:|---:|---:|---:|
| 0 | 265 | 670 | 34 | −53,89 | 218 923,61 |
| 1 | 243 | 549 | 28 | +15,88 | 269 116,72 |
| 2 | 220 | 420 | 25 | +81,24 | 155 857,47 |
| 3 | 215 | 314 | 24 | +20,51 | 273 853,75 |

Ces portefeuilles simulés de diagnostic appliquent le maintien V2, avec perte fixe, sans prise de bénéfice automatique au franchissement, coût aller-retour de 100 unités, horizon de 20 160 M1, liquidation à la première ouverture disponible après lacune ou à la dernière clôture du pli. Un franchissement peut donc aboutir à une perte. Les colonnes par sens ventilent un seul livre commun. Les coûts 0, 50, 100 et 200 sont des sensibilités à transactions fixes. Le recul sur cumul réalisé inclut le zéro initial. Les reculs isolés pendant la position sont bornés par les informations OHLC utilisables et mesurés séparément. Aucun de ces résultats ne valide une stratégie sur des données indépendantes.

## Règles de construction et limites

Le parcours M1 compare en centièmes les extrêmes historiques du segment. Il conserve le premier extrême égal, préfère l'extension en cas de retournement simultané et repart de zéro à chaque lacune. La clôture M1 confirmant 8 000 déclenche le suivi. Les H4 UTC entièrement postérieures de même couleur sont comptées même non consécutives. Un signal opposé, un trou, plus de 4 320 minutes ou la borne de l'essai annulent l'attente. Le calcul des signaux précède toute lecture des futurs pivots et étiquettes. Les 935 ancrages, sens et instants sont ensuite réconciliés avec le catalogue.

La première ouverture réalisable est celle de i+2, une minute après la clôture i. Une entrée potentielle figure même quand le livre est occupé lors du déclenchement ou de la décision. Les dates de contact donnent l'ouverture si elle qualifie, sinon la clôture rendant l'extrême observable. Le champ first_open_target montre la première ouverture observée strictement au-delà pendant le maintien isolé, hors rupture. Il n'implique aucune vente ou acquisition réelle. Les deux dates de contact peuvent décrire la suite hypothétique après résolution. label_end correspond à la clôture de la minute de résolution ou censure. Un contact simultané non départagé par l'ouverture reste indéterminé. Les bornes precision_low et precision_high attribuent les doubles contacts dans les deux ordres, all_lower et all_upper incluent aussi le pire et le meilleur cas pour les censures. Les fausses alertes par semaine sont sept fois les pertes et échéances divisées par les jours calendaires.

Le bilan continu utilise les M1 ouvertes strictement avant 2025. Les essais annuels reprennent l'historique des extrêmes, réinitialisent l'attente H4 et le portefeuille à la frontière, coupent les étiquettes et extrêmes à la dernière M1 ouverte du pli et excluent les décisions à la borne droite. La dernière clôture peut matérialiser la borne sans lecture du prix suivant. Les cohortes annuelles ne s'additionnent donc pas au bilan continu. Les métriques par année et sens figurent dans summary.csv, avec zéro pour l'ensemble. Le champ year des fichiers d'alertes indique l'année de confirmation.

## Quatre populations

- Le catalogue rétrospectif sélectionne 308 jambes haut-bas de retournement 8 000 dont l'amplitude excède 16 000. Le rappel exige une entrée et un succès de même sens au plus tard à la minute de l'extrême de cette jambe. Chaque mouvement compte une fois par variante. Un gain ultérieur hors jambe compte pour la précision seulement.
- L'ancien calcul descriptif conserve 112 jambes à l'entrée immédiate, puis 111, 87 et 69. Il retenait des clôtures H4 de même couleur après confirmation, y compris celle d'une H4 déjà entamée. Le protocole causal exige une H4 entière et annule les attentes invalidées. Les 112 jambes immédiates se répartissent sur 86 groupes directionnels et 44 périodes.
- Pour toutes les M1 gagnantes, réunir transitivement les intervalles de l'entrée incluse à la fin d'étiquette exclue donne **195 groupes directionnels** et **69 périodes** après fusion des sens. Deux intervalles qui se touchent seulement sont séparés. Les 69 anciennes jambes après trois H4 appartiennent à 59 groupes sur 39 périodes. Les 232, 193, 164 et 141 succès des alertes couvrent respectivement 109, 97, 88 et 82 groupes. Il n'existe aucune garantie d'indépendance entre groupes.
- Pour étudier les répétitions sans filtrer sur le succès, réunir tous les suivis exécutables chevauchants de chaque variante donne 177, 219, 226 et 246 ensembles tous sens confondus. La précision sur la seule première alerte résolue de chaque ensemble, en excluant les ensembles dont la première reste inconnue, vaut 30,67 %, 27,75 %, 32,31 % et 25,81 %. La colonne precision de by_episode.csv compte au contraire tout ensemble avec au moins un succès. Un ensemble sans succès mais avec une censure ou une ambiguïté reste inconnu. Le taux ainsi obtenu est favorisé par la multiplication des essais et le regroupement dépend de la durée réalisée. Cette mesure descriptive ne doit pas servir à choisir des entrées.

## Incertitude et illustrations

Le premier témoin est la proportion de succès de toutes les M1 résolues, déclinée par sens. Le second utilise les taux M1 observés à sens, mois civil et tranche de quatre heures UTC identiques, pondérés par les alertes résolues de chaque strate. Il s'agit d'un contrôle rétrospectif fixé, incluant les alertes elles-mêmes. Ses taux de strate sont maintenus constants dans les réplications. L'écart à ce témoin est de −0,22, −2,70, −1,53 et −1,20 points de pourcentage. Les deux témoins subissent la sélection sur les issues connues.

Les 20 000 réplications circulaires appariées de 28 et 56 jours incluent les jours vides. Les contrastes utilisent les rapports de sommes, des intervalles ponctuels percentiles à 95 % et la probabilité bilatérale centrée avec correction d'une unité. Graine 22042 indexée par année et longueur. Deux blocs complets, dix observations résolues, des succès et des échecs, au moins 95 % de réplications définies et une variation non nulle sont nécessaires. Les 288 contrastes de précision calculables forment une famille Holm distincte. Aucune différence ne résiste à 5 %. L'intervalle de l'écart immédiat à la base avec blocs de 28 jours s'étend de −2,95 à +1,56 points de pourcentage.

Les quatre paires d'analogues sont choisies rétrospectivement en 2023–2024. Le fichier analogues.csv donne le critère de chaque parcours, l'identifiant à joindre aux alertes, les repères des deux sommets ou de la correction imbriquée et un échec comparable. Sélection sans réutilisation de mouvement, priorité à une paire de même année, puis écart absolu de déplacement consommé divisé par 16 000 plus écart absolu de délai divisé par 1 440. Les confirmations H4 alternatives et les parents sont des informations narratives après coup. Les exemples ne datent pas la capture d'origine.

## Reproduire et reprendre

Depuis la racine du projet, les commandes suivantes contrôlent les empreintes, réutilisent le point de reprise valide et vérifient les résultats.

```bash
source scripts/audit/env.sh
python -m vol25.audit.triggers
python -m pytest -q -p no:cacheprovider tests/audit/test_triggers.py
ruff check src/vol25/audit/triggers*.py tests/audit/test_triggers.py
```

[Les sorties](../../artifacts/v2_16000/audit_attribution/triggers/) comprennent alerts.csv, annual_alerts.csv, summary.csv, daily.csv, contrasts.csv, legacy.csv, episodes.csv, overlap.csv, analogues.csv, alert_episodes.csv et by_episode.csv. Les heures sont des secondes UTC. Les statuts des alertes valent −2 sans entrée, −1 en censure, 0 à échéance, 1 au succès, 2 à la perte, 3 en ambiguïté. Le point de reprise .checkpoints/triggers.json et journal.jsonl attestent le contrôle des fichiers. Les douze tests passent, y compris le contrôle de la totalité des 3 740 lignes, la symétrie, l'invariance au futur modifié et les arrêts de suivi.

La revue indépendante du spécialiste des facteurs a rapproché les 943 exécutions de la série continue et 944 exécutions des séries annuelles, y compris les coûts et la latence. La grille d'évaluation des étiquettes admet en observation terminale la M1 qui clôt exactement à la borne. Les plis économiques V2, eux, ne conservent dans leur bande que les M1 dont la clôture de décision précède strictement la borne.
