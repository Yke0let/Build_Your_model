# Vérification indépendante du lot 6

Les trois modules `review.py`, `review_ledger.py` et `review_market.py` travaillent hors ligne. Ils relisent les sorties de simulation et les M1 admissibles sans utiliser les fonctions de calcul de l’équipe données, le moteur de portefeuille, son mode lent ou les méthodes de recherche de contact V2. Ils ne réentraînent aucun modèle. Les tableaux et le journal de ce contrôle sont dans [artifacts/v3_vol25/review](../../artifacts/v3_vol25/review/).

## Reproduire le contrôle

Depuis la racine du projet avec les sorties V3 disponibles, vérifier que les campagnes ont fini avant de lire leurs fichiers. Aucune deuxième copie du module ne peut prendre le verrou d’audit.

```bash
source scripts/v3/env.sh
ps -u "$USER" -o pid,etime,cmd | grep '[p]ython .*vol25.v3'
ls -la "$V3/review/.checkpoints"
python -m vol25.v3.review
python -m pytest -q -p no:cacheprovider tests/v3/test_review.py
ruff check src/vol25/v3/review*.py tests/v3/test_review.py
```

Le journal `journal.jsonl` indique chaque exécution ou réutilisation vérifiée. Les étapes horloges, prévisions et comptes sont séparées. Les contrôles de reprise, d’apprentissage séquentiel et de rapprochement des exports sont rejoués à chaque appel. Une erreur lève une exception et invalide la conclusion correspondante. Vérifier le dernier état de session dans le journal en plus du résumé `results.json`. Les 12 tests isolés ont réussi. Ils couvrent notamment le changement de calendrier, les lacunes, la simultanéité des contacts dans les deux sens, les trois voisinages du seuil strict, la détection d’anticipation, l’exposition opposée et le repli à plat.

## Données et temps

- `units.csv` vérifie, pour les 10 027 instants H4, les 21 unités et les préfixes partiels directement contre les M1. Les semaines commencent le dimanche UTC. Le mois suit le calendrier civil. Sur les 2 406 903 M1 admises, la clôture la plus récente est celle du 31 décembre 2024 à 23 h 59 UTC. Les 9 952 H4 complètes ne désignent ni le nombre de signaux ni celui de commandes exécutées.
- `targets.csv` vérifie 140 378 observations, soit 10 027 instants, deux directions et sept horizons. Le scanner en centièmes observe à partir de l’ouverture M1 d’indice i + 2 et s’arrête au premier trou. Il retrouve les deux premiers passages, les priorités à l’ouverture, les excursions et les durées. À quatorze jours, il retrouve 2 261 succès baissiers et 2 923 haussiers sur cette grille exhaustive, y compris les instants sans signal. Ces fenêtres se recouvrent. Elles ne constituent pas des épisodes indépendants. Aucun double contact indécidable ici, les deux hypothèses demeurent distinctes dans les tests.
- `leaks.json` constate la présence des 207 vérifications du pilote et valide séparément un témoin causal et une fuite d’une observation volontairement injectée dans un tableau artificiel. La substitution et la troncature de données réelles relèvent de `grid.hide`. Le contrôle indépendant rapproche les heures des voisins, du calcul des caractéristiques et des sorties, sans régénérer tous les modèles sur autant de préfixes.
- Aucune métadonnée locale indépendante ne certifie le décalage des vidéos à l’UTC, le coût Bid/Ask réel ni la taille d’un point de contrat.

## Contrôle du moteur et des expériences

`accounts.csv` couvre 298 portefeuilles, dont 9 historiques, 9 pilotes continus, 36 replays isolés, 220 variantes et 24 trajectoires séquentielles. Les 18 autres travaux parmi les 238 travaux en processus sont les études à état commun des neuf politiques sur pilote et calendrier historique. Ils ne forment pas de nouvelles trajectoires cumulables.

Le scanner boucle sur les minutes et les positions, rapproche chaque exécution et vérifie les identifiants, l’ordre temporel, les prix, l’absence de couverture, les quantités, le prix moyen, l’exposition, les frais, le portage, les soldes réalisés et latents, le repli, les excursions et la liquidation terminale. Un écart supérieur à 0,000001 unité est bloquant. L’écart de solde maximal mesuré est inférieur à 0,000000001. Sur les 2 631 284 états et 226 924 demandes examinés, une seconde règle de décision est aussi appliquée aux 99 708 états des neuf stratégies principales et témoins du pilote, des cas isolés et de l’historique. Elle prend comme entrées les observations et scores gelés. Les variantes exploratoires font l’objet du rapprochement financier et du contrôle temporel. Pour l’historique principal seul, les effectifs sont 92 891 décisions, 6 742 ordres, 3 832 lignes, 2 910 paniers et 38 145 réévaluations.

**Défaut détecté puis corrigé.** Le premier journal ramenait à zéro le repli des jours inactifs même quand le capital restait sous son sommet. `engine._segment` a été corrigé et les résultats concernés régénérés. `drawdowns.csv` conserve le diagnostic sur les neuf historiques. 3 910 valeurs quotidiennes diffèrent de la définition limitée aux instants actifs, dont 495 pour SI. Le solde, les décisions et le pire repli restent inchangés. La colonne `drawdown_calendar` est la mesure contrôlée.

Les trois écarts moyens recalculés sur 1 598 journées complètes sont +0,27834 pour F moins S, +43,97617 pour I moins M et −4,23027 pour l’interaction. Les coefficients sont lus dans le registre gelé, avec contrôle de concordance contre les trois lignes de référence de `contrastes.csv` lorsque le fichier est présent. Les intervalles et la correction de multiplicité sont dans les exports du lot 2. Le rapprochement comptable ne démontre aucune supériorité.

## Calcul, apprentissage et reprise

Les 238 travaux ont mobilisé 15 processus avec une file bornée à 30 tâches. La taille du témoin ajusté a été recalculée depuis l’exposition historique des années achevées. Les deux restaurations du pilote FI, la première avec une demande en attente et la seconde en position, produisent 91 identifiants d’ordre continus et le même historique final. Les archives de reprise correspondent à la même empreinte du marché et à la même configuration.

`models.csv` rapproche les empreintes des huit poids, le premier minimum de validation, 918 172 lignes de prévision et les dates de 1 111 632 voisins. Sur chacune des quatre paires année et graine, les douze vérifications de banque rapportent les mêmes ensembles. Les entraînements sont identifiés comme exécutés sur L40S. Les versions des deux modèles multi-échelles totalisent 377 changements de décision en BF16 contre 0 en FP32 par rapport au CPU64. Un changement est compté une fois par date, modèle, année et graine. Les deux sens d’une même décision ne sont pas doublés. Les décisions publiées correspondent à la référence CPU64. Les dates de réglage de seuil peuvent jouxter le test car le quantile de réglage n’utilise que des scores. Les cibles des étapes d’apprentissage, de validation et de calibration sont purgées.

Pour les interventions séquentielles, 326 trajectoires et 661 alertes alimentent la vérification des récompenses et des entrées chronologiques. Les 10 ajustements stockés respectent la marge de 43 jours et le budget de 8 192 observations. Les 4 942 actions vérifiées se limitent au maintien et à la liquidation sur alerte, sans dérogation aux priorités de sécurité. Ce sous-problème d’arrêt ne permet pas d’attribuer à l’agent le choix initial du sens ni la gestion de tous les ordres. Le contrôle IRL relève exclusivement de la récupération sur 1 500 trajectoires synthétiques et 500 trajectoires distinctes de test. L’IRL humain n’est pas évaluable.


Les décomptes séquentiels ont été actualisés après la revue indépendante des états terminés par une lacune. Les 125 alertes concernées étaient exécutables. Elles sont maintenant incluses. Les anciens comptes et leur preuve restent dans `artifacts/v3_vol25/first_sequential`.
