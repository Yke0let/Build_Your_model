# Moteur de paniers V3

Le registre de référence figure dans `PLAN_EXPERIENCES.json` et les règles dans `REGLES.md`. Les calculs de prévision et de calibration sont effectués en amont. `src/vol25/v3/engine.py` ne lit aucun cours ni modèle par lui-même. Les seules écritures possibles de cette API sont les sauvegardes locales demandées par l’appelant. Chaque ordre est une ligne en mémoire.

## Entrées et exécution

`prepare(bars, signals)` prépare une seule fois le calendrier, les prix en centièmes entiers, les découpages et l’empreinte SHA-256. Les ouvertures M1 en secondes UTC sont strictement croissantes et accompagnées de open, high, low, close. Chaque observation t correspond à la clôture d’une M1 disponible. Le verrou s’applique à la clôture incluse. Le tableau de marché comporte t, signal, local, continuation, resume, lower, trend, motif, fold, regime, p_up, p_down, edge_up et edge_down. Le calendrier, la maturité des prévisions et l’exclusion des informations futures relèvent du producteur. Les autres champs passés à cette interface sont recopiés dans les décisions. Ils doivent donc être strictement observables.

`simulate(tape, None, "FI")` et `simulate(bars, signals, "FI")` sont équivalents. Le premier appel permet de réutiliser les mêmes entrées entre politiques. `Config` précise les paramètres. Les scénarios distincts sont sélectionnés par `mode`. Le paramètre `qty_by_year`, réservé à N, associe une année de décision à la taille de toute **nouvelle** ligne de ce pli. Les lignes en cours ne sont jamais redimensionnées au 1er janvier. Les années absentes utilisent `qty`. La méthode pour produire ces tailles sur le seul passé appartient au pilote de campagne.

Un agent externe causal peut renvoyer `HOLD`, `CLOSE_ALL` ou `None` dans `callback(t, side, info)` uniquement lors d’une alerte locale sans règle prioritaire. Le moteur rejette les autres actions. Les simulations avec rappel n’écrivent pas un état incomplet du modèle. La sauvegarde de celui-ci dépend de son propre orchestrateur.

## Journaux

| Table | Lecture |
|---|---|
| decisions | Une observation traitée. Sens courant, prix accessible, action, motif, probabilité, filtre éventuellement absent, avantage marginal, suspension, quantité et risques présent et après tranche hypothétique. Le risque projeté reste une hypothèse même en cas de refus. |
| orders | Une demande, son échéance, son statut et son remplissage ou annulation. Le sens du panier et le sens effectif de l’ordre sont distincts lors d’une vente de liquidation. |
| lines | Une ligne soldée. Le brut vaut sens × quantité × (sortie − entrée). Les frais regroupent spread, deux glissements, commission et portage. MFE et MAE sont en prix avant pondération, calculés sur les extrêmes M1 observés pendant la détention. Le gain rendu est pondéré. |
| baskets | Un épisode soldé, ses montants rapprochés des lignes, son pic, son repli, son temps exposé en quantité × minutes. |
| transitions | Une réévaluation par ligne après clôture. Une transition peut comporter plusieurs attentes puis un seul nouveau panier. Les champs de coût et de net sont ceux de ce prochain panier lorsqu’il existe et a été soldé. |
| daily | Une ligne par jour UTC coté. La variation nette est la différence entre les valeurs liquidatives de fin et de début. Le réalisé comprend les lignes liquidées ce jour. La composante latente est une variation, y compris le transfert au réalisé. Les journées partielles sont marquées, les journées entièrement absentes ne sont pas créées. |

Le portage et le temps d’exposition d’un trou sont comptés lors de la première cotation suivante. Les journées non cotées ne reçoivent donc jamais de rendement nul artificiel. Les coûts de transaction sont provisionnés intégralement dès l’entrée et transférés au réalisé à la sortie. Les montants utilisent des unités de prix pondérées. Un arrêt de sécurité est une décision H4 et peut subir un dépassement. Les prix OHLC ne permettent aucune identification de la séquence intraminute. Le drapeau `crossed` mesure seulement l’excursion pendant la détention. La cible prédictive à 14 jours avec barrière adverse, contacts indéterminés et censure est traitée séparément en amont. `post_mfe` mesure l’excursion depuis le prix d’entrée, pendant les sept jours suivant la sortie, limitée au premier trou et au préfixe déjà chargé. Toute colonne rétrospective doit rester hors de la vue aveugle.

## Comparaisons et reprise

`studies(tape, None, policy)` renvoie deux tables. `divergences` reproduit l’état juste avant la décision puis ne modifie que le choix étudié. La politique initiale reprend ensuite. Pour `add`, S, F et N sont comparées à N. Pour `alert`, I, M et E sont confrontées à E. `trend` isole les ruptures communes hors de la comparaison des alertes locales. Trois sensibilités supplémentaires comparent réanalyse retardée, réanalyse retardée avec confirmation inférieure et réanalyse immédiate sans filtre de potentiel. Les coûts et expositions locaux partent de la valeur déjà provisionnée. Une inversion immédiate est codée inutile si le panier inverse a un net non positif, y compris en cas de valorisation à l’horizon. Les drapeaux de trou et de censure doivent accompagner cette mesure. Les branches couvrent sept jours et peuvent se recouvrir. Leur somme n’est pas un résultat de portefeuille.

`ablations` retire chaque ajout rempli à sorties fixes, puis rejoue toutes les décisions nécessaires sans cet ajout. L’effet de suite est la différence entre effet complet et contribution comptable. Une optimisation permet de réutiliser le solde différentiel à partir d’une décision ordinaire identique prise à plat dans les deux parcours. Les règles gelées sont indépendantes du solde absolu et consomment alors le même signal. `full_replay=True` désactive ce raccourci. Une intervention `force_add=t` ou `skip_add=t` dans `simulate` est exploratoire et distincte des études. Même l’ajout manuel exige un panier, l’absence de suspension et le respect des plafonds.

`simulate(tape, None, "FI", until=t, checkpoint=path)` s’arrête sur un préfixe sans liquidation terminale. `simulate(tape, None, "FI", resume=True, checkpoint=path)` poursuit la même simulation. L’état sérialisé inclut les lignes, le carnet des demandes, les signaux consommés, les journaux et le jour en cours. La reprise contrôle les entrées et les paramètres. Le fichier est remplacé atomiquement. L’orchestrateur doit aussi contrôler que le code de la campagne est inchangé.

## Vérifications locales

```bash
source scripts/v3/env.sh
python -m pytest -q -p no:cacheprovider tests/v3/test_engine.py
ruff check src/vol25/v3/engine.py tests/v3/test_engine.py
```

39 tests synthétiques réussis. Ils couvrent notamment les deux sens, les seuils, latences, trous, refus, délais, réductions, liquidations, annulations, contrôles de solde, reprise exacte d’un panier à cheval sur deux années, altération du futur et détection d’une fuite artificielle. Le test de parité compare les neuf politiques à une valorisation séquentielle minute par minute. Le scanner partage avec la version accélérée la logique des décisions. Les tests de scénarios contrôlent celle-ci séparément.

Mesure indicative dans l’allocation locale avec `varied(600)` de la suite synthétique, FI, calendrier déjà préparé et un seul passage. Les 144 000 minutes ont donné 183 lignes, un net identique de −4 001,365 en 0,1423 s au scanner et 0,0415 s au moteur vectorisé. Les 1 022 branches locales et 25 ablations ont demandé 2,2154 s. Ces valeurs vérifient l’implémentation sur une trajectoire artificielle. Les conclusions historiques relèvent des rapports de campagne.

