# Volatility 25 (1s) — Audit V2.2 et visualisation des décisions

## Instruction à Codex dans mon IDE

Lis ce fichier jusqu’au bout. Il contient l’audit V2 et V2.1 dans son intégralité, puis le complément visuel. Exécute les deux volets ensemble, dans le dossier local déjà ouvert sur mon cluster. N’utilise ni GitHub ni Git. Préserve les données, les archives et les résultats. Aucun nouvel entraînement, aucune ouverture de 2025 ou d’une période ultérieure, aucun ordre réel.

Mon objectif est de comprendre chaque décision, de reconnaître un échec et de proposer moi-même une amélioration vérifiable. Je veux pouvoir suivre un cas depuis les bougies visibles jusqu’à l’action et au gain net, puis voir à quelle ligne de code et à quelle donnée correspond chaque étape.

Le fichier `ATELIER_VOL25.html`, s’il est présent, sert de maquette interactive et de lecteur hors ligne. Il comporte ma capture H4 annotée, des agrégats issus du journal et deux démonstrations fictives. Inspecte sa structure et le format d’import. Ne réutilise jamais les données fictives dans le rapport historique. Ne modifie pas l’original. Si la maquette manque, construis la même expérience avec les exigences ci-dessous et l’interface de rejeu H4 existante. Le rapport final doit fonctionner avec les données locales sans dépendance réseau.

---

# Codex — Audit des résultats V2 et V2.1 sur le Volatility 25 (1s)

## Mission

Détermine si les motifs repérés améliorent le choix de l’instant d’entrée, le choix du sens ou la sortie. Travaille à partir des résultats archivés de la campagne unifiée. Livre un diagnostic chiffré et reproductible. Cet audit complémentaire est exploratoire puisque les résultats 2023 et 2024 sont déjà connus.

Travaille exclusivement dans le dossier ouvert sur mon cluster. Aucun accès à GitHub, aucune commande Git, aucun clonage, aucune synchronisation et aucun ordre réel. Préserve la V1, le kit, les Parquet, les prédictions archivées, les paramètres et les rapports V2 et V2.1. Ne lance pas de nouvel entraînement et ne modifie pas le consensus gelé. N’utilise aucune donnée de 2025 ou ultérieure, y compris pour terminer une étiquette. Crée des sorties séparées sous `reports/v2_16000/audit_attribution/` et `artifacts/v2_16000/audit_attribution/`.

Lis le cahier unifié s’il est présent, la synthèse de recherche, la matrice de couverture, les protocoles, les journaux de transactions et le code du rejeu. Identifie les calculs déjà réalisés et réutilise-les après contrôle des empreintes. N’exécute de nouveau que les calculs nécessaires. Répartis les lots entre six spécialistes si disponibles, avec un relecteur indépendant pour les horodatages et les coûts. Utilise des processus CPU bornés dans l’allocation réelle et réserve les GPU aux opérations qui en tirent un bénéfice mesuré.

## 1. Reproduire les résultats avant de les expliquer

Retrouve exactement le périmètre des quatre lignes du consensus. Les montants ci-dessous sont exprimés dans l’unité de prix provisoire du rapport.

| Année | Graine | Transactions | Franchissements | Gains nets > 16 000 | Net par jour |
|---|---|---:|---:|---:|---:|
| 2023 | 42 | 87 | 13 | 5 | −789,53 |
| 2023 | 137 | 87 | 14 | 5 | −784,33 |
| 2024 | 42 | 88 | 14 | 10 | −374,39 |
| 2024 | 137 | 78 | 15 | 5 | −646,73 |

Vérifie le dénominateur des jours, les côtés de cotation, le coût aller-retour réellement appliqué et la définition exacte de chaque franchissement. Distingue les scénarios de coûts du pilote et de la recherche. Calcule le résultat brut, le coût et le net. Rapproche chaque écart avec les journaux avant d’en tirer une conclusion. Conserve les résultats séparés par année, graine et sens. Mesure la proportion de décisions identiques entre graines, y compris pour les règles déterministes.

## 2. Vérifier ce que les motifs permettent de détecter

Distingue les 308 jambes rétrospectives, les 112 qui restent accessibles après la confirmation de 8 000, les 195 groupes de succès directionnels et les 69 périodes disjointes. Décris leurs règles de sélection et leurs recouvrements. Explique aussi pourquoi les 69 jambes restantes après trois H4 et les 69 périodes disjointes correspondent à deux mesures différentes.

Pour les confirmations observables de 8 000 et les variantes après une, deux ou trois H4, repars de **tous** les déclenchements autorisés par le passé. Inclus les fausses alertes, les périodes calmes et les positions refusées. N’utilise pas les pivots futurs pour construire ces signaux. Donne le nombre de déclenchements et les dénominateurs exacts pour les deux questions suivantes.

1. Parmi les alertes exécutables, combien dépassent strictement 16 000 depuis le prix d’entrée avant une excursion adverse d’au moins 8 000 et sous 14 jours ?
2. Parmi les grands épisodes du catalogue, combien ont été signalés à temps au moins une fois ?

Publie aussi la fréquence de base sur les décisions admissibles, le gain de précision face aux témoins, les fausses alertes par semaine, le délai, le recul maximal et le gain net par jour. Traite explicitement les doubles contacts, la censure et les fenêtres qui se chevauchent. Rapporte séparément les mesures par alerte et par épisode.

## 3. Isoler la contribution du calendrier, du sens et de la sortie

Commence par la règle de cassure et le consensus. Retrouve les onze scénarios positifs sur les quatre essais et les dix règles V1 annoncées. Identifie le onzième scénario. Mesure la redondance de ces règles à partir de leurs dates, directions et positions communes.

Reproduis les 8 192 simulations complémentaires selon le protocole exact retrouvé. Vérifie les taux annoncés de tirages positifs de 72 % et 93 % pour la cassure. Pour chaque année, donne la distribution des résultats aléatoires, les quantiles 5 %, 50 % et 95 %, la moyenne, le rang du résultat observé, la proportion des tirages qui égalent ou dépassent ce résultat et l’écart de performance à exposition comparable. Distingue cette dernière proportion de la fréquence de résultats supérieurs à zéro.

Croise les trois facteurs ci-dessous sur une grille de huit combinaisons en réutilisant les essais déjà comparables. Écris et fige le protocole avant tout calcul supplémentaire.

| Facteur | Variante de la stratégie | Témoin |
|---|---|---|
| Instant d’entrée | Alertes observées | Instants admissibles aléatoires appariés sur des variables disponibles avant la décision |
| Sens | Direction déterminée par la règle | Direction aléatoire avec répartition achat et vente documentée |
| Sortie | Politique d’origine | Liquidation à échéance fixe préétablie, identique pour les deux sens |

Si une règle ne fournit aucun sens hors de ses propres alertes, marque les combinaisons concernées comme non identifiables. N’invente pas un signal. Mesure alors le calendrier en comparant alertes et instants témoins avec un sens aléatoire pour les deux.

Utilise les mêmes hypothèses d’exécution pour les comparaisons. Distingue le rejeu de trajectoires isolées à entrées fixes et le portefeuille chronologique où une position ouverte peut empêcher la suivante. Rapporte les différences d’exposition, de nombre d’entrées et de temps en position. À dates d’entrée et de liquidation fixes, sur un prix de référence commun sans frais, vérifie que les résultats bruts acheteur et vendeur sont exactement opposés. Réintroduis ensuite spread, latence et coûts une seule fois. Vérifie l’asymétrie des distributions et l’influence des plus gros gains ou pertes.

## 4. Distinguer une occasion mal sélectionnée d’une sortie prématurée

Rapproche les franchissements et les gains nets supérieurs à 16 000 par identifiant de transaction. Pour chaque année et graine, produis un tableau croisé des deux événements. Vérifie si l’un est toujours inclus dans l’autre avant de calculer un taux de conservation.

Pour chaque entrée, indique la première date d’exécution possible au-delà du seuil, l’excursion favorable, l’excursion adverse, le meilleur gain net réalisable observé, le gain rendu, le motif de sortie et le résultat final. Distingue le potentiel pendant la position de celui observé après clôture, ce dernier étant purement descriptif. Compare à entrées identiques les sorties déjà disponibles, incluant échéance, objectif, suivi et maintien pendant une correction. Inclue aussi les pertes des transactions n’ayant jamais atteint la cible.

Examine en priorité 2024. Les deux graines affichent respectivement 14 et 15 franchissements, puis 10 et 5 gains nets au-dessus du seuil. Apparie les entrées communes avant d’attribuer l’écart à la sortie. Si les règles de sortie sont identiques, vérifie d’abord les différences de sélection et de date d’entrée.

## 5. Auditer la calibration et conclure

Explique le passage d’un succès baissier sur 573 observations de calibration en 2023 à 284 sur 534 en 2024. Vérifie les dates, la sélection des cas, la distribution des niveaux de prix et de la volatilité, les fenêtres qui se chevauchent, le poids des épisodes, le filtrage, la censure, la définition de la classe positive et le traitement des scores bruts. Distingue la fréquence du bloc retenu de celle de toutes les minutes admissibles. N’ajuste aucun seuil sur les résultats 2023 ou 2024 pour présenter ensuite la même période comme validation indépendante.

Retrace la famille des 978 comparaisons économiques calculables et les 20 écarts signalés après correction de Holm. Sépare les analyses initialement prévues des diagnostics ajoutés ensuite. Pour les nouveaux contrastes, publie les tailles d’effet, les intervalles par blocs temporels adaptés au chevauchement, la sensibilité à la longueur des blocs et la correction des comparaisons multiples. Les deux graines utilisent les mêmes années. Ne les assimile pas à quatre historiques indépendants.

Livre un rapport Markdown, les tableaux CSV, les tests, les empreintes des entrées et la commande de reproduction locale. Termine par un verdict distinct pour le moment d’entrée, la direction, la sortie, la calibration et le gain net. Indique les résultats non concluants et les données qui manquent. Si un avantage paraît plausible, propose une seule hypothèse vérifiable pour une future période indépendante, sans ouvrir cette période ni lancer une nouvelle campagne.

---

## 6. Ajouter un atelier visuel au rapport historique local

Avant la campagne de diagnostic complète, livre une première vue verticale sur une transaction réelle archivée de 2024, avec le graphique, le code source, les variables et l’explication. Vérifie-la de bout en bout contre le journal de décisions et la comptabilité. Puis généralise aux transactions, abstentions et occasions manquées. Aucune transaction fictive ne doit servir de substitut à une décision archivée.

### A. Navigation du rapport

Crée `reports/v2_16000/audit_attribution/index.html` comme point d’entrée autonome. Réutilise les composants utiles des rapports locaux existants, notamment le rejeu H4, les fiches de motifs et la consultation des voisins. Écris les nouvelles vues dans le dossier de l’audit. L’utilisateur doit pouvoir revenir à la sélection initiale après avoir ouvert une transaction.

- Affiche dès l’accueil la période, l’année, la graine, le scénario, le sens, l’unité de cotation, la convention des frais, le statut de la calibration et l’effectif. Précise les dénominateurs et distingue les cas documentés, les simulations complémentaires et les exemples fictifs.
- Permets de sélectionner notamment les transactions des quatre lignes du consensus, les dix règles V1, le onzième scénario positif, les 160 familles annoncées selon la disponibilité réelle des fichiers, et les tentatives qui échouent. Ne compte pas plusieurs graines comme des épisodes indépendants.
- Depuis toute barre, cellule ou point d’un graphique, ouvre les cas sous-jacents avec identifiants et période. Affiche la définition du calcul, la source et la commande pour le reproduire. Les filtres doivent modifier tableaux et graphiques ensemble. Indique « non disponible » quand une preuve manque.
- Fournis une vue guidée en français avec phrases courtes, puis un volet technique pour les valeurs exactes, la configuration, la version et le code source. Utilise une légende stable, des marqueurs distincts même sans couleur, la navigation clavier et des versions bureau et mobile.

### B. Carte du fonctionnement réellement exécuté

Extrais la chaîne à partir de la configuration, des appels du projet et des artefacts de la campagne. Dessine les nœuds et les flèches dans le rapport. Identifie sur la carte le chemin réellement suivi par le scénario sélectionné. Sépare l’apprentissage, les prédictions sur données ultérieures, la prise de décision et l’évaluation rétrospective.

| Nœud | Ce que je dois voir en cliquant |
|---|---|
| Données | Parquet source, intervalle, heure d’ouverture, heure de disponibilité, fuseau, trous, convention Bid/Ask ou hypothèse |
| Bougies natives | Nombre de bougies distinctes, branches disponibles, dernière clôture, âge, masque et variante partielle éventuelle |
| Variables | Corps, mèches, compression, variations, échelle de normalisation et historique utilisé |
| Motifs et voisins | Exemples similaires réussis et manqués, distances, sens, identifiants d’épisodes, exclusions et dates |
| Modèles | Nom, fonction, entrées, forme des tenseurs, poids ou paramètres chargés, score brut, transformation et sortie |
| Consensus | Membres réellement utilisés, contributions selon la formule effective, seuil, veto ou refus. Montrer le calcul numérique qui aboutit à la décision |
| Exécution | Alerte, admissibilité, latence, première entrée réalisable, prix, position préalable et éventuel rejet |
| Sortie | Politique effective, conditions de maintien et de sortie, coût, gain brut et net, sommet du gain observé et recul |
| Évaluation | Étiquette future séparée, échéance, motif de résolution, traitement des censures et comparaison au témoin |

Pour chaque nœud, relie la valeur affichée au chemin local relatif, à la fonction réellement exécutée et à la ligne ou plage vérifiée. Affiche un extrait de code local lisible avec l’empreinte du fichier et les lignes surlignées. Utilise un lien IDE seulement s’il fonctionne dans la session distante. Prévois aussi un bouton de copie du chemin relatif. Distingue les modules présents dans le code, entraînés, évalués, intégrés au consensus et utilisés sur cette décision. Ne déduis pas la présence du RL, de l’IRL ou du siamois de la seule existence d’un fichier.

Lorsque les scores intermédiaires manquent, reproduis-les par inférence déterministe sur les poids et données archivés si possible. Vérifie la parité avec les décisions gelées, signale les différences et identifie les valeurs recalculées. Ne présente pas de poids d’attention ou de similarité comme une preuve de causalité. Pour une ablation, indique précisément l’élément neutralisé, le résultat recalculé et les limites.

### C. Rejeu multi-unités avec futur masqué

1. Ajoute des graphiques de bougies synchronisés par heure de disponibilité, avec H4 comme vue principale et M1, M5, M15 et H1 accessibles immédiatement. Rends sélectionnables les autres unités disponibles. Ne crée aucune donnée S1 sans ticks. Ne répète pas une H4 pour simuler plusieurs H4.
2. Ajoute lecture, pause, vitesse, pas précédent ou suivant, saut à la décision, zoom, retour au début et révélation volontaire du futur. En mode aveugle, masque le résultat, les titres suggestifs, les extrêmes futurs, l’échelle automatique calculée sur les prix futurs, les étiquettes de sortie et toute annotation après coup. Les modèles et seuils doivent rester ceux disponibles à la décision.
3. Montre les instants distincts de confirmation, alerte, entrée possible, entrée exécutée, franchissement, invalidation et sortie. Pour une vente, inverse correctement les niveaux. Distingue le seuil strict de 16 000, l’invalidation de 8 000 depuis l’entrée et le recul d’une politique suiveuse. Affiche le délai de 14 jours et les coûts. Si l’ordre des contacts est inconnu, affiche les deux scénarios et aucun trajet intraminute inventé.
4. Présente à droite une explication actualisée à chaque pas. Elle doit répondre à « Que savait le modèle ? », « Quelle condition vient de changer ? », « Pourquoi cette action ou cette abstention ? » et « Qu’est-ce qui déclencherait la prochaine action ? ». Fais la différence entre observation, signal et exécution.
5. Affiche, quand elles existent, les incidences cumulées des risques concurrents par horizon, les cas non résolus, les intervalles d’incertitude et l’effectif. Un score non calibré reste nommé score. Affiche les probabilités et les mesures d’incertitude uniquement si le calcul et les données les justifient.
6. Dans le catalogue H4, proposer quatre parcours inspirés des passages 1 → 2, 2 → 3, 4 → 5 et 18 → 22. Les dates du graphique original ne sont pas certifiées. Ne prétends pas avoir retrouvé ses transactions. Pour chaque cas analogue réellement observé, documente les critères de rapprochement et montre aussi un échec comparable.

### D. Comparer les décisions possibles

Affiche deux graphiques synchronisés sur les mêmes prix, avec une seule différence à la fois. Conserve l’original gelé à gauche et affiche à droite une variante exploratoire. Ne change ni l’instant d’entrée, ni le sens, ni les coûts lorsqu’on compare des sorties. Si le choix de la confirmation modifie l’entrée, indique-le clairement et conserve le même épisode de départ. Ne transforme jamais un résultat hors ligne ajusté à la main en résultat indépendant.

- Compare la première, la deuxième et la troisième H4 confirmées. Affiche le déplacement déjà consommé, l’amplitude disponible, les faux départs et le prix réalisable.
- Compare la sortie à échéance, la sortie au seuil, le stop suiveur et les politiques réellement disponibles. Affiche la courbe du gain latent, le meilleur gain observable, le gain rendu, le prix exécuté, le coût et la perte maximale. Permets de visualiser les cas où conserver plus longtemps aggrave la perte.
- Sur le consensus 2024, ouvre en priorité les entrées communes et divergentes des graines 42 et 137. Montre pourquoi 14 et 15 franchissements ont conduit à 10 et 5 gains nets supérieurs à 16 000. Ne conclus rien sur la sortie sans apparier les transactions.
- Pour les voisins, juxtapose le préfixe observable du candidat et les préfixes historiques. Aligne-les au temps de décision. La révélation des trajectoires futures doit être volontaire. Compare les distances standardisées et celles du réseau siamois, la diversité des épisodes et les exemples négatifs.

### E. Graphiques de contrôle et questions à tester

| Vue | Comparaison et lecture |
|---|---|
| Occasions | Courbe du retard depuis le pivot et barres des confirmations observables dans deux graphiques distincts. Montrer les dénominateurs |
| Alertes | Vraies et fausses alertes, abstentions, occasions manquées, précision et rappel par mouvement unique. Ne pas dessiner un entonnoir de populations incompatibles |
| Transactions | Tableau croisé franchissement et gain net strict, puis graphique de l’excursion favorable contre le gain conservé, avec diagonale et lignes de seuil |
| Calendrier et sens | Distributions des témoins issus des 8 192 simulations, résultat observé, centile, exposition et proportion qui égalent ou dépassent le résultat observé |
| Calibration | Courbes de fiabilité, fréquence de base, volumes par classe et groupes distincts. Montrer les blocs de 1/573 et 284/534 avec leurs dates |
| Risque | Cumul brut et net, repli depuis le sommet, jours sans transaction et coût d’équilibre en unités de prix, avec option par graine |
| Modèles | Matrice de couverture et performances par modèle, année, sens et graine. Distinguer le résultat économique des tests statistiques corrigés |
| Robustesse | Montrer les divergences CPU et GPU près des seuils. Séparer les tests ciblés sur les seuils bruts des décisions finales en test |

N’invente pas de distribution à partir d’une moyenne ou de deux pourcentages. Si un fichier de tirages manque, rejoue le témoin selon le protocole original ou publie uniquement les quantités vérifiées. Les intervalles et comparaisons doivent respecter les dépendances temporelles.

### F. Carnet de l’utilisateur

Ajoute un bouton « Proposer une amélioration » sur chaque vue. Enregistre localement le contexte, l’identifiant du cas, la clôture visible, l’état du masque, la version, les paramètres modifiés, l’observation et l’expérience proposée. Permets une copie et un export Markdown, CSV ou JSON. Les notes ne doivent pas modifier les scores ni réentraîner un modèle. Distingue les observations faites après révélation du futur. N’utilise pas de notes rétrospectives comme démonstrations humaines pour l’IRL. Toute collecte en aveugle exige son propre protocole de provenance.

## 7. Fournir un export directement lisible par ATELIER_VOL25.html

Livre des lots JSON locaux depuis les vraies archives, en plus du rapport complet. Le premier lot doit présenter les deux graines de 2024, avec entrées communes et divergentes, gains, pertes, abstentions et franchissements suivis d’un gain final inférieur au seuil quand ces catégories existent. Affiche le nombre de cas manquants et la méthode de sélection. Fournis les autres lots sous forme paginée. La sélection d’exemples à raconter ne sert jamais au calcul des performances.

Le bouton « Exemple de fichier JSON » de la maquette produit un exemple fictif du format. Utilise le contrat suivant en UTF-8, sans valeurs NaN ou infinies.

- Racine objet avec `version` égal à 1 et `episodes` contenant de 1 à 250 objets. Limiter un lot à 16 000 000 octets et 100 000 bougies au total.
- Chaque objet contient `id` unique dans le lot, chaîne non vide de 120 caractères maximum, `source` indiquant le fichier ou le manifeste de provenance, de 1 à 250 caractères, `tf` tel que M1 ou H4, `bars` et `events`. Un seul épisode de position par séquence, ou une fenêtre sans position. Ne jamais mettre de résultat futur dans les clés ou les explications anticipées.
- `bars` contient de 2 à 50 000 lignes `[cloture_utc, ouverture, haut, bas, cloture]` de l’unité choisie, prix affichés sous forme de nombres finis et horodatages ISO 8601 terminés par Z, strictement croissants et antérieurs au 1er janvier 2025 UTC. Distingue l’heure de clôture de celle de l’ouverture du Parquet. Ne complète aucune lacune par une bougie inventée.
- `events` contient de 0 à 5 000 objets ordonnés. Pour chaque événement, `i` est l’indice entier à partir de zéro de la première clôture où l’événement est connu. Conserve l’ordre chronologique des événements ayant le même indice. Utilise `utc` pour l’instant précis connu, en ISO UTC, au plus tard à cette clôture. Si l’événement arrive à l’ouverture, ne montre pas la décision à la clôture précédente avant qu’elle soit réellement observable.
- Types admis dans `type` — `observation`, `alerte`, `attente`, `abstention`, `entree`, `maintien`, `cible`, `invalidation`, `sortie`, `ambiguite`, `censure`, `expiration`. Renseigne `raison` en français avec 1 200 caractères maximum. Les champs facultatifs `prix`, `score`, `seuil`, `net` sont numériques. Pour une entrée, `prix` et `sens` sont obligatoires, avec `sens` égal à `achat` ou `vente`. Renseigne le net uniquement à la liquidation quand le grand livre le confirme. Explique les frais une seule fois.
- Le lecteur simplifié dessine les seuils en unités de prix affiché et montre l’écart brut de clôture. Utilise ce format uniquement si cette convention correspond au scénario. Garde les autres conventions, les détails Bid/Ask et les courbes multi-unités dans le rapport complet.
- Fournis un index local des lots, une commande documentée pour les régénérer et une correspondance vers les transactions archivées. Le rapport principal doit intégrer ou précharger les données sans dépendre de requêtes réseau, y compris en ouverture locale par fichier.

## 8. Recette obligatoire avant livraison

- Vérifie automatiquement les compteurs, le seuil strict au centième, les cas miroirs acheteur et vendeur, les coûts, les décisions simultanées, les trous, les censures et les rejets. Vérifie les identifiants et les calculs sur la totalité des transactions reliées au tableau de synthèse.
- Compare les états affichés au même instant avant et après modification de toutes les données futures sur une copie de test. Les variables, seuils, décisions et graphiques visibles jusqu’à cet instant doivent rester inchangés en mode aveugle. Vérifie aussi les infobulles, résumés et titres.
- Ouvre le rapport et un lot JSON dans un navigateur local hors ligne. Teste bureau et mobile, navigation, filtres, graphiques liés, zoom, lecture, arrêt, clavier, export, notes, cas vide et import invalide. Vérifie l’absence de requêtes externes et de messages d’erreur. Conserve les captures et les traces des tests.
- Termine par les chemins exacts du rapport, de l’export JSON, du journal des vérifications et des commandes. Propose une visite guidée en cinq minutes avec un cas gagnant, un cas perdant et une abstention, chacun relié à sa preuve et à une idée d’amélioration. Si une mesure manque, explique le manque sans combler les vides.
