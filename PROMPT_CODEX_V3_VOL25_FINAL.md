# Volatility 25 (1s) Index — V3 | Faut-il renforcer, conserver ou changer de sens ?

**Version finale pour Codex · 17 décembre 2026.** Ce document réunit les trois vidéos et les deux expériences validées par Franck. Il suffit pour lancer la V3. Les versions antérieures servent de références. Le bloc de lancement en fin de fichier est destiné à être collé dans la session de l’IDE. Sa présence ici ne déclenche aucune exécution supplémentaire.

## Mission à exécuter dans mon IDE

Lis intégralement ce fichier. Travaille dans le dossier déjà ouvert sur mon cluster. Implémente, teste, exécute et documente les expériences locales admissibles. Poursuis au-delà du plan. Je veux pouvoir ouvrir un graphique, arrêter le temps à une bougie, comprendre les raisons d’une décision et comparer ce qui se serait passé avec et sans renforcement.

**Question décisive.** À l’ouverture de la prochaine H4, les bougies déjà disponibles permettent-elles d’anticiper une impulsion de plus de 16 000 unités de prix, puis d’y ajouter des positions au bon moment, en distinguant un repli passager d’un retournement durable ? Mesure ce qu’apporte chaque décision, après coûts et à risque comparable, dans les deux sens. Après la clôture complète d’un panier, les configurations disponibles justifient-elles une nouvelle position dans le sens opposé avec un potentiel supérieur à 16 000 unités de prix ? Détermine aussi quand il vaut mieux attendre. Accepte la possibilité que les données ne permettent pas de conclure.

## Les deux décisions à comparer

Franck a choisi d’expérimenter **les deux options pour chacune des deux questions**. Croise-les dans une même campagne. Les quatre politiques suivantes sont obligatoires et symétriques à l’achat et à la vente. Un panier regroupe les lignes ouvertes dans une même direction.

| Filtre des ajouts | Clôturer puis examiner une inversion | Conserver pendant la correction |
|---|---|---|
| Chaque ajout exige encore un potentiel strictement supérieur à 16 000 | **SI** | **SM** |
| Le seuil s’applique à l’ouverture de chaque nouveau panier. Un ajout peut rester en dessous | **FI** | **FM** |

Toutes les politiques exigent le même signal initial. Une nouvelle entrée après liquidation, même en sens inverse, ouvre un nouveau panier. Le filtre assoupli concerne uniquement les ajouts. L’absence de signal valable autorise l’attente. Les limites de risque s’appliquent partout.

**Ce que l’atelier doit permettre de comprendre.** Le 24 janvier, à risque identique, qu’apporte réellement un achat tardif ? Le 27 janvier, que change le fait de garder les achats pendant le repli, de les fermer et d’attendre ou de les fermer puis de vendre sous conditions ? Le 29 janvier, faut-il ouvrir un nouveau panier, reprendre les renforcements d’un panier conservé ou rester à l’écart ? Le 4 février, quelle information justifie la sortie ?

Les modalités communes, les cinq témoins et les calculs de comparaison sont fixés aux sections 4 et 7. Utilise le bloc JSON comme liste de contrôle exécutable. Documente le statut et la preuve de chaque scénario. Si une branche reste bloquée, qualifie la campagne de partielle et laisse les comparaisons correspondantes en attente.

### Contraintes de travail

- Tout reste local dans le dossier du projet. Aucune commande Git, aucun accès à GitHub, aucune lecture de `.git`, aucun clonage, commit, téléchargement, envoi ni synchronisation. Aucune connexion à MT5, à Deriv ou à un courtier. Simulation historique exclusivement. Aucune transmission d’ordre.
- Inspecte les instructions locales applicables, l’arborescence, les processus actifs et les ressources allouées. Préserve les modifications en cours. Réutilise les données Parquet, le code et les tests V1, V2, V2.1 et V2.2. Protège les poids, paramètres, journaux, rapports, notes et archives d’origine. Isole toute nouvelle production dans des chemins V3. Si une V3 existe déjà, conserve ses résultats et ses journaux. Inspecte les tâches avant de lancer un calcul, reprends les étapes compatibles et place toute campagne distincte dans un sous-dossier identifié. Publie les chemins effectifs. Vérifie les empreintes des entrées et l’intégrité des archives protégées.
- **2025 et toute période ultérieure restent verrouillées**, y compris pour les agrégations, les recherches de voisins, les exemples visuels et la résolution des cibles de fin 2024. Utilise les vues locales admissibles ou leur filtre strict en amont. Écarte toute clôture ou disponibilité à partir du 1er janvier 2025 UTC. Si un mélange de dates empêche une lecture conforme, réutilise la partition admissible déjà préparée ou signale la limitation. Aucune ouverture de réserve.
- L’audit V2.2 reste gelé. Commence par exploiter les modèles archivés compatibles et les références déterministes. Implémente les entraînements V3 dans un profil séparé, désactivé par défaut. Le pilote utilise uniquement les archives traçables, les règles sans apprentissage et des essais techniques isolés. Si un modèle archivé a été ajusté sur des données postérieures au cas rejoué, écarte-le des décisions à cette date et explique l’absence. Si le pilote ne permet pas encore d’estimer le potentiel, présente la mécanique sur des cas de test identifiés et laisse le résultat réel indisponible jusqu’à la phase de recherche. Exécute les nouveaux ajustements de modèles uniquement si le message de lancement active explicitement le profil `research-v3`. Aucune réécriture d’un modèle antérieur. Trace ce qui a effectivement été entraîné, réutilisé, testé ou bloqué.
- Lis les sources locales disponibles, notamment `PROMPT_CODEX_16000_UNIFIE.md`, `PROMPT_CODEX_AUDIT_VISUEL.md`, `docs/v2_16000/`, `docs/audit_attribution/REPRISE.md`, `reports/v2_16000/research/SYNTHESE.md`, `reports/v2_16000/audit_attribution/RAPPORT.md` et le code des rejeux. Les anciennes commandes servent de documentation. Évite de relancer les campagnes terminées. Tout résultat historique affiché dans le pilote reste illustratif. Consigne avant le pilote les choix expérimentaux qui pourraient en dépendre. Si la génération des prédictions ou la lecture des résultats révèle des différences entre CPU et GPU, conserve les traces exactes et rejoue les cas près des seuils avant de publier un verdict. Si une pièce manque, continue les travaux indépendants et indique la limite exacte.

## 1. Les trois vidéos et les quatre mouvements de référence

Les observations sont transcrites ci-dessous pour pouvoir travailler sans les MP4. Les dates suivent l’horloge visible du graphique H4. Les prix sont des niveaux pointés avec la règle du graphique, soumis à l’imprécision du curseur. Compare-les aux bougies locales. N’en fais jamais des prix de transaction imposés.

| Cas | Période affichée | Niveaux de la règle | Écart signé | Question de rejeu |
|---|---|---|---:|---|
| A · vidéo 1 | 29 au 31 déc. 2023 | 447 013,47 → 425 313,71 | −21 699,76 | La clôture de la dernière verte donnait-elle déjà une raison de vendre ? |
| B · vidéo 2 | 31 déc. 2023 à 08 h → 27 janv. 2024 à 00 h | 425 259,97 → 536 918,19 | +111 658,22 | Quand entrer, rester exposé et renforcer pendant environ 160 H4 ? |
| C · vidéo 3 | 27 au 29 janv. 2024 | 533 246,95 → 510 928,51 | −22 318,44 | Après clôture des achats, existait-il une raison indépendante de vendre ? |
| D · vidéo 3 | 29 janv. → 4 févr. 2024 | 511 924,87 → 557 558,10 | +45 633,23 | Après clôture des ventes, quand un achat redevenait-il justifié ? |

**Cas A.** Identifie la bougie verte marquée le 29 décembre à 12 h. Si les heures du graphique marquent l’ouverture, elle se termine à 16 h. Évalue la décision à cette clôture et la première exécution possible sur la bougie suivante, sans connaître sa couleur. Le 31 décembre, compare une sortie à 04 h et une sortie à la clôture de la rouge marquée 04 h, normalement à 08 h. Affiche séparément les 11 intervalles H4 mesurés par la règle et la durée effective de position. La première verte du cas B peut débuter à cette jonction.

**Cas B.** Rejoue les repères suivants pour examen. Le premier achat envisagé se situe le 31 décembre 2023. Les dates suivantes sont des occasions de réévaluation. Leur pertinence est à mesurer.

| Bougie pointée | Interrogation de Franck |
|---|---|
| 31 décembre, 08 h | Peut-on reconnaître la fin de la baisse et envisager l’achat ? |
| 4 janvier, 08 h | Est-ce que les nouvelles bougies justifient un premier ajout ? |
| 8 janvier, 04 h | Le recul est-il compatible avec une reprise ? |
| 10 janvier, 08 h | Quelle amplitude reste vraisemblable depuis une nouvelle entrée ? |
| 18 janvier, 00 h | Le mouvement accélère-t-il encore ? Quelle perte risque le panier en cas de repli ? |
| 24 janvier, 12 h | Cet ajout tardif améliore-t-il le résultat du panier ? |
| 27 janvier, 00 h puis 04 h | Quelle condition observable justifie la liquidation de toutes les lignes ? |

Le curseur indique le lundi 8 janvier à 04 h pour le troisième repère, alors que la voix mentionne « lundi 4 janvier ». Conserve les deux informations dans le journal. Si la décision bénéficie de la bougie pointée entière, reporte-la à sa clôture. Compare à la décision prise à son ouverture avec les seules données antérieures.

**Cas C et D — vidéo 3.** Rejoue les deux changements de sens et l’éventuelle sortie finale. La règle de mesure, la bougie pointée, le signal et l’exécution simulée ont chacun leur propre horodatage. Les heures ci-dessous sont celles de l’écran, à rapprocher des données locales. Si l’heure d’une bougie indique son ouverture, le moteur ne peut utiliser sa clôture que quatre heures plus tard en H4.

| Passage de la vidéo | Repères graphiques | Vérification attendue |
|---|---|---|
| 0 à 15 s | 27 janvier à 00 h et 04 h | Quand fallait-il encore conserver les achats ? Quelle information justifiait de tous les clôturer ? Une fois la liquidation achevée, un motif vendeur indiquait-il un potentiel de baisse supérieur à 16 000 ? |
| 16 à 36 s | 27 janvier à 04 h → 29 janvier à 00 h, puis 04 h | La règle indique −22 318,44 sur 11 puis 12 intervalles H4 lorsque le curseur se déplace. Évalue les deux fins séparément. Quand le signal de sortie de vente apparaissait-il ? |
| 37 à 45 s | 29 janvier, repère de mesure à 00 h et examen de 04 h | Refaire l’analyse des motifs après clôture effective des ventes. Un achat devenait-il admissible ce jour-là, plus tard, ou jamais ? Si la vente reste ouverte à 04 h, aucun achat rétroactif à 00 h. |
| 46 à 65 s | 29 janvier à 00 h → 4 février à 04 h | La mesure finale est de +45 633,23 sur 37 intervalles H4. Pourquoi conserver ou clôturer les achats à l’approche du 4 février ? À quel moment le modèle sort-il effectivement, même si c’est plus tôt ou plus tard ? |

Les mesures successives n’ont pas exactement les mêmes niveaux à leurs jonctions. Ne raccorde jamais artificiellement les extrêmes. Simule la séquence A → B → C → D en continu, avec un état de portefeuille unique, en plus des vues isolées. Aucune branche ne doit récupérer le portefeuille d’une autre au changement d’année. Si le moteur ne détient aucune ligne au moment d’une sortie envisagée, indique « aucun panier à clôturer ». Une éventuelle première entrée reste possible selon les règles ordinaires. Toute position imposée pour étudier une alternative relève d’un scénario exploratoire séparé.

Les vidéos sont des questions de recherche connues après coup. Elles ne donnent ni les étiquettes des décisions en temps réel, ni des démonstrations humaines en aveugle. Utilise-les pour expliquer et tester l’interface. Interdis toute règle basée sur leurs dates, leurs sommets, leurs couleurs futures ou leur résultat. Un modèle qui s’abstient, se trompe ou sort tôt doit rester visible. Un test ne doit jamais exiger un gain ou six achats.

### Première livraison à vérifier avant la campagne lourde

1. Résous l’alignement des heures serveur, des heures enregistrées et de l’UTC avec les métadonnées locales. Documente toute ambiguïté sans choisir le décalage le plus rentable. Identifie l’ouverture, la disponibilité, la décision, l’envoi simulé et l’exécution.
2. Livre une page de rejeu locale sur A et le renforcement du 24 janvier dans B. Montre la décision sans futur, ses sources, la décision alternative, puis la révélation de la suite réelle. À défaut de données alignables, affiche le diagnostic et réalise le test technique sur une autre période admissible clairement identifiée.
3. Étends le rejeu aux quatre mouvements. Vérifie les transitions du 31 décembre et des 27 et 29 janvier, puis la décision autour du 4 février. Contrôle le journal de chaque sortie et de la réévaluation qui suit avant d’étendre le rejeu à toutes les périodes admissibles, y compris les marchés sans grande impulsion. Ne t’arrête pas à la première page.

## 2. Événements, seuil et décisions observables

Conserve quatre mesures distinctes dans le code, les tableaux et le graphique.

| Mesure | Calcul et usage |
|---|---|
| Amplitude historique | Écart orienté entre deux extrêmes connus après coup. Un épisode d’intérêt dépasse strictement 16 000, dans un sens ou l’autre. |
| Potentiel restant estimé | Distribution estimée à l’instant de décision, pour chaque sens et horizon, à partir des seules données disponibles. |
| Excursion favorable observée | Déplacement maximal depuis le prix exécutable de chaque ligne, mesuré après coup. Distingue les périodes avant et après la sortie. |
| Résultat simulé | Résultat réellement comptabilisé par ligne et par panier après exécution et coûts. Afficher aussi le brut et le repli maximal. |

- Le seuil de 16 000 sélectionne les impulsions à étudier. Il ne force ni une attente de 16 000 avant l’entrée, ni une prise de bénéfice immédiate. L’unité de travail est celle du prix affiché. Maintiens séparées la conversion en points MT5, la granularité de cotation et la valeur monétaire tant que leur correspondance n’est pas certifiée. Utilise une grille entière exacte si possible. Teste les écarts égaux, supérieurs et inférieurs au seuil dans les deux sens.
- Reprends le catalogue V2 de changements de direction à plusieurs échelles. Le repli entre le 27 et le 29 janvier peut apparaître comme une impulsion baissière locale à l’intérieur d’une tendance de fond haussière. Conserve les deux échelles à l’évaluation sans faire dépendre la décision de la hausse ultérieure. Conserve une structure reliant tendance principale, corrections, reprises et sous-mouvements. Analyse la sensibilité aux seuils historiques et à la volatilité passée. Conserve à part la date du pivot et la première date où un algorithme pouvait l’identifier. Les extrêmes futurs sont réservés à l’évaluation.
- Construis une table causale de décisions sur **toutes les clôtures H4 admissibles**. En parallèle, reprends les décisions M1 de V2 pour étudier l’anticipation entre deux clôtures H4. Conserve les abstentions, faux départs et périodes calmes. Le catalogue des impulsions réussies ne doit jamais sélectionner les seuls instants auxquels le modèle est interrogé.
- Pour la comparaison V2, conserve le premier franchissement strict de 16 000 depuis l’entrée avant une excursion adverse d’au moins 8 000 sous 14 jours. Traite l’invalidation comme règle de cette expérience. Elle ne définit ni l’entrée V3 ni la durée maximale d’une tendance. Évalue aussi les horizons de 4 h, 12 h, 24 h, 72 h, 7 et 28 jours. Le suivi du panier de long terme doit pouvoir traverser le 1er janvier et dépasser 14 jours. Fige ses propres règles de sortie avant comparaison.
- Distingue expiration, données manquantes, censure, invalidation et contacts concurrents dans une même bougie. Quand les données ne permettent pas d’ordonner deux contacts, publie les résultats des hypothèses favorable et défavorable. Ne reconstruis aucune trajectoire artificielle.

## 3. Décomposer les bougies et rechercher les motifs

Réutilise les 21 unités temporelles répertoriées localement si elles sont disponibles. Mets H4 au centre et affiche rapidement H3, H2, H1, M30, M20, M15, M12, M10, M6, M5, M4, M3, M2 et M1. Intègre H6, H8, H12, D1 et les unités supérieures présentes pour le contexte. S1 exige des ticks fiables horodatés. Ne crée pas de secondes à partir de M1.

- À chaque instant, effectue la jointure d’après l’heure de disponibilité. Compare les bougies clôturées à une branche utilisant la bougie partielle reconstruite avec les seules M1 déjà clôturées. Vérifie les agrégations, trous, doublons et changements de frontière. Une H4 complète sans lacune représente 240 M1 distinctes.
- Décris avant chaque décision les corps, mèches, séquences de couleurs, clôtures relatives, amplitudes, compressions, accélérations, cassures, échecs de cassure, profondeur et durée des replis, vitesse de reprise et ordre d’apparition entre unités. Compare les niveaux absolus aux rendements et aux échelles de volatilité issues du passé.
- Recherche les précurseurs de départ, les reprises après correction et les signes d’épuisement séparément. Compare chaque motif avec des configurations semblables suivies d’une absence de mouvement, d’un mouvement inverse ou d’un déplacement entre 12 000 et 16 000. Publie les numérateurs, dénominateurs, dates, épisodes distincts et effectifs insuffisants.
- Compare recherche exacte sur variables standardisées, distances entre séquences dont DTW, réseaux siamois, apprentissage contrastif, triplets et représentations temporelles disponibles. Déduplique les voisins d’un même épisode. N’utilise que des voisins historiques dont l’issue était déjà connue avant la décision. Gèle index, normalisation et paramètres par pli. Vérifie tout index accéléré contre une référence exacte.
- Pour chaque voisin, expose graphiquement le préfixe comparable, les variables, la distance, l’heure et, après révélation seulement, l’issue. Montre des échecs proches. Mesure la contribution de chaque unité en retirant une branche à la fois.

## 4. Gérer plusieurs positions et les retournements

Implémente un portefeuille chronologique avec une ligne par entrée et un identifiant commun de panier. Le terme « panier » désigne toutes les lignes ouvertes sur la même tendance. Les achats et les ventes doivent suivre des règles symétriques. Gère les ordres simulés en attente et les clôtures partielles. Conserve le grand livre détaillé même si l’interface agrège les positions.

| Situation | Actions admissibles | Informations à expliquer |
|---|---|---|
| Aucune position | `WAIT`, `BUY`, `SELL` | Sens, potentiel, incertitude, seuil d’entrée |
| Tendance en cours | `HOLD`, `ADD_BUY` ou `ADD_SELL` dans le sens détenu | Nouvelle information, amplitude restante et budget disponible |
| Correction ou incertitude | `HOLD`, `REDUCE`, `CLOSE_ALL` | Profondeur du repli, durée et risque de rupture |
| Retournement | `CLOSE_ALL`, puis `WAIT` ou `REVERSE` | Preuve de sortie et justification distincte du sens opposé |

**Règles à rendre vérifiables**

1. Un nouveau signal de continuation doit pouvoir justifier un ajout. Empêche les ordres en double quand un signal inchangé persiste. Définis avant les essais le réarmement du signal, l’espacement, les plafonds de lignes, la taille de chaque tranche et l’exposition maximale. Évalue séparément la possibilité d’ajouter lorsque le panier est déjà gagnant. Aucun doublement destiné à récupérer une perte.
2. Pour chaque ajout, estime le potentiel depuis une référence de prix connue à la décision et précise l’incertitude, l’exposition avant et après, la perte en cas de choc et le risque cumulé. Après exécution simulée, mesure aussi le mouvement réalisé depuis le prix de cette ligne. Une hausse passée de 100 000 ne garantit aucune amplitude restante. Une correction n’impose aucune nouvelle entrée.
3. Fige un budget commun de risque par panier et des limites de perte, de repli, de taille et de durée. En l’absence de taille contractuelle, travaille en exposition normalisée. Calcule le risque cumulé des lignes qui subissent le même choc. Lorsque le budget est épuisé, bloque les ajouts, explique le refus et respecte les sorties de sécurité.
4. Définis des règles observables de poursuite, d’incertitude et de retournement. Compare sortie immédiate, confirmation sur unités inférieures, confirmation H4, stop suiveur, réduction partielle et conservation. Évalue combien de sorties prématurées évitent une perte ou ratent une reprise.
5. Une clôture ne vaut jamais signal opposé. `REVERSE` implique une liquidation effectivement simulée puis une nouvelle décision admissible, avec coûts et délais distincts. Une attente entre les deux est possible. Définis la priorité des règles de sécurité, sorties, annulations et nouvelles entrées si plusieurs événements coïncident.
6. Utilise le premier prix réellement exécutable après la décision selon les conventions V1 vérifiées. Si disponibles, achat à l’Ask et liquidation au Bid, vente au Bid et liquidation à l’Ask. Sinon, explicite les hypothèses OHLC et teste plusieurs spreads, délais, glissements et frais de portage, particulièrement sur 27 jours. Ne décompte jamais deux fois le spread. Sépare paramètres mesurés et hypothétiques.
7. À chaque pas, rapproche quantité, prix moyen pondéré, résultat réalisé, valeur de liquidation des lignes ouvertes, frais et variation totale du portefeuille. Conserve les montants par ligne et par panier. Le nombre de renforcements ne multiplie pas le nombre d’épisodes indépendants.

### Procédure après clôture et changement de sens

Applique cette logique aux deux sens sur l’ensemble de l’historique, quelle que soit la date. Le scénario envisagé le 27 janvier enchaîne clôture des achats, analyse et vente éventuelle. Celui du 29 janvier enchaîne clôture des ventes, analyse et achat éventuel.

1. **Décider de sortir.** Décris séparément la correction, l’incertitude, la rupture confirmée et la sortie de sécurité. Conserve les positions valides à travers les replis selon la règle testée. Dans la variante inspirée des vidéos, la confirmation du retournement clôture toutes les lignes du panier. Garde les sorties partielles comme variantes mesurées à part.
2. **Liquider.** Annule les ajouts en attente devenus incompatibles. Journalise demande, exécution de chaque ligne, frais, solde et heure du retour à une exposition nulle. Tant qu’une ligne subsiste ou qu’un ordre résiduel peut la rouvrir, bloque l’entrée opposée. Conserve la mémoire du portefeuille et les limites de risque encore applicables.
3. **Analyser de nouveau.** Au premier instant admissible après liquidation, réexamine H4 et les unités inférieures disponibles, y compris les motifs de reprise et les échecs proches. Recalcule le potentiel depuis le nouveau prix de référence accessible à la décision. Une analyse peut suivre immédiatement la liquidation si les données permettent d’établir l’ordre des événements. Sinon, attends l’observation suivante et signale la limite temporelle. Ne présume ni un délai obligatoire de quatre heures ni une double exécution au même prix.
4. **Évaluer la nouvelle entrée.** Dans la variante correspondant à la vidéo, exige un motif directionnel indépendant et une estimation favorable pour un déplacement strictement supérieur à 16 000 dans le nouveau sens. Par exemple, estime la probabilité de dépasser 16 000 avant invalidation et avant un horizon défini. Fixe à l’avance horizon, invalidation, seuil d’acceptation, effectif minimal, convention de prix et limites de risque, sur les seules données passées admissibles. Calcule les scores avec les seules informations disponibles au moment du choix. Pour une vente, la baisse est comptée positivement dans le sens de la position. Mesure ensuite le déplacement observé depuis le prix d’exécution simulé. Distingue ce filtre de nouvelle entrée du filtre facultatif sur chaque renforcement.
5. **Décider et suivre.** Si les éléments sont insuffisants, choisis `WAIT`, explique le refus et réévalue aux observations suivantes. Si les conditions sont remplies, simule l’ordre opposé au premier prix exécutable, avec un nouvel identifiant de panier. Relie la sortie et la nouvelle entrée par un identifiant de transition. Après une attente, une reprise dans le sens initial reste possible selon les critères d’entrée ordinaires. Poursuis le suivi jusqu’à une sortie justifiée, y compris au-delà du dernier repère vidéo si les données admissibles le permettent.

En complément de la grille principale, compare, à partir du même état immédiatement avant la sortie, la clôture suivie d’une attente jusqu’au prochain signal ordinaire, la réévaluation dès liquidation et la réévaluation après confirmation supplémentaire. Pour isoler ces effets, conserve la même règle de sortie du panier initial dans les trois variantes. Définis précisément les instants éligibles pour que les variantes soient distinctes. Applique les mêmes coûts et limites de risque. Mesure séparément le délai sans position, les inversions inutiles, les occasions manquées, l’effet net du changement de sens et le repli. Compare aussi la règle de potentiel à un témoin sans ce filtre. N’utilise jamais l’amplitude révélée pour choisir la variante.

### Expérience croisée retenue par Franck

**Avant le premier calcul de performance**, définis le calendrier des décisions, le signal d’ouverture, les critères de continuation, d’alerte de correction et de rupture de fond, les prix de référence, l’horizon de prévision, les plafonds et les coûts. Gèle une configuration par pli sur son passé. Partage les prévisions entre variantes lorsqu’elles ont les mêmes entrées. Sépare les variables de marché des états du portefeuille. Le seuil est exprimé en unités de prix affiché. Il s’applique de manière symétrique en valeur favorable pour les deux directions.

#### A. Filtre à l’entrée et à chaque ajout

Utilise en référence une probabilité calibrée de dépasser **strictement** 16 000 avant invalidation et échéance. Pour le premier protocole comparable à V2, retiens 8 000 d’excursion adverse depuis l’entrée et 14 jours de prévision. Ce délai borne la question prédictive. La position peut rester ouverte au-delà si la politique le permet. Conserve les autres horizons de la section 2 comme analyses de sensibilité.

Estime cette probabilité à partir des seules données disponibles à la décision. Pour l’évaluation de la cible, mesure le déplacement depuis le prix de remplissage simulé de la ligne étudiée, à l’achat comme à la vente. Le remplissage futur et le résultat de la ligne ne peuvent entrer dans le calcul du signal. Fixe le seuil de probabilité, la calibration, le minimum d’observations et le traitement des incertitudes sur les données antérieures du pli. Si le filtre requis est impossible à calculer, refuse l’entrée concernée et explique pourquoi. Ne convertis jamais un score brut en probabilité par simple changement de nom.

- **Pour toute ouverture de panier**, exige dans les neuf scénarios un signal directionnel et le filtre de potentiel supérieur à 16 000. Ne sélectionne jamais seulement les tendances qui ont effectivement dépassé 16 000 ensuite.
- **S · strict.** Pour chaque ajout, exige un nouveau signal de continuation, un avantage net estimé positif après coûts selon une méthode gelée, un budget suffisant et le même filtre de potentiel depuis cette nouvelle entrée.
- **F · flexible.** Applique exactement les mêmes conditions que S, en retirant uniquement l’obligation de satisfaire de nouveau le filtre des 16 000. Un potentiel inférieur peut justifier un ajout. Le filtre reste calculé et consigné pour la comparaison lorsqu’il est disponible. Ne remplace pas ce filtre par un autre seuil d’amplitude. Indique si le score manque, et distingue ces cas des scores insuffisants.
- **N · aucun ajout.** Conserve la première tranche de même taille, le même signal d’ouverture et les mêmes conditions de sortie. Dans un contrôle complémentaire, compare à une entrée unique de taille ajustée sur le passé pour rapprocher l’exposition. Ne dimensionne jamais un témoin à partir de son résultat futur.

Pour le critère net commun aux ajouts, estime la contribution supplémentaire attendue d’une tranche avec la règle de sortie et les coûts gelés, au moyen de résultats antérieurs disponibles hors entraînement. Documente le modèle simple de référence, sa couverture et les cas où il manque. Quand cette estimation est indisponible, le refus est commun à S et F. À état d’entrée identique, tout ajout admis par S doit aussi être admis par F. Cette inclusion ne porte plus sur les transactions réalisées après divergence des portefeuilles.

#### B. Conduite pendant une correction potentiellement importante

Décide à la première **alerte observable**, avant de connaître la taille finale du repli. Distingue l’alerte locale de mouvement opposé, l’invalidation de la tendance de fond et la sortie de sécurité. Décris les variables et seuils de chaque déclencheur, le réarmement après une alerte et la définition d’une reprise. Par exemple, compare une rupture locale sur une unité inférieure avec le maintien d’une structure H4 ou supérieure. Fige une définition exécutable avant comparaison. Ne qualifie jamais un repli de temporaire parce que le cours a finalement repris.

Les trois conduites divergent lors d’une alerte locale alors que la tendance principale reste valide. À chaque alerte testée isolément, copie le même état juste avant la décision, avec les lignes, ordres, prix, limites et historique observables. Traite aussi toutes les fausses alertes et les ruptures qui se prolongent.

- **I · clôture et inversion conditionnelle.** Liquide toutes les lignes. Dès que le portefeuille est effectivement à plat, réévalue le sens opposé selon la procédure ci-dessus. Une inversion exige un signal indépendant et le filtre de nouvelle entrée. Les paniers inverses suivent ensuite les mêmes règles que les autres paniers. Sinon attends. Répète la même logique après une vente, y compris pour un retour à l’achat.
- **M · maintien.** Conserve les lignes existantes pendant la correction tant que la tendance de fond reste valide. Suspends les ajouts pendant l’alerte et interdis toute couverture opposée. À la reprise observable, autorise de nouveau les ajouts selon S, F ou N. Une rupture de fond, une sortie de sécurité ou une échéance commune reste prioritaire. Si le panier existe encore lors d’une reprise, ne simule pas une seconde ouverture initiale.
- **E · clôture et attente, témoin.** Utilise exactement la même liquidation que I. Désactive la réentrée spéciale liée à cette alerte. Attends un nouveau signal ordinaire réarmé, au plus tôt à la première clôture H4 strictement ultérieure à la liquidation. Empêche de rebaptiser le signal inverse immédiat en signal ordinaire. Applique cette même règle aux autres variantes lorsqu’elles se retrouvent à plat après leur éventuelle occasion immédiate.

Dans la grille principale, I dispose d’une seule réévaluation spéciale au premier instant admissible après liquidation, jusqu’à la prochaine décision ordinaire. Si l’ordre des observations impose que cette occasion coïncide avec une entrée ordinaire, consigne une égalité possible entre I et E. Mesure séparément les autres délais de confirmation. Si la même observation déclenche à la fois l’alerte locale et une invalidation de fond, ferme le panier selon la règle commune. Après une invalidation de fond sans arrêt de sécurité, applique la même procédure de réanalyse après liquidation à toutes les branches. Consigne ce cas hors des décisions locales divergentes tout en le conservant dans les comptes continus. Toute sortie de sécurité commune interrompt l’essai d’inversion immédiate et respecte les limites de risque avant reprise. Donne la priorité à la sécurité puis à l’invalidation de fond. Si l’alerte locale ne survient jamais seule, indique que la comparaison de gestion du repli est non identifiable.

#### C. Registre minimal des expériences

Extrais ce bloc en JSON dans la configuration V3. Valide le produit complet des trois lignes par les trois colonnes, sans doublon. Les quatre scénarios principaux répondent aux questions de Franck. Les cinq témoins permettent de distinguer l’effet de l’ajout, de la sortie et du changement de sens. Les autres expériences du cahier des charges restent complémentaires.

```json
{
  "profile": "research-v3",
  "instrument": "Volatility 25 (1s) Index",
  "simulation_only": true,
  "exclusive_end_utc": "2025-01-01T00:00:00Z",
  "threshold": {"value": 16000, "operator": ">", "unit": "price_units"},
  "reference_target": {"adverse_gte": 8000, "horizon_days": 14},
  "sides": ["buy", "sell"],
  "add_policy": {"S": "strict", "F": "flexible", "N": "none"},
  "correction_policy": {"I": "close_reassess", "M": "hold", "E": "close_wait"},
  "primary": ["SI", "SM", "FI", "FM"],
  "controls": ["NI", "NM", "NE", "SE", "FE"],
  "seeds": [42, 137],
  "primary_metric": "mean_daily_net_change",
  "primary_contrasts": {
    "flexible_minus_strict": {"FI": 0.5, "FM": 0.5, "SI": -0.5, "SM": -0.5},
    "inversion_minus_hold": {"SI": 0.5, "FI": 0.5, "SM": -0.5, "FM": -0.5},
    "interaction": {"FI": 1, "SI": -1, "FM": -1, "SM": 1}
  }
}
```

Les graines s’appliquent aux méthodes aléatoires. Réutilise les résultats des règles déterministes identiques. Le profil du JSON désigne l’expérience prévue. Seul le message envoyé par Franck active les entraînements. Les quatre mouvements rétrospectifs ne figurent pas dans la configuration des signaux.

**Lecture des contrastes.** À correction identique, compare F à S pour mesurer l’effet du retrait du filtre sur les ajouts. À filtre identique, compare I à M pour mesurer l’effet combiné de la clôture et de l’inversion conditionnelle. L’interaction mesure si le choix du filtre change cet effet. Pour isoler la clôture, compare E à M. Pour isoler la réévaluation inverse, compare I à E. Pour isoler les ajouts, compare S et F à N dans chaque colonne. Publie aussi le témoin sans aucune opération, hors de cette grille.

### Contrôles complémentaires sur les renforcements

Conserve le protocole principal gelé. Place les variantes supplémentaires hors de la grille des neuf politiques. Décline les expériences suivantes sur toutes les dates admissibles et dans les deux sens. Garde la même première entrée quand tu isoles l’effet des ajouts.

| Variante | Question |
|---|---|
| Aucune opération | Quel est le résultat de l’abstention ? |
| Une seule entrée, aucun ajout | Que produit la tendance initiale seule ? |
| Entrées fractionnées à calendrier fixé | L’espacement suffit-il à expliquer l’écart ? |
| Ajouts sur reprise uniquement | Les motifs de continuation améliorent-ils le choix des dates ? |
| Ajouts exigeant un potentiel restant supérieur à 16 000 | Un filtre strict est-il utile à chaque renforcement ? |
| Ajouts selon potentiel net estimé et risque | Le seuil initial doit-il aussi s’appliquer aux entrées tardives ? |
| Sortie avec ou sans inversion conditionnelle | Que rapporte spécifiquement le changement de direction ? |

Précise comment le potentiel est estimé, en conservant pour référence la probabilité calibrée de franchir le seuil avant invalidation, avec une règle d’acceptation gelée sur le passé. Ne filtre jamais les ajouts selon le mouvement futur réalisé.

Compare à plafond de risque identique et publie l’exposition réellement consommée en quantité × temps. Ajoute un témoin à exposition comparable. Pour chaque ajout, rejoue la même séquence en retirant uniquement cette ligne à sorties fixes, puis simule la politique complète sans cet ajout en recalculant les décisions suivantes. Sépare la contribution comptable et les effets sur la suite. Affiche en particulier le 24 janvier avec et sans ajout, y compris si le modèle a refusé de renforcer. Identifie toute entrée imposée pour illustration et exclus-la des statistiques de la politique.

## 5. Approches à évaluer en profondeur

Exécute d’abord les neuf politiques avec un unique modèle de référence choisi sur le passé. Pour isoler les deux choix, conserve les mêmes prévisions et le même modèle dans cette comparaison. Évalue ensuite les familles complémentaires à budget documenté. Distingue les politiques apprises qui changent les règles du protocole principal. Pour chaque famille, livre une référence simple, une implémentation opérationnelle ou une réutilisation vérifiée, des tests, un résultat mesuré ou un obstacle documenté. Une classe déclarée ne prouve pas qu’elle contribue aux décisions.

- **État du marché.** Compare règles de structure, détection de ruptures en ligne et modèle de régimes. Utilise uniquement l’état filtré au temps courant. Compare avec les états reconstruits après coup dans un volet descriptif isolé.
- **Prévision.** Compare fréquences de base, règles V1, consensus V2 gelé, voisins, modèles tabulaires, LSTM, TCN, Transformer multi-échelle et PatchTST selon disponibilité. Compare les estimations de sens, de poursuite et d’amplitude. Distingue score brut, probabilité calibrée et décision.
- **Durée et amplitude.** Réutilise les risques concurrents et l’analyse de survie pour estimer la probabilité de poursuite, d’invalidation ou de non-résolution par horizon. Estime des quantiles d’amplitude restante et de recul adverse. Vérifie la calibration et la couverture. Compare au simple historique de cas analogues.
- **Décisions séquentielles.** Compare les règles explicites à l’arrêt optimal, au RL avec DQN et PPO si disponibles et à une variante hiérarchique séparant la décision de tendance de la gestion des lignes. Masque les actions impossibles. Les prévisions d’entrée en apprentissage doivent elles-mêmes venir de plis chronologiques antérieurs. Le cumul des récompenses financières doit retrouver la variation du grand livre. Isole toute pénalité de risque. Compare avec et sans renforcement et avec et sans changement de sens.
- **Apprentissage par imitation et IRL.** Crée un enregistreur humain en aveugle. Stocke les observations réellement visibles, le choix, l’heure, les hésitations, l’abstention, la raison, les positions et la version. Écarte du corpus les vidéos, cas connus, notes rétrospectives et sessions après révélation. Compare imitation directe et apprentissage inverse uniquement si les démonstrations admissibles sont suffisantes et diversifiées. Sinon, teste la récupération sur données de test séparées et indique « IRL humain non évaluable ». Vérifie le périmètre des anciennes actions conserver/sortir avant toute extension aux ajouts.

## 6. Atelier visuel interactif en français

Réutilise les composants de l’atelier V2.2 sans modifier les originaux. Livre `reports/v3_vol25/index.html`, utilisable hors ligne avec ses ressources locales. Ajoute une visite guidée « Les trois vidéos » et un mode aveugle distinct dont les fenêtres sont tirées indépendamment des résultats.

1. **Rejeu synchronisé.** Graphique principal en chandeliers H4, sélecteurs des autres unités, même curseur de disponibilité, lecture, pause, vitesse, pas M1 ou H4, zoom, saut à une décision, règle de mesure et retour au début. Affiche séparément l’heure graphique et l’heure enregistrée. Permets de passer de la tendance complète à l’intérieur d’une H4.
2. **Chronologie des décisions.** Donne un symbole et un identifiant à chaque ouverture, ajout, maintien, refus, réduction, clôture et inversion. Trace la durée de vie de chaque ligne sur une frise. Montre quatre réponses à chaque pas. Que sait le modèle ? Qu’est-ce qui vient de changer ? Pourquoi a-t-il choisi cette action ? Qu’est-ce qui l’empêche de renforcer ou de sortir ?
3. **Panier et risque.** Affiche les lignes individuelles, le prix moyen, l’exposition, le risque disponible, les coûts, le résultat latent et réalisé, le meilleur gain observé jusqu’ici et le repli. Relie un clic sur un montant à son calcul dans le grand livre.
4. **Comparateur.** Deux replays synchronisés sur les mêmes prix. À gauche une entrée unique, à droite les ajouts. Permets de désactiver un ajout, d’essayer une autre sortie ou d’attendre avant d’inverser. Montre les changements d’exposition et de coûts. Identifie clairement tout essai manuel comme exploratoire.
5. **Motifs et modèles.** Pour chaque décision, ouvre les bougies déterminantes, voisins positifs et négatifs, branches utilisées, scores, règles et seuils. Affiche la fonction locale, les lignes de code vérifiées, la source, l’empreinte et l’identifiant de l’expérience. Distingue les calculs exacts, les ablations et les interprétations. Indique les éléments indisponibles.
6. **Carnet et démonstrations.** Permets de décider manuellement avant révélation, d’expliquer le choix, de le verrouiller puis de le comparer au modèle. Une session révélée ou revenue en arrière après avoir vu le futur reste exploratoire. Sépare le carnet d’idées des démonstrations admissibles. Fournis export et réimport JSON versionnés, CSV et synthèse Markdown. Ne transforme pas un panier en une transaction unique pour le format simplifié V2.
7. **Masquage et accessibilité.** En mode aveugle, ne révèle rien via les titres, échelles, axes, dates de fin, marqueurs, listes, infobulles, préchargements consultables, noms de fichiers ou statistiques futures. Teste l’affichage ordinateur et mobile, le clavier, les symboles indépendants des couleurs et l’absence de requêtes externes. Une donnée absente reste signalée.
8. **Transitions.** Dans la visite guidée, ouvre deux fiches liées pour chaque changement de sens. La première explique la clôture du panier et son exécution. La seconde montre ce que le moteur savait ensuite, le motif opposé, le potentiel, le seuil, le risque et l’action retenue, y compris une attente. Permets d’avancer jusqu’à la prochaine décision sans révéler sa date à l’avance en mode aveugle. N’affiche l’amplitude historique et les conséquences des alternatives qu’après révélation.
9. **Vue « Faut-il renforcer ou conserver ? ».** Ajoute une matrice de quatre cases avec les résultats nets, les replis et l’exposition, puis un volet pour les cinq témoins. En cliquant sur deux cases, synchronise les courbes, affiche la première décision qui diffère et explique la condition responsable. Montre le nombre d’occasions où chaque filtre a effectivement produit une différence. Dans le parcours des vidéos, propose trois raccourcis après révélation.

| Raccourci | Comparaison à l’écran |
|---|---|
| 24 janvier | Même panier avant l’ajout. Afficher le potentiel estimé et le seuil, puis S, F et N avec frais et risque. Si aucun panier n’existe, le signaler avant le scénario manuel. |
| 27 janvier | Même état avant l’alerte. Montrer la conservation des achats, la clôture avec attente et la clôture avec vente éventuelle. Afficher la vraie heure de chaque exécution. |
| 29 janvier au 4 février | Comparer la reprise d’un panier maintenu au retour à l’achat après liquidation d’une vente. Montrer l’abstention si les critères manquent, puis l’origine de la décision de sortie. |

Pour chaque date, sépare la politique réellement suivie du rejeu à état imposé. Interdis toute présentation de ce dernier comme une transaction du modèle. Les raccourcis et la matrice de résultats ne doivent pas renseigner le mode en aveugle.

Teste les quatre cas connus ainsi que des échecs, des retournements avortés, des abstentions et des ajouts nuisibles réellement observés lorsqu’ils existent. Tous les éléments cliquables doivent conduire à une preuve ou expliquer la donnée manquante.

## 7. Validation et contrôles indépendants

Les chiffres antérieurs sont des repères à rapprocher de leurs définitions locales. V2 a rapporté 308 grandes jambes, 112 encore accessibles après confirmation et 69 groupes temporels disjoints. V2.2 a rapporté 935 confirmations, 793 cas résolus, 232 succès, soit 29,26 % contre 30,05 % en référence. Le consensus n’a démontré aucun avantage robuste. Ne confonds pas ces populations ni un changement de dénominateur avec une amélioration.

- Gèle avant les résultats V3 la question principale, le calendrier, les coûts, le budget, les témoins, les critères d’ajout et de retournement, les graines et les métriques. Utilise comme mesure principale la différence appariée de résultat net par jour calendaire sous le même plafond de risque. Applique les trois contrastes de la section 4. Pour chaque conduite pendant une correction, mesure aussi la différence par rapport à une entrée unique. Rapporte conjointement repli maximal et exposition. Documente séparément les recherches exploratoires.
- Utilise des plis chronologiques avec purge des fenêtres de cibles et des épisodes chevauchants, calibration sur une période antérieure et sélection imbriquée. Respecte les états de portefeuille aux frontières. Les décisions de décembre 2023 et janvier 2024 peuvent appartenir au même panier. Ne compte ni les années traversées, ni les graines 42 et 137, ni les lignes d’un panier comme répétitions indépendantes.
- Sépare les quatre mouvements connus des contrôles sur les autres périodes. Fournis une analyse de sensibilité excluant les fenêtres vidéo et les trajectoires qui les recouvrent. Les années 2023 et 2024 restent du développement exploré. Prépare un protocole prospectif sur des données réellement inédites sans les ouvrir.
- Publie, par sens, année, graine et régime, précision, rappel par épisode, fausses alertes par semaine, avance ou retard, couverture, calibration, score de Brier, amplitude restante, temps exposé, nombre d’ajouts, résultat net par jour incluant les jours inactifs, perte maximale, repli, gain rendu et fréquence des inversions inutiles. Donne les effectifs, intervalles par blocs adaptés aux dépendances, sensibilités aux blocs, coûts et délais, corrections de multiplicité et concentration des gains.
- Compare aux signaux décalés, témoins aléatoires appariés et politiques simples à prix et coûts identiques. Isole l’apport du moment d’entrée, du sens, des ajouts, des sorties et des inversions. Rapporte les résultats négatifs et l’incertitude. Si l’effectif ne permet pas de conclure, écris-le.

### Comment départager les politiques

1. **Évaluation principale en continu.** Sur un calendrier commun, fais évoluer neuf portefeuilles indépendants à partir du même état initial, avec les mêmes observations, hypothèses de prix, budget maximal et coûts unitaires. Chaque politique conserve son propre historique. Interdis les remises à zéro artificielles au 1er janvier. Définis une règle explicite pour les frontières de plis, les journées incomplètes et la dernière valorisation observable. Ne traite pas une journée manquante comme un jour sans transaction. Présente le détail des exclusions communes.
2. **Mesure quotidienne.** Calcule chaque jour la variation de la valeur nette du portefeuille, positions ouvertes valorisées à leur prix de liquidation simulé, frais déduits une seule fois. Inclus les jours inactifs, avec variation nulle uniquement si la valeur ne change pas. Vérifie que la somme des variations retrouve la différence entre la valeur finale et la valeur initiale. Sépare la performance réalisée de la part latente. Exprime les résultats en unités de prix pondérées par exposition normalisée tant que la conversion monétaire n’est pas certifiée.
3. **Mesure des écarts.** Applique les coefficients du registre aux variations des mêmes jours, puis moyenne les différences. Publie aussi les quatre écarts simples FI − SI, FM − SM, SI − SM et FI − FM. Présente pour chaque politique le niveau absolu, le nombre de journées où les actions ont divergé, la fréquence d’activation des règles, l’exposition cumulée, le pire repli et les coûts. Si les décisions sont identiques ou l’échantillon trop faible, déclare l’effet non identifiable ou incertain.
4. **Vérification à état commun.** En complément du calcul continu, compare les branches localement depuis chaque état précédant un ajout ou une alerte, sur un horizon fixé avant comparaison et avec la même règle de valorisation terminale. Isole l’effet d’un seul choix, puis laisse chaque politique réagir à la suite. Ces essais peuvent se chevaucher. Ne les additionne pas pour reconstituer la performance du portefeuille. Distingue les politiques effectivement simulées des interventions manuelles.
5. **Incertitude.** Pour les trois contrastes principaux, estime les intervalles à 95 % sur des blocs temporels appariés communs à toutes les variantes. Justifie leur longueur selon la dépendance et les durées de position, puis teste d’autres longueurs. Corrige les trois tests principaux par Holm au niveau familial de 5 %. Définis avant évaluation les critères de sélection d’un modèle par pli et les familles des autres comparaisons. Si plusieurs modèles, horizons ou seuils sont utilisés pour désigner un gagnant, intègre cette sélection à la validation et à la correction. Les métriques d’ajout par rapport à N sont des diagnostics d’attribution prévus. Les variantes supplémentaires sont exploratoires.
6. **Verdict par question.** Un avantage relatif entre deux politiques déficitaires peut correspondre à une perte moindre. Donne séparément l’écart statistique, le résultat net absolu et les conséquences sur le risque. En cas d’interaction importante, présente les différences conditionnelles et évite une recommandation globale fondée sur la moyenne. Si les preuves sont insuffisantes, formule le résultat comme indéterminé. Aucune conclusion de rentabilité future à partir des seuls historiques déjà étudiés.

### Tests bloquants pour la validité des résultats

- Tronque puis modifie le futur sur des copies de test. À l’instant de décision, les bougies, variables, voisins, scores, ordres simulés, positions et vues disponibles doivent être identiques. Teste spécifiquement la couleur future du 29 décembre à 16 h. Vérifie qu’une fuite volontaire sur jeu artificiel est détectée.
- Vérifie le seuil strict, les cas miroirs achat/vente, les frais comptés une seule fois, les contacts simultanés, la censure à la frontière de 2025, les trous, l’alignement H4/M1 et les séries partielles.
- Vérifie les paniers de plusieurs lignes, les ajouts refusés, une réduction, la clôture totale, les inversions, la latence, les plafonds d’exposition, la conservation du solde et la reprise au milieu d’une tendance. Zéro position résiduelle après liquidation complète. Aucun ordre exécuté deux fois.
- Rejoue sur données de test les deux sens de transition. Couvre une liquidation partielle avec ajout encore en attente, une clôture sans signal opposé, un signal valide dès liquidation, une entrée différée et une reprise dans le sens initial. Vérifie le refus si le potentiel manque, si le budget est épuisé ou si l’ordre temporel est indéterminé. Un allongement du délai de sortie ne doit jamais avancer l’entrée suivante.
- Sur les repères des 27 et 29 janvier et du 4 février, modifie uniquement les bougies futures sur une copie. Les explications, actions et états déjà connus doivent rester identiques. Vérifie les deux repères du 29 janvier et interdis tout chevauchement entre les lignes des deux sens. Les heures de la vidéo servent de points d’inspection uniquement.
- Compare les résultats du moteur accéléré à un scanner séquentiel simple sur des cas vérifiés. Exécute les tests de régression locaux compatibles avec les contraintes de lecture. Contrôle dans un navigateur local les données affichées, les exports et le masquage du futur. Toute défaillance invalide le résultat concerné jusqu’à sa correction.
- Valide exactement neuf identifiants distincts dans le registre, les deux directions et les trois contrastes. Chaque scénario dispose d’un statut par pli. Une absence de transactions donne un résultat de portefeuille à plat si la simulation a bien eu lieu. Un scénario non exécuté reste manquant. Un contraste qui en dépend reste indisponible.
- Sur des cas de test artificiels et isolés, impose le même état avec filtre d’ajout refusé, puis accepté. Vérifie que F peut ajouter quand S refuse, que S et F s’accordent quand le filtre passe et que N n’ajoute jamais. Vérifie que les ouvertures initiales et inverses restent filtrées en F. Simule aussi l’épuisement du budget et l’absence d’estimation.
- Au même signal de correction, vérifie M avec maintien et ajouts suspendus, I avec clôture puis attente ou inversion, E avec clôture sans inversion immédiate. Vérifie qu’une alerte suivie d’une rupture de fond peut faire perdre le panier conservé, qu’une reprise débloque les ajouts selon la règle et que les limites de sécurité l’emportent sur tous les choix. Rejoue les cas miroirs acheteur et vendeur.
- Vérifie que des séries quotidiennes identiques donnent trois contrastes nuls, qu’un avantage constant de F sur S donne une interaction nulle et qu’un effet limité à FI est correctement identifié. Recalcule les trois contrastes indépendamment depuis le journal quotidien. Contrôle l’égalité avec les fichiers exportés et les chiffres de l’atelier.

## 8. Six spécialistes, calcul parallèle et reprise

Lance six sous-agents si le client le permet, par vagues si nécessaire. Coordonne les contrats de données, les dépendances et les écritures. Chaque lot doit avoir un responsable et un relecteur distinct. Si la délégation est indisponible, traite les six lots et indique les limites de la revue indépendante.

| Lot | Travail à produire | Relecture demandée |
|---|---|---|
| 1 · Données et temps | Alignement vidéo, Parquet, barres complètes et partielles, dates de disponibilité | Lot 6 |
| 2 · Événements et statistiques | Tendances, motifs, négatifs, témoins, intervalles et effets des ajouts | Lot 1 |
| 3 · Modèles et similarité | Représentations, voisins, régimes, prévisions et calibration | Lot 2 |
| 4 · Simulation et décision | Moteur de panier, risque, sorties, changements de sens, RL et IRL | Lot 6 |
| 5 · Atelier | Rejeu, comparateur, frise des positions, démonstrations, tests navigateur | Lot 4 |
| 6 · Calcul et audit | Multiprocessing, GPU, contrôle des fuites, parité et reprise | Lots 2 et 3 |

Le lot 4 implémente les neuf politiques. Le lot 2 recalcule indépendamment les contrastes depuis les comptes quotidiens. Le lot 6 rapproche les décisions, les montants et les cas limites. Le lot 5 vérifie que les chiffres visibles correspondent aux exports. Les agents se partagent une allocation unique. Évite la multiplication des groupes de processus et des entraînements en double.

- Détecte Slurm ou l’ordonnanceur local, le quota CPU, la RAM, le stockage, la durée disponible et les GPU effectivement attribués. Ne prends aucune ressource hors allocation. Mets en œuvre le multiprocessing CPU avec `spawn`, une file bornée, une limite des threads BLAS et des lots de taille mesurée. Utilise les scans Parquet par colonnes, vectorisation, tableaux mappés en mémoire, caches par empreinte et calcul incrémental.
- Utilise les quatre NVIDIA L40S si attribuées et utiles. Affecte de préférence des tâches indépendantes par GPU, par exemple plis, graines, entraînements V3 autorisés ou inférence des réseaux archivés. Mesure débit, mémoire, temps et parité FP32/BF16. Réévalue les décisions proches des seuils en précision de référence. Ne parallélise pas les dates d’un même portefeuille en perdant son état. Gère les frontières des partitions et la mémoire de chaque processus.
- Exécute un petit essai reproductible puis les campagnes admissibles. Utilise une soumission locale résistant à une déconnexion SSH lorsque l’ordonnanceur le permet. Journalise les identifiants de tâches, l’avancement, les durées, le budget et les erreurs. Empêche une seconde copie active. Sauvegarde les états, les générateurs aléatoires, les ordres pendants et les empreintes de façon atomique.
- Teste une interruption maîtrisée du pilote et vérifie l’identité du résultat après reprise sans doublon. Réutilise chaque étape valide. Invalide seulement les sorties dont les dépendances ont changé. Ne déclare jamais une campagne achevée si des tâches sont encore en cours ou si une preuve manque.

## 9. Livrables et compte rendu attendus

Intègre la V3 à l’architecture de la CLI locale. Fournis au minimum les opérations de diagnostic, préparation, pilote, recherche, rejeu, comparaison, rapport, vérification et reprise. Crée un lanceur `scripts/v3/run.sh` ou un équivalent documenté cohérent avec le projet. Vérifie les commandes avant de les annoncer. Un lancement en mode reprise doit retrouver le profil initial et respecter l’autorisation d’entraînement.

| Chemin souhaité | Contenu |
|---|---|
| `reports/v3_vol25/index.html` | Atelier interactif autonome et parcours guidé des quatre mouvements |
| `reports/v3_vol25/VIDEOS.md` | Concordance des dates et niveaux, explication pas à pas, différences entre curseur, modèle et exécution |
| `reports/v3_vol25/comparaisons/transitions.csv` | Une ligne par réévaluation après sortie, avec identifiants, sens, heures du signal, de la liquidation et de la réanalyse, motif, potentiel, horizon, seuil, risque, décision, motif du refus éventuel, heure et prix d’exécution si applicable, coûts et résultat après révélation. Laisse les champs sans objet vides et explique les absences. |
| `reports/v3_vol25/SYNTHESE.md` | Verdict par question, effets mesurés, incertitudes, coûts et résultats négatifs |
| `reports/v3_vol25/comparaisons/` | Tableaux exportables, comparaisons appariées, ablations et cas d’échec |
| `docs/v3_vol25/PLAN_EXPERIENCES.json` | Registre extrait de la section 4, contrôlé et relié aux paramètres effectifs gelés par pli. |
| `reports/v3_vol25/comparaisons/portefeuilles_journaliers.csv` | Jour, pli, politique, modèle, graine, valeur initiale et finale, variation nette, frais, exposition, repli, statut et identifiant d’exécution. |
| `reports/v3_vol25/comparaisons/contrastes.csv` | Comparaison, coefficients, période, taille de l’effet, intervalle, blocs, effectifs, correction statistique, risque et conclusion. |
| `reports/v3_vol25/comparaisons/decisions_divergentes.csv` | État commun, date, règle, score, seuil, action par branche, raison, coûts et résultat après révélation. |
| `artifacts/v3_vol25/` | Décisions, ordres simulés, lignes, paniers, témoins, modèles V3 autorisés, journaux, empreintes et état de reprise |
| `docs/v3_vol25/PROTOCOLE.md` | Définitions gelées, hypothèses, variantes, exclusions et règles de décision |
| `docs/v3_vol25/COUVERTURE.csv` | Exigence, auteur, revue, code, test, artefact, statut et limite |
| `docs/v3_vol25/REPRISE.md` | Installation locale existante, profils, ressources, ouverture du rapport et commandes exactes |

Termine par des réponses chiffrées et compréhensibles en français.

1. Que savait le modèle à la clôture de la verte du 29 décembre ? Aurait-il vendu, attendu ou pris la mauvaise direction ?
2. Parmi les six entrées envisagées dans la hausse, lesquelles étaient défendables à l’instant considéré ? Pourquoi les autres ont-elles été refusées ?
3. Qu’a changé le dernier ajout du 24 janvier dans le résultat et le risque du panier ?
4. Quand la clôture des achats devient-elle justifiée ? À quel instant une vente devient-elle justifiée séparément ? Même question pour le retour à l’achat du 29 janvier. Dans les deux cas, quel motif et quelle estimation du potentiel supérieur à 16 000 étaient disponibles avant la nouvelle entrée ? Quel délai sépare les exécutions ? Qu’est-ce qui justifie de sortir ou de conserver les achats autour du 4 février ? Quel écart net mesure-t-on par rapport à l’attente ?
5. Quels motifs apportent une information mesurable hors de ces exemples connus ? Quel résultat subsiste après coûts, comparaison aux témoins et correction des essais ?
6. Quelles approches sont effectivement utilisées, lesquelles restent non évaluables et quelle unique hypothèse mérite une future validation indépendante ?
7. Quand le filtre de 16 000 sur chaque ajout a-t-il changé une décision, et avec quel effet net et quel repli par rapport au filtre à l’ouverture seule ?
8. Lors d’une alerte de correction, quelle part de l’écart vient de la liquidation et quelle part vient du changement de sens ? Le verdict varie-t-il selon la règle de renforcement et reste-t-il valable hors des vidéos ?

Donne enfin le chemin exact de l’atelier, une visite guidée de cinq minutes, les tests réellement exécutés, les différences de résultats à expliquer et la commande vérifiée de reprise. N’invente aucun chiffre. Ne transforme pas une belle trajectoire historique en promesse de rentabilité.

---

## Message de lancement à copier dans Codex

Dépose uniquement ce fichier à la racine du projet ouvert sur le cluster. Envoie une fois ce bloc dans Codex. Le profil de recherche active les nouveaux entraînements V3 après les contrôles du pilote, dans la limite des ressources allouées. Le rejeu initial conserve les modèles antérieurs intacts.

```text
Lis intégralement PROMPT_CODEX_V3_VOL25_FINAL.md dans le projet ouvert
sur mon cluster. Implémente, teste et exécute la V3 dans ce dossier.
J’active le profil research-v3 pour les entraînements V3 isolés après
validation du pilote. Commence par le rejeu à futur masqué.

Exécute les quatre scénarios croisés et leurs cinq témoins dans les
deux sens. Rejoue les quatre mouvements des vidéos en continu, puis
évalue tout l’historique admissible sans imposer les dates ni les gains.

Mobilise six sous-agents avec revues croisées, le multiprocessing CPU
et les quatre L40S selon l’allocation disponible. Préserve les données
et les versions précédentes. Aucun Git, GitHub, accès externe, transfert
ou ordre réel. Garde 2025 et les années suivantes verrouillées.

Livre l’atelier visuel, les comparaisons après coûts, les tests, les
limites et la commande de reprise vérifiée. Évite tout calcul en double.
```
