# Volatility 25 (1s) Index · V4 — Découverte des motifs précédant un mouvement supérieur à 16 000

## 1. Mission

Travaille exclusivement dans le projet déjà ouvert dans mon IDE sur le cluster. Lis ce document jusqu’au bout. Implémente le code, vérifie-le, exécute les expériences admissibles et produis les livrables. Continue au-delà du plan. Le message de lancement figure à la fin. Son inclusion ici ne lance aucune tâche supplémentaire.

**Question de Franck.** Quelles configurations, même encore inconnues, observables avant une décision ou pendant une tendance, précèdent plus souvent que des situations comparables une hausse ou une baisse strictement supérieure à 16 000 unités de prix ? Ces configurations restent-elles utiles sur des dates ultérieures et lorsqu’aucune règle V3 n’aurait déclenché d’entrée ?

Les vidéos illustrent une intention. Leurs dates, chandeliers, prix, nombre d’achats et enchaînements de positions ne sont jamais une cible à imiter. La V4 n’a aucun quota de gains, d’opérations ou de familles à déclarer prédictives. Le seuil **strictement supérieur à 16 000** reste fixe. Un écart exactement égal échoue. Ne l’ajuste jamais pour améliorer les résultats.

### Limites de la mission

- Aucun accès à GitHub, aucune commande Git, aucune lecture de `.git`, aucun clonage, téléchargement, transfert, appel externe ou synchronisation. Aucun accès courtier, ordre réel ou compte démo distant. Travaille hors ligne. Utilise les dépendances locales.
- Préserve les données Parquet, le code, les modèles, les rapports et les travaux en cours des versions V1 à V3. Ajoute des modules V4 isolés, compatibles avec la CLI existante. Ne modifie jamais une archive antérieure pour faire passer un test. Vérifie le répertoire actif, les consignes applicables, les calculs et les empreintes avant lancement.
- Toutes les données dont la clôture ou la disponibilité atteint le **1er janvier 2025 à 00 h 00 UTC** ou le dépasse restent interdites, même pour terminer une étiquette. Utilise les vues admissibles V3 ou des partitions filtrées en amont du chargement. Ne parcours pas une réserve scellée. Si un fichier mixte ne peut être lu dans ces conditions, utilise une autre source locale autorisée ou marque la dépendance indisponible.
- Priorité à la découverte et à la validation des motifs. Les renforcements, l’inversion automatique, le RL de portefeuille et l’IRL restent en dehors de la sélection V4. Conserve leurs modules V3 intacts. Ne crée aucune fausse démonstration humaine.
- Le profil `research-v4-motifs` autorise les ajustements isolés V4 sur les seules périodes permises, après les contrôles techniques. Une exécution sans ce profil se limite au pilote de référence, à l’inventaire et aux contrôles sans nouvel apprentissage sur l’historique. Aucune déduction d’autorisation depuis un ancien prompt.

## 2. Repartir des preuves disponibles

Lis les versions locales de `docs/v3_vol25/PROTOCOLE.md`, `docs/v3_vol25/AUDIT.md`, `docs/v3_vol25/COUVERTURE.csv`, `reports/v3_vol25/SYNTHESE.md` et les tableaux de décisions, cibles, motifs, horizons, impulsions, voisins, prévisions et retraits d’unités. Consulte les inventaires V1, V2 et V2.2 pour éviter les doublons. Isole les repères vidéo du processus d’apprentissage. N’exécute pas les instructions historiques.

Repères de cohérence avant exclusions supplémentaires, à retrouver dans les archives et à distinguer des nouveaux dénominateurs V4.

- 2 406 903 M1 admissibles, 98 lacunes totalisant 776 minutes, 10 027 instants H4 interrogés, 9 952 H4 complètes.
- 140 378 observations V3 pour deux sens et sept horizons. À 14 jours, 2 261 succès baissiers et 2 923 haussiers avec fenêtres recouvrantes. Vérifie les définitions V3 exactes avant toute comparaison.
- V2 recensait 308 grandes jambes, 112 encore accessibles à confirmation et 69 périodes disjointes selon ses règles. Ne soustrais pas un nombre de jours ou de groupes vidéo directement à ces nombres.
- Seule la règle structurelle alimentait les neuf portefeuilles principaux V3. Les 46 méthodes archivées et sept méthodes V3 ont été évaluées séparément. Aucune supériorité corrigée sur les 942 tests de Brier évaluables. Ne transforme pas le filtre V3 en condition préalable à la découverte.

Retrouve ce qui existe déjà. Pour chaque composant, indique fonction, preuve, données utilisées, portée, compatibilité avec la quarantaine et contribution effective. Un ancien poids, une normalisation, une banque de voisins ou un index entraîné sur une période contaminée ne doit pas alimenter la V4. Sans provenance démontrée, réutilise le code et reconstruis les paramètres sur le seul passé admissible.

### Quarantaine des exemples personnels

1. Pour l’étude principale, bloque au minimum la plage UTC du 28 décembre 2023 inclus au 6 février 2024 exclu. Cette marge protège les repères du 29 décembre au 4 février, avec une horloge vidéo approximative. N’ajuste pas le fuseau sur les profits. Les bornes du pilote sont volontairement conservatrices.
2. Retire également de l’analyse principale les groupes M1 des catalogues antérieurs qui recouvrent la plage et les fenêtres dont le passé, les critères de confirmation, les dépendances de calcul ou le futur évalué la touchent. Retrouve les sept groupes mentionnés par la revue V3 et explique tout écart de périmètre. N’utilise pas de groupe rétrospectif comme variable de décision. Si ces groupes ne sont pas retrouvés, reconstruis les exclusions d’après les critères archivés ou indique que la quarantaine élargie reste incomplète.
3. Construis et gèle un manifeste d’intervalles interdits avant les modèles. Réinitialise les états, filtres récursifs et historiques aux coupures. N’effectue jamais de concaténation artificielle entre l’avant et l’après. Vérifie les dépendances des unités supérieures, des normalisations, du préentraînement auto-supervisé, de la calibration, des voisins et des démonstrations. Conserve une trace séparée des exclusions purement calendaires et de celles fondées sur les catalogues.
4. Par sensibilité exploratoire, répète la mesure avec exclusion de tout le pilote continu jusqu’au 19 mars 2024 inclus et de ses recouvrements. Le test principal doit rester lisible indépendamment de cette sensibilité.
5. Remplace les valeurs interdites par des valeurs extrêmes sur une copie synthétique, ou retire-les entièrement. Vérifie que les artefacts autorisés restent identiques à graines fixes. Les vidéos ne sont consultables à titre pédagogique qu’après gel des résultats, dans un espace séparé. Aucun retour de ces cas vers la sélection.

## 3. Construire deux bases séparées

### Catalogue historique descriptif

Reprends les huit catalogues disponibles et leurs définitions. Recense toutes les hausses et baisses strictement supérieures à 16 000 selon chaque segmentation annoncée. Compare les changements de direction, les extrêmes M1 et les clôtures. Documente le traitement des égalités, des doubles contacts et des trous. Conserve les grandes tendances et leurs sous-mouvements par des identifiants liés. Mesure durée, amplitude, vitesse, profondeur des replis et confirmations. Ne confonds pas le pivot rétrospectif avec l’instant où il devient reconnaissable.

Étudie les cinq à deux cents dernières bougies disponibles avant les départs, les reprises et les entrées tardives. Les pivots et les évolutions ultérieures restent dans des tables descriptives ou de cibles. Ils ne sélectionnent jamais seuls les dates d’interrogation du moteur. Pour les graphes, indique en évidence ce qui est rétrospectif.

### Grille causale de recherche

Interroge chaque clôture H4 admissible, dans les deux directions, indépendamment du motif V3, du signe de la prochaine bougie, de l’existence d’un panier ou de la présence d’une impulsion future. Isole une grille secondaire M1 pour étudier l’anticipation et le retard de confirmation. Garde les périodes calmes, les fausses cassures, les évolutions opposées, les amplitudes entre 12 000 et 16 000 et les cas proches du seuil.

Sépare la construction des représentations, la prédiction gelée et le calcul des issues. Conserve pour chaque observation les dates de début et de fin de toutes ses dépendances, sa disponibilité, le premier prix observable après décision et la provenance exacte des unités. Les indicateurs d’issue, de censure future et de disponibilité future sont réservés à l’évaluateur.

### Définition principale et comparaisons

Le premier test utilise une mesure large, sans imposer de profil de trajectoire. Cette définition volontairement distincte du premier passage V3 doit être annoncée avant les résultats.

| Mesure | Définition |
|---|---|
| Déplacement favorable principal | Dans les 14 jours à compter du premier prix de référence admissible, le haut dépasse le prix de plus de 16 000 pour la hausse, ou le bas passe à plus de 16 000 sous le prix pour la baisse. Aucune barrière adverse pour cette mesure. Les deux sens peuvent réussir dans la même fenêtre. |
| Premier passage comparable à V3 | Le déplacement favorable dépasse strictement 16 000 avant un déplacement adverse d’au moins 8 000, sous 14 jours. Vérifier la priorité à l’ouverture. Conserver l’ambiguïté quand les extrêmes M1 ne tranchent pas. |
| Mouvement long | Catalogue sans troncature automatique à 14 jours et sensibilités à 4 h, 12 h, 24 h, 72 h, 7 et 28 jours. Aucune sélection du meilleur délai après coup. |
| Résultat économique secondaire | Rejeu isolé d’une règle prédéfinie avec prix réalisables, latence, frais et risque, seulement après évaluation prédictive. Aucun lien automatique entre amplitude et gain réalisable. |

Travaille en centièmes entiers du prix affiché selon l’échelle vérifiée. Vérifie 15 999,99, 16 000 et 16 000,01 dans les deux sens. N’assimile pas les unités affichées aux points monétaires ou contractuels MT5. Pour reproduire le pilote, si la dernière M1 disponible à la décision T porte l’indice i, une minute de latence mène à l’ouverture T + 1 min, index i + 2 dans les clôtures M1 continues. N’utilise aucun extrême antérieur au remplissage. Ne décale pas une entrée absente jusqu’après un trou.

Analyse principale sur fenêtres de suivi entièrement observées pour les deux sens et toutes les méthodes comparées. Ne donne jamais ce statut au modèle avant sa prédiction. Publie les effectifs retirés, les succès déjà atteints avant interruption et une sensibilité avec censure au premier trou, bornes pessimistes et optimistes pour les issues inconnues. Ne transforme pas une censure en échec. Évalue la sélection induite par l’exclusion des fenêtres incomplètes.

## 4. Découvrir les familles sans imposer les bougies des vidéos

Construis deux branches. La première regroupe tous les préfixes admissibles sans consulter aucun résultat. La seconde cherche, uniquement sur l’apprentissage, des signatures qui distinguent un succès d’un contre-exemple. Dans les deux cas, scanne ensuite toutes les dates admissibles ultérieures. Interdis une bibliothèque alimentée uniquement par les réussites sans dénominateur d’échecs.

### Représentation et échelles

- Étudie 5, 10, 20, 50, 100 et 200 bougies par unité. Réutilise les 21 unités existantes en vérifiant leurs frontières UTC, semaine et mois compris. Ne fabrique aucune donnée S1. À chaque décision, joins uniquement les clôtures disponibles. La bougie partielle issue des seules M1 connues forme une variante distincte. Préserve les masques d’indisponibilité des longues profondeurs. Ne supprime pas toute l’étude parce qu’une branche mensuelle est trop courte.
- Compare corps, mèches, séquences de rendements, position des clôtures, compression, amplitude, accélération, profondeur des replis et chronologie des changements entre unités. Compare la forme normalisée au niveau du prix et à la volatilité passée. Comme 16 000 est fixe, mesure à part l’information portée par la distance relative à franchir, par exemple 16 000 divisé par le prix disponible, et par la distance rapportée à la volatilité passée.
- Étiquette uniquement après observation du futur les familles de départ, de continuation ou d’échec. Toute catégorie utilisée pour une prédiction doit être produite à partir d’informations disponibles à l’instant considéré. Ne décide pas à l’avance que les données contiennent forcément telle ou telle figure.

| Approche | Travail concret et preuve demandée |
|---|---|
| Références | Fréquence antérieure par sens, modèle de niveau et volatilité sans motif, règle structurelle V3 compatible avec la quarantaine, K-means du pilote. |
| Matrix Profile | Recherche de sous-séquences récurrentes par longueur, zone d’exclusion temporelle et comparaison exacte sur petit lot. En évaluation, requête contre une bibliothèque uniquement antérieure. Aucun voisin futur ni fragment de la même trajectoire. |
| HDBSCAN | Apprends les groupes sur la découverte seule. Garde le bruit, mesure stabilité et couverture, documente l’affectation hors échantillon et autorise « inconnu ». Ne réajuste pas les groupes sur la période de test. |
| DTW | Compare la distance temporelle contrainte à la distance euclidienne sur les mêmes préfixes. Fige la largeur de bande. Compare les voisins accélérés à une référence exacte. |
| Shapelets | Apprends les sous-séquences discriminantes dans le passé, avec contre-exemples proches et contrôle des recherches multiples. Localise le segment reconnu et la date à laquelle il devient visible. |
| Autoencodeur et TS2Vec | Entraîne les représentations sur les seules périodes de découverte permises. Compare les groupes obtenus aux descripteurs simples. Vérifie la dépendance temporelle des augmentations et des convolutions. |
| Siamois, triplets et apprentissage contrastif | Utilise des paires de périodes distinctes et des négatifs difficiles, en particulier les formes visuellement proches suivies d’issues opposées. Compare aux voisins exacts avec les mêmes dates et budgets. |
| Fusion multi-unités | Mesure l’apport d’une branche à la fois en gardant le même calendrier. Compare aux versions à une unité et publie les groupes sans effectif suffisant. |

Pour chaque méthode pertinente, livre un module fonctionnel ou la réutilisation testée d’un module existant, une mesure de couverture et une comparaison. Ne déclare pas un algorithme évalué parce qu’une classe existe. Si une dépendance manque, cherche une implémentation locale ou construis une référence fidèle. Documente toute approximation et distingue clairement les tâches impossibles. Garde les résultats négatifs.

## 5. Protocole de validation à figer avant calcul

**Pilote fourni.** Si `V4_VOL25/pilote.py` ou un exemplaire voisin existe, lis son README, vérifie ses 17 tests et rejoue sa démonstration séparément. Ses données artificielles ne doivent entrer dans aucun calcul historique. Le pilote est une référence limitée à M5, H1 et H4, avec 20 bougies, K-means à huit groupes et deux étiquettes directionnelles. `motifs.py` apporte des briques de contrôle indépendantes. Les intégrer et les étendre est une tâche de la campagne. En l’absence du kit, réalise les mêmes contrôles dans le projet.

1. **Découpage de référence.** Découverte sur les données disponibles de 2020 et 2021, calibration indépendante en 2022, évaluation chronologique sur 2023 et 2024 hors quarantaine. Utilise des plis temporels internes à la découverte pour régler les paramètres. Les fenêtres de passé, de confirmation et de suivi ne doivent pas déborder sur une autre partition dans la référence. Purge les trajectoires partagées et trace les dates limites. Les années déjà explorées restent du développement rétrospectif. Prépare un protocole prospectif distinct sans ouvrir de nouvelle période.
2. **Référence reproductible.** Pour chaque H4, prends 20 bougies de M5, H1 et H4. Dans chaque unité, divise le corps signé, la mèche haute et la mèche basse par l’amplitude moyenne du préfixe bornée à un centième. Ajoute la trajectoire des clôtures depuis la première ouverture divisée par cette échelle et par la racine de 20. Standardise les colonnes sur la découverte seule. K-means avec 8 centres, 10 initialisations, graine 42. Pour chaque sens, estime sur la calibration la fréquence par famille lissée par 30 observations fictives à la fréquence globale de calibration. Une famille sans calibration utilise la fréquence globale et porte un avertissement. Ce nombre de groupes est un témoin technique, jamais un nombre imposé aux autres méthodes.
3. **Question principale.** Une famille apporte-t-elle de l’information au-delà du niveau du cours et de la volatilité ? Fige avant le test un modèle simple de contexte par sens utilisant le rapport 16 000/prix, la volatilité réalisée passée sur 24 h et 7 jours et la tendance passée sur 24 h. Compare à ce même modèle augmenté des appartenances aux familles du pilote. Même régression logistique régularisée, même préparation, même calibration sur le passé, mêmes dates. Prévois des prédictions chronologiques internes pour éviter de réutiliser des scores ajustés sur leur propre cible. Si le protocole exige de nouveaux jours d’historique, augmente la purge pour les deux modèles. Justifie les replis vers la fréquence de base.
4. **Critère principal.** Pour chaque date et sens, différence des erreurs quadratiques de probabilité entre modèle augmenté et contexte seul. Une différence négative favorise les motifs. Moyenne à poids égal des deux sens sur les mêmes instants, puis agrégation quotidienne commune et intervalle à 95 % par blocs calendaires appariés. Documente aussi les résultats par sens, année, modèle et fréquence de base. Distingue ce contraste du simple Brier contre fréquence affiché par le pilote.
5. **Recherche complémentaire.** Traite toutes les autres familles, longueurs, seuils internes, unités, variantes et horizons comme exploratoires. Fixe les budgets, la famille de tests et la correction de Holm avant lecture des résultats. Si une meilleure méthode est sélectionnée, fais-le uniquement sur les plis internes, puis réévalue la procédure entière sur la période ultérieure. Aucune sélection par la meilleure courbe de test.
6. **Dépendance.** Les 10 027 instants H4 ne sont pas 10 027 événements indépendants. Rapporte les fenêtres, les alertes et les périodes disjointes séparément. Déduplique les alertes voisines d’une même famille et les occurrences d’une même impulsion selon une règle gelée. Pour les incertitudes, utilise les mêmes tirages temporels pour les méthodes appariées. Prévois 56 jours et des sensibilités à 28 et 84 jours, sans bloc franchissant une zone interdite. Publie le nombre de blocs distincts et l’indétermination quand il manque de la puissance.
7. **Contre-exemples.** Pour chaque famille, compare toutes les occurrences sur dates ultérieures à des situations sans le motif appariées sur le passé, la direction étudiée, le régime de prix et la volatilité. Affiche les cas sans appariement. Publie taux de succès, écart à la base comparable, calibration, couverture, précision-rappel, faux signaux par semaine et délai de détection. Ne compte pas deux sens d’un même mouvement comme deux preuves indépendantes.
8. **Contrôles négatifs et positifs.** Série artificielle sans pouvoir prédictif, motif injecté, permutation par blocs, décalage des signaux, fuite d’une barre volontairement injectée, troncature et remplacement du futur, exclusion des groupes apparentés, stabilité CPU/GPU et comparaison au scanner séquentiel. Les données artificielles servent aux contrôles, jamais à mesurer les performances historiques.
9. **Vérification spécifique à la V3.** Produis les résultats sur la grille complète puis séparément aux instants où la règle V3 compatible ne donne aucun signal, où un motif est refusé par un filtre et où une entrée est acceptée. Examine en particulier les mouvements manqués au départ mais accessibles plus tard. Si une prédiction V3 comporte une dépendance interdite, reconstruis sa référence ou marque la comparaison non vérifiable. N’autorise pas une absence de panier à supprimer une première entrée possible.
10. **Décision de suite.** Si le modèle ne bat pas les références de façon robuste, livre précisément ce résultat et l’atlas, sans lancer d’optimisation de portefeuille. Si une piste subsiste, donne une seule hypothèse vérifiable, les contre-exemples et une simulation de sensibilité à coûts documentés. Aucun passage automatique au réel. L’absence de données Bid/Ask limite toute interprétation monétaire.

## 6. Atlas interactif destiné à Franck

Crée un rapport HTML en français, chargé entièrement en local. Réutilise les composants V2.2 et V3 sans modifier les originaux. Fournis les vues suivantes.

- **Couverture.** Par année et sens, montre les mouvements historiques supérieurs à 16 000, les fenêtres analysées, les trous, les exclusions, les cas accessibles depuis une décision, les mouvements captés tôt, tardivement ou jamais. Affiche les dénominateurs et les chevauchements.
- **Familles.** Une vignette par motif, un exemple représentatif choisi dans la découverte et son heure de disponibilité, les branches utiles, le nombre de cas ultérieurs, les épisodes distincts, le taux observé, son témoin, son intervalle et les périodes d’échec. Garde visibles les familles inconnues, instables et négatives. Sépare classement exploratoire et résultat gelé.
- **Deux passés semblables, deux suites différentes.** Compare deux préfixes de la même famille à la même échelle relative. Révèle séparément la suite gagnante et l’échec proche quand ils existent. Affiche le seuil de 16 000 depuis la référence accessible et la barrière de 8 000 en option. Montre également les cas ayant dépassé 16 000 après une invalidation.
- **Décisions que la V3 aurait écartées.** Explique la présence du motif découvert, le signal V3, les motifs de refus, l’instant réellement disponible et l’amplitude restante. Permets de distinguer une ouverture tardive d’un renforcement. La recherche principale ne doit pas contenir les vidéos.
- **Rejeu à futur masqué.** Synchronise H4, les unités inférieures et les unités de contexte. Autorise zoom, défilement, pause, pas suivant et révélation. Le mode en aveugle doit utiliser des sélections indépendantes du résultat et une échelle construite sur le passé. Ne divulgue pas l’issue par les titres, le tri, les marqueurs, les statistiques, les noms de fichiers ou les données futures du cas préchargées. Un exemple pédagogique choisi pour son résultat doit être étiqueté comme tel.
- **Preuves.** Relie chaque chiffre aux identifiants, dates, fonction exécutée, paramètres et fichiers. Ajoute un carnet local avec état de révélation et export JSON/CSV. Un commentaire manuel ne doit pas réentraîner un modèle. Teste hors ligne bureau et mobile avec un navigateur local, la navigation clavier, les cas vides et les erreurs de chargement.

## 7. Équipe, calcul et reprise

Mobilise six véritables sous-agents si disponibles, par vagues si nécessaire. L’agent principal coordonne les interfaces et l’intégration. Si la délégation est indisponible, réalise les six lots et signale les limites d’indépendance. Chaque lot conserve ses preuves et sa revue croisée.

| Lot | Responsabilité | Relecteur |
|---|---|---|
| 1 | Sources, temps, quarantaine, unités, empreintes | 6 |
| 2 | Catalogue, premier passage, regroupement des épisodes et censure | 1 |
| 3 | Matrix Profile, HDBSCAN, DTW, shapelets et motifs simples | 5 |
| 4 | Autoencodeurs, TS2Vec, apprentissage siamois et contrastif, fusion | 3 |
| 5 | Validation, témoins, incertitude et reproduction indépendante | 2 |
| 6 | Multiprocessing, GPU, reprise, atelier visuel et recette | 4 |

- Respecte l’ordonnanceur, les quotas CPU, la RAM, le stockage et les NVIDIA L40S allouées. Prévois une tâche indépendante par GPU parmi les quatre cartes si disponibles et utiles. Compare débit, mémoire et décisions en FP32 et précision mixte à la référence. La V3 a constaté 377 divergences BF16 sur 17 324 décisions comparées. Vérifie les frontières en précision de référence avant publication.
- Utilise multiprocessing CPU avec `spawn`, files bornées, limite de threads BLAS, lecture par colonnes, caches versionnés, tableaux mappés et séquences par lots. Pour les millions de M1, évite une matrice dense de toutes les paires. Privilégie recherche par blocs, index puis vérification exacte, mesure du rappel et contrôle des frontières. N’accélère jamais en excluant silencieusement les contre-exemples.
- Avant une campagne longue, mesure un sous-ensemble, estime durée et mémoire, puis fixe les lots adaptés au quota. Exécute les phases indépendantes et note les tâches incomplètes. Préserve des journaux, identifiants d’ordonnanceur, états aléatoires et points de reprise atomiques. Empêche les lancements en double. Teste une interruption sur le pilote et compare les sorties à une exécution continue. La reprise ne doit pas dépendre de la session SSH lorsque l’infrastructure locale le permet.

## 8. Livrables et conditions de fin

Prévois une CLI et un lanceur local V4 avec diagnostic, préparation, pilote, découverte, calibration, évaluation, atlas, vérification, état et reprise. Vérifie effectivement les commandes. Ne donne pas une commande comme validée sans l’avoir exécutée.

| Chemin proposé | Contenu |
|---|---|
| `docs/v4_motifs/PROTOCOLE.md` | Hypothèses, budgets, périodes, contrastes, exclusions et définitions figées avant exécution |
| `docs/v4_motifs/COUVERTURE.csv` | Exigence, auteur, relecteur, implémentation, test, résultat et limite |
| `artifacts/v4_motifs/` | Manifestes, provenance des modèles, exclusions, comptes, états, empreintes et journaux |
| `reports/v4_motifs/index.html` | Atlas complet, contre-exemples, rejeu et visite guidée |
| `reports/v4_motifs/familles.csv` | Toutes les familles, y compris les résultats défavorables |
| `reports/v4_motifs/occurrences.parquet` | Dates, préfixes, identifiants, décisions gelées, liens aux issues et contre-exemples |
| `reports/v4_motifs/hors_signal_v3.csv` | Couverture des cas ignorés par la règle structurelle et motifs de refus |
| `reports/v4_motifs/validation.csv` | Fréquences, comparaisons appariées, calibration, intervalles et multiplicité |
| `reports/v4_motifs/AUDIT.md` | Étanchéité temporelle, tests négatifs et positifs, parité, masquage, limites |
| `docs/v4_motifs/REPRISE.md` | Commandes exactes exécutées, environnement, ressources, ouverture et reprise |
| `reports/v4_motifs/RETOUR_CHAT.md` | Résumé autonome avec chiffres, incertitudes et références locales, sans données personnelles ni jetons |

Le dernier fichier doit répondre en français aux six questions suivantes.

1. Combien de mouvements distincts restent après exclusion des vidéos et des chevauchements ? Quelle part est accessible avant et après les délais de confirmation ?
2. Quelles familles ressortent réellement des données ? Combien de fois échouent-elles dans des contextes similaires ?
3. Les motifs améliorent-ils la prévision par rapport au prix et à la volatilité seuls, en hausse comme en baisse ?
4. Quelles occasions la V3 manquait-elle et quels faux signaux supplémentaires apparaissent en levant son filtre ?
5. Dans quelle mesure les résultats changent-ils si le mouvement adverse de 8 000 est pris en compte ou si le délai change ?
6. Reste-t-il une hypothèse suffisamment précise pour un futur test indépendant ? En cas d’incertitude, dis-le clairement.

Termine par les chemins réels des rapports, l’état des calculs, les tests effectués, ce qui reste non vérifié et la commande de reprise testée. Ne transmets aucun fichier à l’extérieur.

---

## Message à envoyer une seule fois à Codex

Le fichier suffit seul. Si le kit est présent dans le projet, réutilise-le comme référence et garde ses données de démonstration isolées.

```text
Lis intégralement PROMPT_CODEX_V4_16000.md dans le projet ouvert sur mon
cluster, puis implémente, teste et exécute la campagne locale V4 de découverte.
J’active research-v4-motifs pour les entraînements V4 isolés après le pilote.

Étudie les hausses et les baisses strictement supérieures à 16 000, y compris
là où la V3 ne donnait aucun signal. Écarte les vidéos et les fenêtres qui
les recouvrent. Compare chaque motif à ses contre-exemples sur les périodes
ultérieures. Aucun réglage sur les résultats d’évaluation.

Mobilise six sous-agents avec revues croisées, le multiprocessing CPU et
les quatre L40S dans l’allocation disponible. Réutilise les acquis V1 à V3
sans les modifier. Aucun Git, GitHub, accès externe, ordre ou synchronisation.
Garde 2025 et les années suivantes fermées.

Livre l’atlas interactif, les tests, les mesures y compris négatives,
RETOUR_CHAT.md et une commande de reprise vérifiée. Commence maintenant.
```
