# Volatility 25 (1s) — Cahier des charges unifié pour Codex

**V2 et V2.1 · Impulsions de plus de 16 000 points · Projet local sur le cluster**

Ce fichier réunit les deux cahiers des charges dans leur intégralité. Il suffit pour transmettre les consignes à Codex. Le kit Python `V25_LAB_16000`, les données et le projet V1 restent des ressources locales distinctes.

## Mode d’emploi

1. Lire les [spécifications V2](#specifications-v2) et les [compléments V2.1](#complements-v2-1) jusqu’au bout avant d’exécuter les consignes de démarrage.
2. Réunir les exigences dans une seule matrice de couverture. Les deux répartitions des rôles décrivent les responsabilités d’une même équipe de six spécialistes. Relier chaque exigence à un responsable, une revue, un test et un résultat ou une limite documentée.
3. Mener une seule campagne intégrée. Conserver les paramètres et les variantes détaillés de la V2, puis intégrer les méthodes et les contrôles de la V2.1. Évaluer les exigences communes une seule fois lorsque les configurations et les données sont identiques.
4. Commencer par l’audit local et le rapport de faisabilité. Distinguer les mouvements visibles après coup, l’amplitude encore disponible après l’entrée et le résultat net réellement simulé.

Le [message de lancement](#lancement-codex) figure aussi à la fin du document pour faciliter sa copie dans l’IDE.

---

<a id="specifications-v2"></a>

# Codex V2 — Étudier les mouvements de plus de 16 000 points dans le projet ouvert

**Travaille exclusivement dans le dossier du projet déjà ouvert dans mon IDE.** Si la fenêtre est connectée au cluster par SSH, le dossier actif de cette session est ton espace de travail. Reprends directement son code, ses données, ses poids, ses configurations et ses résultats pour le Volatility 25 (1s) Index.

### Périmètre impératif pour toute l’équipe

- Utilise le terminal intégré pour vérifier le chemin courant et repère la racine du projet ouvert à partir des fichiers locaux, notamment le dossier source, les configurations, les rapports et les données Parquet. Appuie-toi sur l’état actuel des fichiers, y compris mes modifications en cours. Si l’IDE contient plusieurs dossiers, cible celui du projet Volatility 25.
- Aucun accès à GitHub, en lecture ou en écriture. N’utilise ni connecteur GitHub, ni navigateur pour consulter le dépôt, ni API distante, ni commande Git. Aucun clonage, téléchargement de copie du projet, changement de branche, commit, synchronisation ou publication. Ne modifie pas le dossier .git.
- Effectue les modifications directement dans les fichiers locaux concernés, en préservant le travail en cours. Utilise l’environnement Python du projet et les ressources allouées à la session. Enregistre les sorties V2 dans cet espace de travail. Si une ressource manque, cherche-la dans le projet ouvert et poursuis les étapes réalisables localement.
- Transmets ces consignes à tous les sous-agents et applique-les aussi aux scripts de lancement et de reprise. Elles priment sur toute instruction antérieure de récupération ou de publication du projet.

Je demande une implémentation effective, approfondie, testée et mesurée sur l’historique local. Coordonne une équipe de sous-agents spécialisés, délègue les lots indépendants en parallèle et intègre leurs modifications. Poursuis après le plan jusqu’aux résultats disponibles.

## 1. Objectif utilisateur

Je cherche les mouvements haussiers et baissiers dont l’amplitude dépasse **strictement 16 000 points**. Retrouve-les automatiquement, découvre les configurations de bougies qui les précèdent sur plusieurs unités de temps et teste si elles permettent d’entrer assez tôt, de traverser une correction et de sortir quand la tendance s’épuise. Le système doit aussi pouvoir s’abstenir.

La question décisive est la suivante. **Lorsque le système peut effectivement entrer, reste-t-il plus de 16 000 points de déplacement favorable avant invalidation et dans le délai prévu ?** Mesure également ce que la politique de sortie arrive à conserver après les coûts. Un franchissement de 16 000 ne déclenche aucune clôture obligatoire. Une position peut accompagner un mouvement plus ample.

### Exemples fonctionnels du graphique H4 annoté de 1 à 22

| Passage | Comportement à étudier en rejeu, futur masqué |
|---|---|
| 1 → 2 | Rechercher les précurseurs du creux, comparer une entrée précoce et une confirmation puis mesurer la hausse restante. |
| 2 → 3 → 4 | Distinguer clôturer un achat, rester à l’écart et ouvrir une vente. Une sortie au sommet ne justifie pas automatiquement une inversion. Tester l’utilité du contexte formé par les deux sommets. |
| 4 → 5 | Comparer les confirmations après la première, deuxième et troisième bougie rouge H4 clôturée, puis les confirmations plus rapides en M1 à M30. Mesurer le retard et l’amplitude sacrifiée. Appliquer le cas symétrique aux achats. |
| 18 → 19 → 20 → 21 → 22 | Conserver la tendance principale et ses sous-mouvements dans le catalogue. Comparer maintien, sortie et éventuelle réentrée lors de la correction 19 → 20. Quantifier la part de la hausse conservée et le recul subi. |

Ces exemples précisent l’intention. Recherche les dates et les prix uniquement si une correspondance fiable existe et si la période est admissible. L’image peut manquer dans le dossier ouvert. Dans ce cas, utilise des trajectoires de test illustrant les quatre situations et poursuis sur l’historique. Marque les exemples déjà examinés comme exploratoires. Aucun point numéroté, sommet futur ou extrême idéal ne sert de signal en direct.

## 2. Reprise du projet local et organisation

Lis les instructions locales du projet, le cahier V1, le README, les documents d’état, de couverture, de protocole, d’événements et de modèles ainsi que la synthèse annuelle. Vérifie le code courant sous `src/vol25/`, notamment `data.py`, `preparation.py`, `events.py`, `rules.py`, `supervised.py`, `validation.py`, `sim.py` et `scripts/annuel.py`. Réutilise les composants corrects. Préserve les modifications locales, les Parquet, les modèles et les résultats V1. Écris les nouveaux résultats sous des chemins V2 distincts. Vérifie les dépendances des manifestes et enregistre localement les empreintes des fichiers V1 concernés avant modification. Les anciennes campagnes restent des références de contexte. Recalcule les comparaisons sur la cible V2 et les mêmes dates.

Répartis le travail entre six spécialistes. Chacun livre code, configuration, tests, mesures et revue croisée.

1. Données, unités de cotation, horodatage et séquences natives.
2. Segmentation hiérarchique, événements, étiquettes et tests de référence.
3. Découverte des motifs, apprentissage contrastif et prévision.
4. Exécution, gestion des positions, coûts et rejeu.
5. Statistiques, calibration, contrôles négatifs et audit indépendant des fuites.
6. Multiprocessing, GPU, reprise des calculs, intégration et reproductibilité.

Délègue réellement par vagues si nécessaire. Consigne les affectations, les fichiers modifiés, les validations et les limitations de l’environnement. Centralise les contrats de données et la réservation des GPU. Commence immédiatement par l’audit, puis exécute une chaîne verticale complète sur un échantillon avant d’élargir la recherche. Chaque lot doit aboutir à une preuve vérifiable. Conserve une matrice de couverture V2 et un état de reprise distincts de la livraison V1.

## 3. Fixer le sens exact du seuil

Le terme « gap » désigne ici une **amplitude directionnelle entre deux niveaux de prix**. Compte les mouvements continus, y compris ceux qui s’étendent sur de nombreuses bougies.

- Paramètres initiaux proposés, configurables et enregistrés avant les comparaisons — `threshold = 16000`, `operator = ">"`, `unit = "price_units"`. Interprétation de travail d’après l’axe du graphique, soit 16 000 unités de prix affiché. Permets également `unit = "mt5_points"`.
- Cherche les métadonnées du symbole exact, notamment `digits`, `point` et `trade_tick_size`. Documente la provenance. En mode points MT5, calcule le seuil en prix par `16000 × point`. Respecte le pas de cotation séparément. Vérifie les spécifications du symbole à partir des métadonnées locales disponibles. Si les spécifications sont absentes, garde le mode prix clairement indiqué comme provisoire et bloque uniquement les conversions impossibles à vérifier.
- Fais les comparaisons à précision décimale maîtrisée ou en entiers de cotation. Vérifie les deux sens à un pas en dessous, exactement au seuil et un pas au-dessus. Une amplitude de 16 000 exactement échoue. Affiche les prix de départ et d’arrivée, l’écart en prix, en points MT5 si vérifiés, en pourcentage et en ATR.
- Test obligatoire en unités de prix. Un creux à 900 000 et un sommet à 920 000 donnent 20 000. Une entrée à 905 000 laisse 15 000 au maximum. Inscris ce cas dans le catalogue des grandes hausses et classe l’entrée comme trop tardive pour la cible. Reproduis le miroir baissier et le cas d’une entrée à 904 000 qui laisse exactement 16 000.

## 4. Construire le catalogue et les exemples d’apprentissage

### A. Amplitude historique et structure des tendances

Implémente une segmentation bidirectionnelle par changements de direction avec plusieurs niveaux de retournement. Comme première expérience, compare des reculs de 4 000, 8 000 et 16 000 unités du mode sélectionné et un contrôle adapté à la volatilité passée. Fixe les paramètres par niveau avant comparaison. Le filtre d’amplitude reste strictement supérieur à 16 000. Le catalogue rétrospectif couvre aussi les mouvements longs. Définis les extrêmes de référence sur les plus hauts et plus bas des M1, précise le traitement des ambiguïtés et compare à une segmentation sur clôtures. Signale les mouvements touchés par des interruptions de cotation.

Enregistre au minimum l’identifiant de mouvement, le parent éventuel, le sens, le temps et le prix des extrêmes, le temps de confirmation réellement observable, le premier franchissement, la durée, la vitesse, l’efficacité du trajet et le recul maximal. Garde les sous-mouvements et documente les chevauchements. Gère les pics égaux, les trous et les extrêmes encore non confirmés. Produis un décompte par sens, année, horizon et niveau, en explicitant les doublons entre niveaux.

### B. Amplitude disponible depuis une décision réelle

Génère les candidats à chaque clôture M1 admissible, y compris les périodes calmes, les fausses cassures et les retournements avortés. Stocke à part les informations disponibles, les résultats futurs et les transactions. Suis les heures de disponibilité, de décision, d’exécution et de résolution. Une confirmation historique devient utilisable à sa date de confirmation.

Définis pour chaque direction `d = +1` ou `−1`, chaque instant et chaque horizon l’excursion favorable `d × (prix_de_sortie_possible − prix_entrée)`. L’entrée utilise le premier prix réalisable selon la latence déclarée. Garde la convention stricte V1 comme référence. Avec des ticks, simule achat à l’Ask et revente au Bid, vente au Bid et rachat à l’Ask. Avec les seules M1, indique les hypothèses et l’incertitude sur les prix.

- Cible principale proposée pour démarrer — dépasser 16 000 dans les 14 jours après entrée, avant une excursion adverse d’au moins 8 000 depuis l’entrée. Mesure les deux seuils dans la même unité et déclenche le chronomètre au prix d’entrée. Les 14 jours représentent 84 bougies H4. Les 8 000 sont un paramètre expérimental d’invalidation. Ils restent distincts du recul depuis le meilleur prix atteint et du seuil de segmentation des pivots. Gèle ces choix avant les évaluations.
- Sensibilités secondaires — 4 h, 12 h, 24 h, 72 h, 7 jours et 28 jours. Évalue aussi une variante sans invalidation sur horizon fixe et une variante avec recul maximal depuis l’extrême courant. Rapporte séparément les mouvements qui n’atteignent le seuil qu’après le délai principal.
- Stocke le premier franchissement strict, la première invalidation, la fin d’observation, MFE, MAE, recul depuis l’extrême courant et délai de résolution. Distingue succès, invalidation, expiration, ambiguïté et censure. Si une barre M1 contient les deux franchissements et que l’ordre est inconnu, calcule les bornes optimiste et pessimiste. Une trajectoire incomplète ne devient pas automatiquement un échec.
- Évalue chaque sens séparément. Pour une décision de portefeuille, traite les conflits selon une règle fixée à l’avance. Évite de compter des milliers de minutes positives d’une même tendance comme autant d’événements indépendants. Regroupe les épisodes et pondère leur contribution à l’apprentissage. Mesure aussi le rappel par mouvement unique.
- Calcule séparément les gains réellement conservés à la sortie, bruts et nets. Rapporte le taux de franchissement de 16 000, le taux de gains réalisés supérieurs à 16 000 et la rentabilité nette de toutes les décisions, pertes comprises. Les frais interviennent une seule fois.

### C. Premier résultat exigé avant toute campagne lourde

Produis immédiatement un rapport de faisabilité sur les années de développement. Indique le nombre de grandes impulsions distinctes, les proportions hausse/baisse, les durées médianes et quantiles, les délais jusqu’au seuil et l’amplitude qui reste après différents retards d’entrée. Pour chaque délai de 1, 5, 15, 30 et 60 minutes puis 1, 2 et 3 bougies H4, indique combien d’occasions historiques restent au-dessus du seuil. Pour ce diagnostic, mesure le potentiel jusqu’à l’extrême du mouvement initial. Compte une entrée postérieure à cet extrême comme occasion manquée. Affiche le dénominateur et les cas non observables. Marque ces statistiques calculées à partir de pivots connus après coup comme descriptives.

Montre les effectifs indépendants par pli et l’incertitude statistique. Si les événements sont rares, poursuis les diagnostics et les références sur les données admissibles, adapte la taille des modèles et indique la précision atteignable. Garde le seuil de 16 000 fixé par l’utilisateur.

## 5. Reconstruire les vrais historiques multi-timeframes

Remplace dans le parcours V2 la fenêtre commune de 32 instants M1 par des historiques de bougies distinctes propres à chaque échelle. Conserve le parcours V1 comme témoin avec la même cible V2 pour isoler l’effet du changement de représentation. À une décision donnée, expose pour chaque branche un historique clôturé, un masque de disponibilité, l’âge et, dans une variante distincte, l’état partiel reconstruit avec les seules données déjà reçues.

| Branche | Nombre initial de bougies natives |
|---|---:|
| S1, si les ticks horodatés sont disponibles | 900 |
| M1 | 512 |
| M2, M3, M4, M5, M6, M10, M12, M15, M20 et M30 | 256 par unité |
| H1, H2, H3 et H4 | 256 par unité |
| H6, H8 et H12 | 128 par unité |
| D1 | 64 |

Intègre aussi les unités hebdomadaires et mensuelles disponibles avec des longueurs compatibles avec l’historique. Mesure la couverture effective. Ne fabrique aucune seconde à partir des barres M1. Prévois l’ingestion locale des ticks si elle manque. Rends la valeur finale de chaque bougie disponible uniquement à compter de sa clôture. Pour une bougie H4 en formation à 10 h 17, utilise uniquement les cotations observables jusqu’à cet instant.

Teste la parité entre calcul historique et rejeu incrémental. Modifier toutes les observations postérieures à une décision doit laisser inchangés ses variables, ses voisins disponibles et son signal avec modèle gelé. Vérifie les frontières des unités et des partitions, les périodes manquantes et l’absence de répétition artificielle des bougies H1/H4.

## 6. Découvrir les motifs et apprendre à s’abstenir

1. Décris corps, mèches, positions relatives des sommets et creux confirmés, compressions, cassures, accélération, volatilité, taille et durée des corrections. Compare ces attributs à des séquences OHLC normalisées. Évalue explicitement l’ordre d’apparition des motifs entre petites et grandes unités.
2. Recherche automatiquement des familles de précurseurs par apprentissage contrastif, réseaux siamois, TS2Vec, voisins et clustering. Conserve les cas ressemblants qui échouent, les impulsions qui s’essoufflent entre 12 000 et 16 000, les retournements opposés et les moments ordinaires. Apprends représentations, prototypes et distances uniquement sur le passé du pli. Écarte les voisins provenant du même épisode.
3. Pour chaque famille, livre une fiche illustrée avec les bougies observables avant le signal, des exemples gagnants et perdants, les dates, le nombre d’épisodes distincts, la fréquence de base, le gain de précision hors entraînement, l’amplitude restante et leurs intervalles d’incertitude. Montre aussi les grandes tendances manquées. Vérifie si une famille se reproduit d’une période à l’autre.
4. Compare d’abord les fréquences historiques, les règles V1, une régression logistique et LightGBM. Évalue ensuite le LSTM, le TCN, le réseau siamois, le Transformer multi-branches avec attention croisée, PatchTST et Mamba. Réutilise les modules existants. Mesure la contribution de chaque unité, de la bougie en formation et de la longueur du contexte. Donne le même budget de comparaison aux variantes concurrentes.
5. Estime par direction les probabilités d’atteindre la cible avant invalidation, les quantiles d’amplitude restante, la durée et le risque de correction. Compare seuil commun et calibration séparée par sens sur des dates dédiées. Contrôle la surconfiance observée en V1, la part d’alertes par sens et la dérive temporelle sans imposer une répartition artificielle de 50/50. Un score de voisinage doit être calibré avant toute interprétation probabiliste.
6. Lorsque les données le permettent, compare apprentissage sur 3, 6, 12 et 24 mois et historique croissant. Utilise des courbes de convergence, un arrêt anticipé et plusieurs graines fixées d’avance. Compare mise à jour mensuelle, hebdomadaire et modèle figé. Chaque chiffre doit préciser la méthode, la période, les graines, les plis et le nombre d’événements distincts réellement évalués.

## 7. Entrer, accompagner, sortir

Implémente une décision séquentielle avec les états sans position, achat fictif et vente fictive. Au fil du temps, calcule de nouveau les probabilités de continuation, correction et retournement avec l’information reçue. Quand le seuil est franchi, mesure aussi l’intérêt de conserver la position au-delà de 16 000.

- Compare entrée immédiate réalisable, confirmation sur petite unité, confirmation H4, repli, attente et abstention. Utilise les premières bougies de confirmation détectables depuis une condition observable. Compter les bougies depuis un pivot connu seulement après coup relève du diagnostic.
- Compare sortie à objectif, suivi par stop mobile, retournement confirmé, sortie temporelle et maintien pendant une correction. Compte les sorties prématurées, les inversions inutiles, les réentrées, le retard, la part capturée du mouvement, le gain rendu depuis le meilleur prix et le drawdown. Fermer puis inverser exige deux décisions évaluées séparément.
- Utilise un moteur commun de coûts, d’entrée et de liquidation pour modèles et témoins. Compare signaux décalés, entrées aléatoires appariées en sens et exposition, et modèles simples. Rapporte les écarts d’exposition restants. Calcule le coût d’équilibre par transaction. Garde les résultats en unités de prix et ATR, avec toute hypothèse de coût clairement identifiée.
- Réévalue les composants RL et IRL existants sur les mêmes trajectoires avec prévisions hors entraînement et démonstrations causales. Compare-les à la meilleure politique simple selon la validation interne. Les entrées et sorties idéales servent uniquement de borne descriptive. Toutes les exécutions restent simulées, en local.

## 8. Validation et décisions scientifiques

Utilise les données admissibles jusqu’à fin 2024. Traite 2023 et 2024 comme périodes de développement déjà explorées. Conserve 2025 verrouillée et exclue des calculs V2, y compris pour résoudre les étiquettes de fin 2024. Documente les dates exclues. Prépare une évaluation prospective sur une période réellement inédite après gel du protocole et du modèle.

- Établis avant comparaison un protocole versionné avec seuil, unité, horizons, invalidations, règles de décision, coûts, références, périodes, nombre d’essais et critères. Recalcule la purge et les marges selon les dates réelles de résolution, la latence et le plus long horizon. L’ancienne marge de 241 minutes est insuffisante pour des cibles de plusieurs jours. Groupe les fenêtres d’un même mouvement, purge celles qui traversent la frontière et conserve la couverture des observations censurées.
- Effectue une validation chronologique imbriquée. Le réglage et la calibration utilisent strictement les blocs antérieurs. Rejoue toutes les décisions admissibles, sans filtrer selon les issues futures. Conserve les faux positifs et les périodes sans signal. Les indicateurs économiques incluent les pertes et les jours sans transaction.
- Mesure la précision par sens face à la fréquence naturelle, le rappel par événement unique, les fausses alertes par semaine, la PR-AUC, le Brier, la calibration, l’avance et le retard. Pour le portefeuille, rapporte le net par jour à exposition comparable, le net par opération, la fréquence, le drawdown, les coûts d’équilibre et le taux de mouvements capturés. Déduplique les alertes d’un même mouvement pour les mesures par épisode.
- Vérifie une marche aléatoire, un signal prédictif artificiel connu, une fuite volontaire détectable en test et des témoins par blocs. Dimensionne les blocs de rééchantillonnage selon les durées et la dépendance observées. Corrige les comparaisons multiples. Préserve les résultats négatifs et les cas indéterminés. Toute déclaration de rentabilité exige une confirmation indépendante et des coûts vérifiés.

## 9. Calcul, reprise et livraison

- Détecte l’allocation réelle de CPU, RAM et GPU, ainsi que Slurm s’il existe. Respecte les quotas et les GPU visibles. Utilise les quatre NVIDIA L40S si elles sont allouées. Lance de préférence des expériences indépendantes en parallèle, une par GPU. Mesure le débit avant de retenir un entraînement distribué. Compare BF16 et FP32 et vérifie les alertes proches des seuils sur CPU et GPU.
- Implémente le multiprocessing CPU avec `spawn`, tâches bornées, contrôle des threads internes, scans Parquet par colonnes, index temporels, cache versionné, tableaux mappés en mémoire et création des séquences par lots. Pour les horizons longs, compare une recherche optimisée du premier franchissement à un scanner exact sur de petits jeux. Préserve les états et les épisodes aux frontières des partitions.
- Si le cluster emploie Slurm, fournis un lancement par lot compatible avec son allocation. Utilise des checkpoints atomiques, journaux horodatés et identifiants de campagne. Rends la reprise indépendante de la connexion SSH et teste une interruption suivie d’une reprise sans doublon. Avant toute reprise, vérifie les calculs actifs et les empreintes des données et du code. Réutilise les poids et les points de reprise locaux lorsque leur compatibilité avec la V2 est vérifiée.
- Intègre à la CLI existante des commandes V2 documentées pour auditer, constituer le catalogue, préparer les données, entraîner, rejouer, évaluer, produire le rapport et reprendre. Exécute-les sur un profil réduit puis sur le profil de recherche dans le budget disponible. Fais vérifier la non-régression de la V1, l’invariance au futur, les deux sens, le seuil strict, les cas ambigus, les marges temporelles et la parité des calculs.
- Livre un catalogue illustré navigable, un rapport HTML local, une synthèse Markdown et les tableaux CSV/Parquet sous des chemins V2. Permets de masquer le futur, d’avancer bougie par bougie et d’afficher ensuite le pivot rétrospectif, la première alerte, l’entrée, le franchissement et la sortie. Affiche les coûts et les motifs d’abstention. Donne les commandes et les chemins vérifiés.

**Commence maintenant par l’inventaire, le contrôle de l’unité et le comptage des mouvements.** Communique dès qu’ils sont disponibles le nombre d’épisodes dépassant 16 000, l’amplitude restante selon le délai de confirmation et le nombre de cas réellement indépendants. Poursuis avec la découverte de motifs, les comparaisons, le rejeu et les revues. Termine par les résultats mesurés, les limites, les travaux encore ouverts et la commande de reprise exacte si nécessaire.

---

<a id="complements-v2-1"></a>

# Codex — V2.1 locale du Volatility 25 (1s) Index

## Mission à exécuter dans le projet ouvert

Travaille dans le dossier actif de mon IDE, y compris s’il s’agit d’un dossier distant ouvert par SSH sur mon cluster. Utilise les fichiers locaux, les données déjà présentes, l’environnement Python du projet et les ressources effectivement allouées. **Aucun accès à GitHub, en lecture ou écriture. Aucune commande Git.** Ne touche pas à `.git`, ne clone rien, ne publie rien. Préserve mes modifications en cours, les historiques, les modèles et les résultats V1. Ne passe aucun ordre réel et n’ouvre aucune connexion à un courtier.

Je demande une implémentation complète, des tests, une exécution et une revue des résultats. Poursuis au-delà du plan. Les consignes ci-dessous complètent les spécifications V2 présentes localement. Si une pièce manque, signale précisément son absence et poursuis tout ce qui est réalisable sans elle. Ne fabrique aucune mesure, démonstration humaine ni historique.

Repère le dossier extrait `V25_LAB_16000` et son README. Si seule l’archive locale est présente, vérifie ses chemins et extrais-la dans un dossier libre sans écraser mes fichiers. Si le kit est absent, implémente les contrats décrits ci-dessous sur la base des modules locaux et signale les tests de parité encore indisponibles. Le kit sert de référence CPU indépendante. Adapte ses interfaces à l’architecture du projet. Ne maintiens pas deux moteurs concurrents de décision ou de frais.

## Question prioritaire

À l’instant où la position devient exécutable, peut-on encore dépasser **strictement 16 000** dans le bon sens avant une invalidation et dans un délai défini ? Quelle fraction du mouvement conserve-t-on à la liquidation après tous les frais ? Examine aussi les impulsions ratées, les marchés ordinaires et les faux départs.

La V1 a rapporté qu’aucune des 156 combinaisons testées n’était bénéficiaire à la fois en 2023 et en 2024 après les coûts simulés. Vérifie les rapports disponibles. Conserve ces années comme développement déjà exploré. Ne présume aucun avantage V2. Maintiens **2025 verrouillée**. Filtre les dates admissibles avant toute agrégation, construction d’étiquette, apprentissage ou validation, y compris pour achever une trajectoire de décembre 2024. Ne déverrouille aucune nouvelle année sur la seule base de sa date. Prépare une évaluation prospective sur une période réellement inédite après gel du protocole.

## Équipe et responsabilités

Lance six sous-agents spécialisés si l’outil le permet, en plusieurs vagues si nécessaire. Transmets les contraintes locales à tous. En l’absence de délégation disponible, consigne cette limite et réalise les six lots avec une revue séparée. Pour chaque lot, indique auteur, relecteur, fichiers, tests, résultats et limites. Aucun lot ne doit être déclaré terminé sur la seule présence d’une classe ou d’un nom dans le registre.

| Lot | Responsabilité et preuve attendue |
|---|---|
| 1. Données et cotation | Audit des Parquet, fuseau, point MT5, pas de cotation, prix exécutables, contrôle des trous et des bougies natives |
| 2. Événements et statistiques | Catalogue multi-échelle, premier passage, incidence cumulée, incertitude et effectifs indépendants |
| 3. Représentations | Recherche exacte, siamois, apprentissage contrastif, TS2Vec, cas difficiles, vérification des voisins et attribution par unité |
| 4. Prévision | Références, modèles supervisés, risques conditionnels, calibration temporelle et abstention |
| 5. Décisions | Entrées, suivi, arrêt optimal, RL, IRL conditionnel, coût et rejeu de portefeuille |
| 6. Performance et audit | Multiprocessing et GPU, reprise, parité, tests de fuite et contre-expertise des conclusions |

Coordonne les interfaces. Fais relire le découpage temporel et le moteur d’exécution par un agent distinct de leur auteur. Relie chaque exigence des sources locales à une réalisation, une expérience et une preuve dans une matrice de couverture. Justifie les éléments non évaluables.

## 1. Inventaire et référence exécutable

Localise le répertoire Python, la CLI, les scripts annuels, les modèles, registres, rapports, artefacts et configurations. Vérifie les différences entre V1 et V2 avant de réutiliser des poids. Exécute, depuis le dossier extrait, les contrôles suivants en respectant l’allocation CPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m vol25_v21.demo --workers 2
python -m vol25_v21.demo --workers 2 --null
```

Un seul worker convient si nécessaire. Les deux simulations sont des contrôles techniques. Produis ensuite un petit pli réel par sens en respectant le schéma NPZ du README. Pour la campagne complète, utilise les tableaux du projet, des partitions et des lots bornés. Le petit pli permet de comparer les implémentations. N’exécute pas une recherche exhaustive répétée de plusieurs millions de lignes contre plusieurs millions d’autres sans évaluer le débit.

## 2. Événements, grille des prix et exécution

- Vérifie si les 16 000 correspondent aux unités affichées sur l’axe des cours ou aux points MT5. Lis les métadonnées locales et expose les deux conventions si elles sont disponibles. Distingue point MT5, pas négociable et précision de stockage. À défaut de confirmation, exécute l’hypothèse des unités de prix affichées en la signalant. Évite toute conversion monétaire non vérifiée.
- Utilise des prix entiers dans une grille exacte. Teste 15 999,99, 16 000 et 16 000,01 si la cotation le permet. Un déplacement de 900 000 à 920 000 couvre 20 000. Depuis une entrée à 905 000 il reste 15 000, depuis 904 000 il reste exactement 16 000. Les deux entrées manquent le seuil. Vérifie les miroirs à la baisse.
- Catalogue les impulsions haussières et baissières par changements de direction à plusieurs échelles. Stocke le pivot rétrospectif, sa confirmation disponible, la décision, l’entrée, les deux premiers contacts, la résolution, la fin d’observation et la sortie. Sépare le catalogue de la table causale des décisions.
- Génère chaque candidat à la clôture M1, y compris sans motif apparent. Reprends la convention stricte locale V1 pour le premier prix exécutable après la décision. Décris la latence. Utilise des extrêmes de liquidation Bid pour un achat entré à l’Ask et Ask pour une vente entrée au Bid si ces données existent. Avec OHLC seulement, explicite les approximations et les variantes de spread. Ne compte les coûts qu’une fois.
- Paramètres de départ à figer avant comparaison, sauf spécification locale documentée plus récente. Cible favorable strictement supérieure à 16 000, excursion adverse depuis l’entrée d’au moins 8 000, délai de 14 jours soit 20 160 M1 ou 84 H4. Le seuil adverse est un paramètre expérimental. Distingue-le du recul depuis le meilleur prix et des règles de sortie. Sensibilités séparées à 4 h, 12 h, 24 h, 72 h, 7 jours et 28 jours.
- Compare `first_passage` à un scanner simple sur échantillons et frontières. Un trou censure le suivi en l’absence de contact antérieur. Une barre touchant les deux niveaux sans ordre connu est ambiguë. Vérifie d’abord si un prix d’ouverture effectivement connu tranche l’ordre. Rapporte les scénarios favorable et défavorable, les censures et les expirations observées séparément. Respecte les entrées intrabarres.
- Livre d’abord les effectifs par sens, délai, année et épisode indépendant, les mouvements restant accessibles après 1, 2 ou 3 confirmations, l’excursion favorable maximale et l’excursion adverse. Ne compte pas mille décisions voisines du même événement comme mille observations indépendantes.

## 3. Apprendre à reconnaître le contexte et le délai

Utilise des bougies natives clôturées propres à chaque unité. Prévois M1, M2, M3, M4, M5, M6, M10, M12, M15, M20, M30, H1, H2, H3, H4, H6, H8, H12 et D1, et les unités supérieures disponibles. S1 seulement si des ticks fiables existent. Ne reconstruis pas des secondes depuis M1. Compare dans une branche distincte la bougie en formation reconstruite uniquement avec le passé observable. Mesure la valeur ajoutée par unité. Utilise les profondeurs V2 locales si elles existent. Un historique H4 doit contenir des H4 distinctes.

1. Établis la fréquence historique, les règles V1 sur la cible V2, une régression logistique, LightGBM et la recherche de voisins sur les descripteurs standardisés. Compare à budgets documentés. Garde l’abstention complète comme référence économique.
2. Réutilise les représentations disponibles et compare le siamois du kit, les réseaux temporels siamois, les triplets, l’apprentissage contrastif supervisé et TS2Vec. Oppose des motifs semblables suivis d’issues différentes. Inclus les trajectoires culminant entre 12 000 et 16 000, les corrections profondes et les retournements. Évite les paires du même épisode. N’utilise jamais l’amplitude future comme entrée du modèle.
3. Pour chaque alerte, conserve dates, distances, graphiques avant décision, issues et effectif des voisins distincts. Indexe exclusivement des données du passé du pli. Apprends les normalisations sur ce passé. Compare les résultats avec et sans les voisins appris. Calibre tout score sur une période antérieure distincte. Analyse les consultations sans voisins suffisants.
4. **Ajoute les risques concurrents.** Pour chaque sens et délai, estime l’incidence cumulée de la cible avant l’invalidation et celle de l’invalidation avant la cible. Vérifie la référence Aalen–Johansen de `risks.py` sur des épisodes distincts. Publie aussi la probabilité de rester sans contact et le nombre encore observé. Les bornes liées à l’ordre intrabarre ne sont pas des intervalles de confiance. Examine le mécanisme des censures et la sensibilité à leur exclusion.
5. Intègre et vérifie le modèle conditionnel de risques en temps discret de `hazard.py`, avec probabilité de cible, d’invalidation ou de survie par intervalle. Masque les intervalles non observés. Reconstruis les incidences cumulées par produit des survies précédentes. Vérifie monotonie, masse totale et calibration à chaque horizon. Compare-le aux incidences empiriques des voisins et à la classification binaire sur les mêmes dates.
6. Compare LSTM, TCN, Transformer multi-échelle, PatchTST et autres variantes déjà prévues par les sources. Évalue les quantiles d’amplitude restante, les durées et les risques de correction. Distingue les implémentations complètes, approximations et ablations. Aucun modèle n’obtient un avantage de sélection parce qu’il est plus complexe.

## 4. Décider quand entrer, conserver, sortir ou s’abstenir

Utilise le graphique annoté comme cahier de tests qualitatifs. Ne déduis aucune date ou amplitude exacte sans les cotations correspondantes.

| Situation | Expérience |
|---|---|
| 1 vers 2 | Première alerte réellement observable, prix exécutable, amplitude restante et résultat net |
| 2 vers 3 | Clôturer et rester sans position est possible. Une vente requiert son propre signal |
| 4 vers 5 | Comparer l’entrée après chacune des trois premières bougies rouges confirmées depuis un déclencheur observable |
| 18 vers 22 | Quantifier les sorties prématurées pendant 19 vers 20, la perte maximale et le gain rendu au sommet |

Isole d’abord les sorties sur **les mêmes entrées** et les mêmes coûts. Compare liquidation à échéance, objectif fixe, stop suiveur, retournement confirmé et `ExitPolicy` du kit. Mesure l’apport de conserver après 16 000. En cas de latence, n’insère jamais un futur prix de remplissage dans l’état de décision. Si le gain immédiatement disponible n’est qu’une estimation, adapte l’arrêt optimal en séparant estimation observable et récompense réalisée au remplissage. Évalue ensuite la sélection d’entrée, la gestion séquentielle et le portefeuille complet dans des expériences séparées.

**RL.** Reprends les implémentations locales pertinentes, y compris DQN et PPO si disponibles, et compare les politiques aux décisions simples et à la régression de continuation. Les scores utilisés en entrée proviennent de prédictions chronologiques hors entraînement. Définis les actions réalisables selon la position. Vérifie que les récompenses incrémentales et les coûts se réconcilient avec le grand livre. Mesure les politiques qui ne font rien, les décisions identiques entre modèles et les inversions inutiles. Mesure le risque et l’exposition séparément.

**IRL.** Vérifie si des démonstrations prises sans futur visible existent. Les sommets numérotés après coup ne suffisent pas. Implémente une collecte locale en mode rejeu masqué si nécessaire. Horodate les états disponibles et les décisions, y compris les abstentions, erreurs et sorties prématurées. Le module du kit traite uniquement les actions conserver et sortir après entrée. Estime la transition sur le passé, contrôle la provenance, la convergence, la sensibilité aux hypothèses et la stabilité de la récompense. Compare à l’imitation directe et à l’arrêt optimal. Si seules des trajectoires artificielles sont disponibles, exécute les tests de récupération sur simulation et marque l’étude IRL réelle comme non évaluable. Ne transforme aucune règle rétrospective en expertise humaine.

## 5. Validation, calcul et livraison

- Établis des plis chronologiques imbriqués. Purge les fenêtres de labellisation, les chevauchements d’épisodes et les délais d’exécution. Gèle les hyperparamètres et la calibration avant le test de chaque pli. Empêche les identifiants rétrospectifs du test d’influencer une décision. Modifie le futur en test de non-régression et vérifie variables, voisins, prédictions et ordres simulés passés.
- Publie le score de Brier, la calibration, la précision-rappel, le rappel par impulsion indépendante, les faux positifs par semaine, les délais et la couverture, par sens. Pour les coûts, publie le gain net par jour avec jours inactifs, le gain net par opération, l’exposition, le drawdown, les coûts d’équilibre, le résultat des sorties et le taux de gains effectivement supérieurs à 16 000. Mesure les écarts aux références sur les mêmes observations, avec intervalles par blocs temporels adaptés et correction des comparaisons multiples. Sépare forme reconnue, capacité prédictive et avantage économique.
- Ajoute signaux décalés, règles aléatoires à exposition comparable, marche sans signal, signal injecté et fuite volontaire détectable. Une amélioration sur le passé exploré mérite une validation prospective. Aucune promesse de profit.
- Détecte Slurm, CPU, mémoire, stockage et GPU alloués. Utilise les quatre NVIDIA L40S si allouées, de préférence une tâche indépendante par GPU. Compare débit, VRAM et parité des décisions FP32/BF16. Limite les threads BLAS, utilise le multiprocessing CPU avec `spawn`, des lots bornés, le scan Parquet par colonnes, les caches versionnés et les tableaux mappés en mémoire. Pour la recherche, compare un index accéléré local à la référence exacte et vérifie le rappel des voisins et la stabilité des signaux. Préserve les frontières des fenêtres entre partitions.
- Rends la campagne indépendante de SSH si l’ordonnanceur local le permet. Fournis des journaux, empreintes, points de reprise atomiques et une reprise vérifiée sans doublons. Ne lance pas de seconde copie d’un calcul actif.
- Intègre les commandes à la CLI locale, exécute la suite de tests existante et les nouveaux contrôles, puis le petit pli et la campagne dans l’allocation disponible. Livre les résultats dans un répertoire V2.1 séparé, avec rapport HTML local, exemples gagnants et perdants, tableaux des comparaisons, version des configurations et commandes exactes de reproduction. Donne les tâches réellement exécutées, les résultats négatifs et les limites restantes.

**Commence maintenant par l’inventaire local, la vérification de l’unité et les effectifs indépendants.** Poursuis ensuite les expériences, la revue et l’intégration. Préserve une conclusion indéterminée lorsque les données ne permettent pas de trancher.

---

<a id="lancement-codex"></a>

## Message de lancement à copier dans Codex

Ce message sert à démarrer la campagne décrite ci-dessus. Sa présence dans le fichier ne demande aucune seconde exécution.

```text
Poursuis l’implémentation du projet Volatility 25 (1s) dans le dossier
actuellement ouvert dans mon IDE sur le cluster.

Lis intégralement PROMPT_CODEX_16000_UNIFIE.md avant de modifier le code.
Applique la V2 et la V2.1 ensemble dans une seule campagne. Si le kit
V25_LAB_16000 est présent, lis son README, vérifie son code et intègre
les composants utiles à l’architecture existante.

Travaille exclusivement dans ce dossier. Aucun accès à GitHub, aucune
commande Git, aucun clonage, commit ou synchronisation. Préserve mes
modifications, les Parquet et les résultats V1. Réutilise les composants
compatibles et enregistre les nouvelles sorties séparément.

Mobilise six sous-agents experts avec revue croisée. Utilise le
multiprocessing CPU et les quatre NVIDIA L40S si elles sont allouées.
Vérifie les calculs actifs et les points de reprise avant tout lancement.

Commence par vérifier l’unité des 16 000 points. Mesure ensuite combien
d’impulsions indépendantes offrent encore strictement plus de 16 000
points de hausse ou de baisse après une entrée réalisable. Communique
ces premiers résultats, puis poursuis sans attendre ma validation.

Teste la chaîne complète sur un petit échantillon historique, puis exécute
les campagnes prévues sur les données locales admissibles. Garde 2025
verrouillée. Toutes les transactions restent simulées.

Pour chaque exigence, livre le code, les tests, les résultats mesurés
et les limites éventuelles. Termine par la matrice de couverture, les
rapports et les commandes exactes de reproduction et de reprise.
```
