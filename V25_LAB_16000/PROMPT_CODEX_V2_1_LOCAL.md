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
