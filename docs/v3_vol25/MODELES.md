# Prévisions et analogues V3

Le protocole de comparaison a été fixé dans [PREVISIONS.md](PREVISIONS.md) avant les ajustements. L’empreinte commune figure dans `GEL.sha256`. L’objet comparé ici est la prévision par sens. Les neuf portefeuilles conservent la référence déterministe commune. Aucun revenu de portefeuille n’est attribuable à ces prévisions auxiliaires.

## Reproduire et reprendre

À la racine locale, après les décisions de référence et le pilote validé, vérifier les processus et les journaux actifs puis lancer une seule instance.

```bash
source scripts/v3/env.sh
ps -u "$USER" -o pid,etime,args | grep -E '[v]ol25.v3.forecast|[s]pawn_main'
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
tail -10 "$V3/models/journal.jsonl"
log="$V3/logs/models-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup setsid --wait python -u -m vol25.v3.forecast --profile research-v3 >"$log" 2>&1 </dev/null &
printf '%s %s\n' "$!" "$log"
```

Relancer exactement cette commande après une interruption. Les verrous non bloquants du répertoire `models` et des GPU empêchent les auteurs concurrents de ce lot. Les SHA-256 des entrées et sorties permettent de garder les étapes vérifiées. Les deux branches neuronales ont des états distincts dans `models/state/{année}-{graine}/*.pt`. Chaque fichier contient l’époque validée, l’historique, les poids courants et retenus, les générateurs et l’optimiseur. La permutation des lots dépend uniquement de l’époque et de la graine. L’écriture est atomique. Une interruption reprend à la dernière époque achevée pour une empreinte de données, code et paramètres identique. Les étapes finales de comparaison et publication exigent les quatre travaux.

Après succès du journal, contrôler les preuves avec les commandes suivantes.

```bash
source scripts/v3/env.sh
python -m pytest -p no:cacheprovider tests/v3/test_forecast*.py -q
ruff check src/vol25/v3/forecast*.py tests/v3/test_forecast*.py
```

La commande sans profil est refusée. La validité du pilote et l’empreinte du protocole sont contrôlées avant de charger les données de recherche. Les sorties V2 sont en lecture seule. Le journal de chaque étape contient les codes d’échec. Les deux premières tentatives de préparation ont révélé une incompatibilité d’entiers 32 bits avec la sentinelle de V2 puis une collision de clés entre l’état de régime et ses probabilités. Les deux corrections ont précédé le premier entraînement. Les journaux d’échec sont conservés.

## Population et reconstruction

Les plis de V2 fournissent les indices M1 de construction, validation, calibration, seuil et évaluation, dans cet ordre. Les H4 complètes en UTC à l’instant de disponibilité sont intersectées avec ces listes après contrôle du calendrier et de la purge de 40 321 minutes. Les intervalles purgés peuvent fournir des bougies observables dans un préfixe, aucune issue d’apprentissage. Les poids sont ajustés sur train. Le premier minimum de validation détermine l’époque. La calibration logistique et le seuil propre à chaque sens sont déterminés sur cal et tune. Le score sans calibration reste consultable. La décision auxiliaire exige un dépassement strict du seuil. Les conflits favorisent la plus forte probabilité, l’égalité conduit à l’attente.

| Année de test | Train | Validation | Calibration | Seuil | H4 complètes évaluées | H4 invalides | Échéances absentes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 4 306 | 356 | 183 | 180 | 2 161 | 28 | 1 |
| 2024 | 6 551 | 327 | 171 | 178 | 2 170 | 26 | 0 |

La fin du suivi est strictement antérieure au 1er janvier suivant. La simulation de résolution réutilise les premiers contacts V2 et limite les observations disponibles par horizon à partir du remplissage conventionnel de la minute i+2. Une clôture terminale égale à la frontière est exclue. Les codes de suivi sont −1 pour censure, 0 pour expiration, 1 pour succès strict au-dessus de 16 000, 2 pour invalidation à partir de 8 000 et 3 pour priorité inconnue. L’unité est celle du prix. Le potentiel exige la visibilité de toute la trajectoire jusqu’au premier recul adverse ou à l’échéance de 14 jours, indépendamment de la résolution plus précoce de la cible. Le recul adverse est mesuré à la première résolution. L’amplitude intraminute terminale reste une enveloppe OHLC.

## Méthodes

- La structure combine à poids égaux corps, tendance, cassure et échec de cassure H4 après standardisation sur train et saturation à ±8 écarts-types. Le score est la sigmoïde de cette combinaison orientée. Le CUSUM emploie la dernière rupture et le différentiel des deux cumuls divisé par trois. Le modèle markovien utilise la probabilité filtrée des états de baisse et de hausse. Le lissage arrière est isolé dans `common-{année}/retrospectif.parquet`.
- Les deux distances V3 portent sur douze H4 consécutives, rendement, corps, mèches haute et basse, compression et étendue rapportée à l’ouverture. Les moments de train et les indices de banque sont conservés dans `bundle.npz`. Les groupes positifs utilisent l’épisode V2 M1 pour ne pas découper une impulsion entre deux H4. Les groupes négatifs sont des tranches UTC de quatorze jours. Le représentant est l’observation centrale dans le temps. DTW parcourt toutes les références avec une bande de deux H4 et racine de la somme quadratique minimale. L’absence de douze H4 consécutives empêche le vote. Les courbes sont estimées par Aalen–Johansen, les amplitudes par quantiles empiriques des voisins suivis.
- Les sorties des 46 méthodes V2 sont alignées sur les indices de test officiels. La reconstruction des transformations emploie les scores bruts de leur propre pli et les coefficients archivés, sans réajustement. L’égalité des décisions et du consensus est contrôlée. Les 10 règles et l’abstention ont des scores manquants. `frequency` est la fréquence de référence et `uncalibrated` la moyenne brute. Les versions à mise à jour hebdomadaire et mensuelle sont les trajectoires archivées, avec contrôle de l’antériorité des issues de chaque mise à jour.
- Les banques V2 conservent leur définition d’origine. Les représentations siamoises, contrastives supervisées, par triplets et TS2Vec utilisent les cinq unités M1, M5, M15, H1 et H4 et un représentant proche du centre de son groupe. Les banques tabulaires knn et kit_pair regroupent les positifs à 28 jours et les autres par jour. Leurs encodeurs archivés sont lus après comparaison SHA-256 au manifeste V2. Chaque liste H4 est confrontée à une recherche exhaustive. Les écarts de rang restent dans `ecarts.parquet`. Les décisions archivées sont conservées même en cas de différence numérique lors de la vérification.
- Les deux réseaux V3 emploient 12 instantanés H4 et 21 branches. Les séries de chaque unité sont observées à leur dernière disponibilité. Une branche absente est masquée. L’autre variante ajoute les attributs partiels de la même grille lorsqu’ils existent. Deux convolutions causales partagées, de largeur trois et dilatations un puis deux, alimentent une représentation par branche combinant sortie courante, moyenne des pas, et identité d’unité. L’attention pondère ces représentations. Les deux têtes directionnelles apprennent les logits et les trois quantiles ordonnés de chaque amplitude. Les pertes logistique et quantile s’additionnent, les amplitudes étant divisées par 16 000 et 8 000. AdamW utilise un pas de 0,002, des lots de 256 et 16 époques. Les poids d’attention décrivent l’agrégation interne. Le retrait complet d’une branche mesure séparément le changement de sortie et de décision, sans recalibration.


## Résultats de la campagne

La session `86454f748b9042938d3c13bd0c837f53` a été clôturée avec succès le 17 décembre 2026 à 06 h 25 min 57 s UTC. Les quatre travaux ont produit 918 172 lignes pour 53 méthodes en comptant les deux sens et les deux graines. Les sorties détaillées se trouvent dans [models](../../artifacts/v3_vol25/models/) et les mesures dans [comparaisons/modeles](../../reports/v3_vol25/comparaisons/modeles/). Les 13 tests synthétiques et les 9 contrôles sur sorties vérifient notamment la troncature du futur à la clôture du 29 décembre 2023 à 16 h UTC, les rangs des analogues et la reproduction des scores neuronaux après perturbation des observations suivantes. Voir également la [revue indépendante du lot 2](REVUE_2.md).

**Aucun avantage prédictif démontré contre la fréquence historique.** Sur les 942 tests appariés calculables, y compris les sensibilités aux longueurs de blocs, le plus petit p corrigé par Holm vaut 0,47076. Chaque comparaison utilise les dates communes à la méthode et à la fréquence dans le même pli et le même sens. Les graines sont des répétitions sur les mêmes historiques. Le fichier `effets.csv` donne la différence de Brier, négative en faveur de la méthode, et ses intervalles ponctuels. Les intervalles seuls ne déterminent aucun gagnant.

Extrait de `previsions.csv` sur toutes les dates résolues pour la graine 42. Une valeur de Brier plus faible est préférable. La dernière colonne indique les succès parmi les alertes de `multi` dont le résultat est connu.

| Pli | Sens | Résolutions | Fréquence | Consensus V2 | Multi clôturé | Multi partiel | Succès / alertes résolues |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023 | baisse | 1 650 | 0,18207 | 0,23373 | indisponible | indisponible | 0 / 0 |
| 2023 | hausse | 1 628 | 0,24490 | 0,24926 | 0,23992 | 0,23983 | 27 / 90 |
| 2024 | baisse | 1 798 | 0,18670 | 0,27466 | 0,26216 | 0,26218 | 97 / 520 |
| 2024 | hausse | 1 725 | 0,24482 | 0,28684 | 0,28034 | 0,28033 | 19 / 55 |

En baisse en 2023, la calibration de `multi` et `multi_partial` n’a rencontré aucun succès sur 143 issues observées. Les sept méthodes auxiliaires V3 conservent leurs scores bruts et refusent le signal dans ce sens faute de deux classes. En baisse en 2024, la calibration de `multi`, graine 42, transforme un Brier brut de 0,18682 en 0,26216. Le bloc de calibration contient alors 68 succès sur 130. La pente du logit calibré est de 0,01254 pour cette graine et de −0,02049 pour la graine 137. Une faible variation de score peut ainsi suffire à modifier le rang ou le dépassement du seuil. `fiabilite.csv` comprend aussi les classes vides. Les sous-populations de poursuite et de retournement décrivent l’orientation des trois intervalles antérieurs.

L’état lissé diffère de l’état filtré sur 664 des 2 161 dates de 2023 et 638 des 2 170 dates de 2024. Ces écarts sont une mesure du risque d’interprétation rétrospective. Les tableaux `regimes.csv` répètent les mêmes mesures pour chaque graine. `ablation.csv` détaille le retrait isolé de chacune des 21 branches pour les deux variantes. Le changement moyen de Brier par branche, moyenné sans pondération sur les cellules année, sens et graine disponibles, va de −0,000112 pour le retrait de W1 à +0,000131 pour le retrait de MN dans `multi`. Les alertes modifiées concernent la décision commune aux deux sens et sont répétées dans chaque sens. Ne pas les additionner entre sens. Les ablations ne mesurent pas une contribution causale au résultat des paniers.

### Voisins, suivi et amplitude

Les six banques gelées ont été vérifiées sur 103 944 listes dans les deux sens, les deux plis et les deux graines. Aucun changement de rang ni d’ensemble, écart de distance maximal 0,000000949. Les 1 111 632 références publiées incluent en plus les listes euclidiennes et DTW V3. Les 54 756 occurrences de `status = -1` proviennent exclusivement de `knn` (27 836) et `kit_pair` (26 920). Il s’agit de fins de suivi déjà connues, avec issue binaire indéterminée. Dans ces banques gelées, les cas censurés restent à risque jusqu’à leur censure pour Aalen–Johansen et sont retirés ensuite. Ils n’alimentent aucune classe binaire de succès ou d’échec. Une référence ou un épisode peut réapparaître à des dates différentes. Chaque liste est dédupliquée selon les groupes de sa banque. Les votes V3 excluent les cas censurés ou ambigus.

À 14 jours, le Brier moyen de l’incidence de succès vaut 0,24914 pour DTW, 0,25118 pour la distance euclidienne, 0,28404 pour les risques discrets, 0,28865 pour kit_pair et 0,29445 pour knn. Ce sont des moyennes descriptives non pondérées des huit cellules année, sens et graine, sur les suivis soutenus de chaque méthode. Les bases diffèrent. `survie.csv` et `fiabilite_survie.csv` détaillent les sept horizons, les deux hypothèses d’ordre intraminute et les comptes non estimables. À défaut de support, la prévision d’incidence reste absente même lorsque la décision gelée V2 avait utilisé une fréquence de repli.

Couverture empirique de l’intervalle central nominal de 80 %, même convention de moyenne sur les cellules disponibles dans `amplitude.csv`.

| Estimation | Potentiel | Recul adverse |
|---|---:|---:|
| Quantiles V2 | 77,31 % | indisponible |
| Multi clôturé | 68,74 % | 78,81 % |
| Multi partiel | 43,17 % | 80,17 % |
| DTW | 61,26 % | 53,42 % |
| Euclidienne | 59,49 % | 53,05 % |

La branche partielle sous-couvre fortement le potentiel. Le suivi incomplet écarte certaines trajectoires et la sélection n’est pas nécessairement aléatoire. Les intervalles ne permettent pas de garantir une amplitude disponible à l’entrée.

### Calcul et précision

Les huit réseaux ont été ajustés par quatre processus sur quatre L40S. `entraînement.csv` donne le temps de chaque entraînement avec sauvegardes, de 1,32 à 5,60 secondes, et le pic de mémoire allouée par PyTorch, de 736 842 240 à 829 184 512 octets. Ces temps incluent le coût de démarrage du premier réseau par processus. Les débits mesurés avec lots déjà préparés ne décrivent pas le coût de bout en bout.

| Inférence | Lignes par seconde, plage observée | Écart absolu maximal de score brut | Décisions différentes sur 17 324 |
|---|---:|---:|---:|
| CPU64 de référence | 1 392 à 1 491 | 0 | 0 |
| FP32 L40S | 340 233 à 552 860 | 0,000000442 | 0 |
| BF16 L40S | 333 681 à 430 008 | 0,010136 | 377 |

L’écart maximal sur les quantiles atteint 604,66 unités en BF16. La référence CPU64 a été calculée sur toutes les dates et utilisée pour les décisions publiées. `precision.parquet` signale notamment les 128 valeurs les plus proches du seuil par série lorsqu’il est disponible et chaque différence de décision. Le débit BF16 ne justifie aucune substitution générale de précision. Les réseaux ont été ajustés en FP32, le CPU64 contrôle la précision des calculs d’inférence à poids fixes.

### Lecture des fichiers détaillés

Les clés de `atelier.parquet` sont `t` en secondes UTC de clôture, `i` indice M1, `method` et `side` valant −1 ou +1. `signal` décrit la décision conjointe et se répète dans les deux directions. Les règles déterministes ne fournissent aucune probabilité. Les quantiles V2 sont séparés sous `quantiles_v2` dans `amplitudes.parquet`. `risques.parquet` fournit les trois incidences par horizon. `branches.parquet` contient les ablations et les poids d’attention. Les colonnes d’issue de `neighbors.parquet` et `statuts.parquet` sont réservées à l’analyse après révélation. `known_at` donne le terme du suivi disponible de la référence, y compris en cas de censure.

