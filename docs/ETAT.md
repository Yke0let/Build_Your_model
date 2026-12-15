# Carnet de reprise du 15 décembre 2026
Lire aussi COUVERTURE.md et configs/protocole.json avant chaque reprise. Aucune transaction réelle ni publication. Sources Data en lecture seule. Toute la période à compter du 1er janvier 2025 est interdite au développement, sauf inventaire de qualité. Aucun test final consommé.

## Vague 1
- Coordination, contrats, statistiques, réseaux temporels, entraînement, intégration et rapport sous la responsabilité du coordinateur.
- data traite Data, les agrégations et les flux, avec 8 CPU et 32 Go.
- quant traite les règles, événements et tests manuels, avec 8 CPU et 32 Go.
- hpc traite le diagnostic, le planificateur et les mesures, avec 16 CPU, 60 Go et accès exclusif aux quatre cartes pendant les mesures.
- Vague suivante prévue pour vision, représentations, simulation, RL, IRL, puis revues croisées.

Aucun dépôt Git, document auxiliaire, script témoin ni annotation trouvé. 21 Parquet détectés. Installation de travail dans .venv avec Python 3.13.13 et les bibliothèques utilisateur préexistantes. Vérification du calcul dans artifacts/hpc/probe.log.

## Vague 2
L'audit trouve 2 932 421 M1 du 4 juin 2020 au 31 décembre 2025, 859 minutes absentes. Voir artifacts/audit/manifest.json. Le témoin a sélectionné 270 309 trajectoires sur un million, 78,92 % et 50,06 % (artifacts/controls.json). Première chaîne avec 4 320 décisions en juillet 2022 dans artifacts/first.log. Contrôle de validation relu par hpc, normalisation des permutations et traitement des épisodes dans la purge corrigés. Installation indépendante .venv-clean à partir des 69 versions de requirements.lock, contrôle uv réussi. 13 tests de réseaux réussis dans artifacts/models-tests.log.
- data travaille sur discovery, quant sur sim et rl, hpc sur longstudy et la relecture statistique.
- Campagne temporelle pilote lancée sur quatre cartes, identifiants pilot-smoke et pilot-research. Journal artifacts/gpu.log et scheduler/temporal/journal.jsonl dans chaque dossier. Relance par .venv/bin/python artifacts/gpu.py, arrêt par SIGINT du processus de ce script identifié dans artifacts/gpu.pid après contrôle de son identité.

## Reprise et consolidation
La campagne de développement recherche-v2, version 5167a43de8d19716, s'est terminée. Les quatre cartes ont traité 204 tâches distinctes. Un arrêt du processus principal a entraîné une reprise. Les quatre tâches sans fin de la première exécution sont conservées au journal. L'intégrité des fichiers de cette campagne a été vérifiée par la CLI après reprise. Les rapports sont dans reports/recherche-v2. Le test reste refusé dans artifacts/refusal.json. Les profils smoke-cpu et verification-v2 ont abouti. L'étude des politiques figées est reproduite dans artifacts/rl_recheck. Le lot intégré long comporte 82 essais et 1 372 plis avec 164 bilans annuels. La première suite complète réussie comporte 135 tests dans artifacts/tests-final.log, avec une dépréciation pandas.

Les lots complémentaires sont confiés à catalogue (accès filtré), review_results (relecture statistique), review_compute (empreintes et mesures) et au coordinateur (rechargement du détecteur, rapport, documentation et couverture). Chaque spécialiste dispose au maximum de 4 CPU, de 8 à 12 Go et d'aucune carte. Le code et la configuration du calcul gelé ne sont pas modifiés par les scripts complémentaires. Commande d'intégrité depuis la racine avec l'environnement propre activé `python -m vol25 resume --run-id recherche-v2`. Ne pas relancer les anciens pilotes ni utiliser leurs PID.

## Vague de validation complémentaire

Les deux prolongements sont achevés. Le gel de référence `recherche-v2` reste inchangé et aucun réglage ne découle de l'un ou l'autre. L'extension de 90 jours puis l'évaluation des deux années civiles sont exploratoires, avec recouvrement des observations.

| Lot et exécutant | Sortie | Bilan |
|---|---|---|
| C et catalogue, rechargement des modèles | detector, parite_modeles | Le consensus retrouve ses 727 alertes. Les prévisions individuelles comptent 6 différences d’alerte sur CPU et aucune sur une L40S. |
| C et review_results, extension-90-v1 | 61 prédicteurs, 2 années, 2 graines | 244 comparaisons, 54 762 transactions simulées. Aucune variante positive sur les deux périodes au coût doublé. |
| C et review_compute, annuel-v1 | 78 scénarios, 2 années, 2 graines | 312 comparaisons, 128 379 624 prévisions, 574 187 transactions simulées. Aucun couple positif sur les deux années. |
| review_results, autres calendriers | temoin_sorties | 768 décalages et 24 contrôles. Cinq des onze écarts significatifs changent de signe. Tous les onze sont déficitaires en valeur absolue. |
| catalogue et review_compute | catalogue, browser | 46 259 mouvements, tests hors ligne sur mobile et bureau. |

Le budget de la coordination pour chaque prolongement est de quatre tâches, une par carte, avec deux threads PyTorch par tâche. Les paramètres sont fixés dans EXTENSION.json et ANNUEL.json. Le relecteur des sorties a eu six CPU pour la sensibilité et le spécialiste du catalogue une carte pour la parité après les calculs de production.

### Anomalies, décisions et relances

- Le témoin positif sur les rendements réels a échoué dans `artifacts/research-v1.log`. Le bruit absolu masquait le signal. L'échelle est désormais estimée sur le passé d'apprentissage. La campagne v2 a réussi les contrôles. Au pilote, l'évaluation interne de XGBoost accédait à CUDA sous masque CPU. Elle a été désactivée avant v2, en conservant les évaluations communes.
- La première exécution v2 s'est arrêtée avec le code 143. La cause externe du signal reste inconnue. Le cache des tâches avait changé, 380 lancements et 376 fins apparaissent pour 204 tâches logiques vérifiées. Les quatre lancements sans fin ne sont pas comptés. Journaux `artifacts/research-v2.log`, `resume-research.log`, `integrity.log`. L'interruption volontaire et sa reprise sont aussi testées avec `verification-v2` et `resume-final.log`.
- Le premier pilote de l'évaluation annuelle s'est arrêté avec le code 143 avant l'agrégation. Les quatre travailleurs ont achevé leurs sorties et rencontré des canaux fermés. Les empreintes et les métriques de ce passage sont archivées dans `artifacts/annuel-first`. Après ajout d'une vérification des lots achevés et formatage, les quatre calculs ont été intégralement répétés. Sur les 44 fichiers contrôlés, 38 sont identiques. Les autres concernent les probabilités et pertes de deux blocs, avec un écart maximal de 6,94 × 10⁻¹⁸ sur les mesures CSV. Signaux, exécutions et valeurs p identiques. Le troisième lancement a relu les quatre résultats du cache. Voir `artifacts/annuel-{replay,cache}.log` et `artifacts/verify/annuel.json`.
- Les scripts complémentaires sont distincts du code gelé. Changer `src/vol25` hors générateur du rapport, `configs`, le verrou ou les fichiers d'entrée invalide la signature de la campagne. Changer `scripts/detecteur.py`, `extension.py` ou `annuel.py` modifie l'identité des calculs dérivés. Pour une autre expérience, conserver les plans et chemins actuels et créer de nouveaux identifiants.

## Clôture des calculs de développement

L'identifiant de référence est `recherche-v2`, version `5167a43de8d19716`. Le SHA-256 de son gel vaut `afcebab011deb0a349d149d6729dafdeef3c6cb3b022dbcc269757de1b29055f`. L'identifiant du prolongement principal est `annuel-v1`, empreinte de calcul `8f8f5ce54d84e5e22a04d82a613b8550fff3267c1930745c6f695d9b6854792b`. Les plans complémentaires demeurent dans ce dossier. Le rapport annuel est `reports/annuel-v1/index.html`. Les plans de l'étude initiale et de la validation progressive restent distincts.

- Le spécialiste catalogue a aussi évalué 364 configurations d'inférence pour 52 variantes neuronales sur les 7 200 décisions du bloc de janvier 2024, graine 42. Quatre GPU et trois processus CPU ont servi à ce banc. Les mesures excluent 17 configurations. Les meilleurs réglages admissibles sont archivés dans `artifacts/banc_inference/best.json`.
- La coordination a reconstitué le détecteur annuel complet dans `artifacts/risque_annuel`, à raison de quatre tâches CPU. Les 35 184 alertes sur 2 104 584 prévisions du consensus réemploient les dates des deux graines. Les sorties comportent les dix risques et leurs dispersions. Le relecteur des résultats a recalculé les 80 bilans. Les 40 comparaisons sur les décisions résolues favorisent la référence constante d'apprentissage. Les observations répétées ne sont pas indépendantes. La méthode de vérification et ses limites figurent dans REVUE_RISQUE.md.
- Le spécialiste de la vérification a mesuré la sensibilité du seuil global à 0,9, 1, 1,1 et 1,2 fois sa valeur. À coût inchangé comme doublé, les 16 résultats sont déficitaires. Le coordinateur a revérifié directement les horodatages, signaux, sens, quantités et résultats avec les gains bruts. Voir `artifacts/verify/seuils.log`. Aucun seuil de remplacement n'a été sélectionné.
- Le contrôle Chromium du nouveau tableau de bord vérifie les changements de scénario, de filtre et de période. Les 16 fichiers du rapport initial, régénérés par la CLI, sont identiques aux précédents. La trace est `artifacts/verify/report_check.log`. Les scripts et rapports enregistrés dans LIVRAISON.sha256 peuvent être contrôlés sans réentraîner les modèles.

### Première commande de reprise

Lire d'abord ce carnet et COUVERTURE.md. Depuis la racine actuelle, vérifier les empreintes, réactiver les spécialistes du périmètre concerné et vérifier les identifiants avant de relancer les seuls lots nécessaires.

```bash
source .venv-clean/bin/activate
sha256sum -c docs/LIVRAISON.sha256
python scripts/validate_run.py --run-id recherche-v2
python scripts/controle_annuel.py
```

Pour reprendre le calcul de référence après une interruption, utiliser `python -m vol25 resume --run-id recherche-v2`. Pour les prolongements, relancer dans l'ordre `python scripts/extension.py`, `python scripts/annuel.py`, `python scripts/risque_annuel.py`, `python scripts/seuils.py`, `python scripts/temoin_sorties.py` et `python scripts/bilan.py`. Les deux premiers calculs reprennent les tâches validées. Les diagnostics de risque et de sensibilité réécrivent leurs propres tables. Réserver un nouveau dossier à tout changement d'hypothèse. Les PID des calculs terminés sont des traces historiques et ne doivent jamais servir à arrêter un processus ultérieur.

Le protocole de développement est épuisé. L’étape scientifique suivante nécessite une période véritablement inédite, un contrat et des cotations vérifiés si l’on veut mesurer des résultats monétaires. Le statut du test est dans `artifacts/refusal.json`. Aucune performance ne doit être calculée sur 2025 dans cette campagne. Le refus explicite est la seule branche de la CLI actuelle. La préparation d’un test admissible nécessitera un nouveau protocole et un mécanisme de consommation unique testé sur données factices. Aucun segment 2026 disponible. Le contrôle local des adaptateurs peut être refait sans réseau avec `python -m vol25.feeds --minutes 1000`. Les flux externes n’ont pas été activés.

### Vérification de livraison du 15 décembre 2026

La suite finale en environnement propre avec CUDA masqué a donné **205 tests réussis en 23,13 secondes**, avec deux avertissements pandas liés à la dépréciation de `rsuffix` dans le même appel de `events.py`. Les fichiers scientifiques restent ceux du gel. Les 71 fichiers Python passent le contrôle de format et l’analyse Ruff. La vérification des dépendances uv a confirmé 70 distributions compatibles, paquet local inclus. Les traces sont `artifacts/tests-livraison.log`, `artifacts/verify/format.log`, `artifacts/verify/lint.log` et `artifacts/verify/recherche-final.json`. Le dossier de calcul contient aussi les anciens pilotes et contrôles en échec. Utiliser les seuls identifiants de référence ci-dessus. Aucun calcul de cette mission ne tourne en arrière-plan.

Le fichier LIVRAISON.sha256 recense sources, tests, documentation, plans, rapports et principales preuves locales. Les poids et grandes matrices restent contrôlés séparément par les manifestes des campagnes. Les journaux horodatés peuvent changer en cas de nouvelle exécution. Vérifier les empreintes avant de relancer les générateurs et garder une copie des preuves de cette version.
