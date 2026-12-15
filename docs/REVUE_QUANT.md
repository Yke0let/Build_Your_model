# Revue indépendante du protocole, des données et de l’évaluation

Le lot quantitatif a relu les contributions du coordinateur, du lot données et du lot calcul. Les tests ajoutés dans `tests/test_review_quant.py` emploient des exemples calculables et des modifications de données délibérées. Les corrections des composants relus ont été apportées par leurs auteurs.

## Contrôles et constats

| Sujet | Preuve ou correction |
|---|---|
| Protocole préalable | `sha256sum -c docs/PROTOCOLE.sha256` confirme les deux fichiers. Le seuil de 385 épisodes correspond à la précision théorique demandée sous indépendance. L’embargo couvre les 240 minutes et la minute de délai. Le test final reste exclu. |
| Résolution et indépendance | Le test de purge exclut une position dont la sortie coïncide avec la frontière et un épisode chevauchant la zone d’embargo. Un changement massif d’étiquettes non résolues avant la coupure ne modifie ni probabilités ni signaux du premier pli long glissant. |
| Simulations appariées | Avec un mouvement déterministe d’une unité par minute, 53 permutations de positions de durées, tailles et sens différents donnent toutes exactement la somme nette analytique. Un calendrier sans aucune unité valide est rejeté. |
| Multiplicité | Les 2 000 réplications initiales imposaient un minimum de 164 / 2 001 ≈ 0,082 pour la première valeur ajustée de Holm. Le coordinateur a porté le calcul long à 20 000 réplications et ajouté une borne inférieure simultanée de Bonferroni. Les intervalles bilatéraux usuels restent marginaux. |
| Empreintes | La première clé de cache longue omettait le code de normalisation et de préparation. La clé inclut désormais les deux fonctions. Les prévisions refaites sur environnement propre reproduisent les deux séries complètes de 1 052 292 décisions, écart maximal nul. |
| Agrégations | Une série de prix avec sauts d’ouverture confirme manuellement l’ATR à la première et à la quinzième clôture M15 admissible. Le retrait de la première minute du dernier groupe invalide son masque. Le même test est joué en mode clôturé et partiel. |
| Flux | Le prix du premier tick du jour suivant ne modifie jamais la décision de la minute précédente. L’Ask incohérent, qui pouvait contaminer le curseur, est désormais rejeté avant déduplication. La connexion externe n’a pas été testée. |
| Supervision et vote | Une permutation des étiquettes du bloc d’évaluation ne modifie aucune probabilité du calibrateur ou de l’empilement. Le quantile d’alerte est insensible aux scores d’évaluation. Une cible de risque remplacée par un milliard dans le bloc testé laisse inchangées les estimations de risque. |
| Politiques | Dans `evaluation.score`, le générateur des démonstrations reçoit les probabilités logistiques brutes hors apprentissage. Les sous-blocs ayant servi à calibrer ou ajuster le consensus ne contaminent donc pas les états RL par l’intermédiaire d’un calibrateur ajusté ultérieurement. |
| Rejeu | Un modèle logistique et son calibrateur figés sont appliqués par lots de 11 puis 61 lignes. La suppression ou la modification des cours postérieurs à la dernière décision n’affecte aucune prévision ni transaction. Le journal reprend désormais les identifiants, le pli, les coupures et la version du modèle. |
| Reprise | Le coordinateur a ajouté aux empreintes des entrées celles des sorties des étapes achevées. Une reprise compare les traces de ces étapes avant leur réutilisation. Le test final refuse un manifeste externe présentant une admissibilité fictive. |

Le détail des comparaisons de probabilités se trouve dans `artifacts/rl_recheck/predictions_check.json`. Le script de revue `artifacts/quant/review.py` a aussi contrôlé les quatre blocs pilotes de cinq jours, avec deux graines et deux années. Chacun contient 61 séries de prévisions et 86 scénarios économiques. Les 8 707 transactions ont été rapprochées de la somme nette et du nombre de transactions de chaque scénario. Les dates de décision, d’exécution et de sortie respectent les frontières et l’ordre attendu. Les dernières démonstrations sont antérieures à chaque bloc. Les résultats par dossier sont conservés dans `artifacts/quant/review.json`.

La comparaison avec le calendrier aléatoire est conditionnelle aux durées effectivement observées. La liquidation du témoin a lieu à la clôture de sa durée imposée tandis que le moteur principal peut exécuter un ordre intraminute. L’écart agrège donc les différences de sortie et celles de sélection des entrées. La récurrence des mêmes journées dans les deux graines empêche de considérer ces graines comme deux années indépendantes. Les contrôles sur données permutées vérifient une chaîne logistique réduite. Ils ne démontrent pas à eux seuls l’absence de fuite dans toutes les architectures.

## Reproduction

```bash
sha256sum -c docs/PROTOCOLE.sha256
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv-clean/bin/python -m pytest -q tests/test_review_quant.py tests/test_events.py tests/test_rules.py tests/test_sim.py tests/test_rl.py
PYTHONPATH=src .venv/bin/python artifacts/quant/review.py
```

Le premier passage de 37 tests a réussi en 18,31 secondes, trace `artifacts/quant/review_tests.log`. Les relectures sont locales et ne constituent aucune validation prospective.

Sur l’installation propre, le premier passage a révélé une différence de précision numérique dans la préparation du test de rejeu. Le jeu d’essai appliquait le logarithme en simple précision alors que le rejeu et le consensus le calculaient en double précision. Après alignement de la seule fabrication de la référence, les 37 tests ont réussi en 15,23 secondes. Les journaux sont `artifacts/quant/review_clean_initial.log` et `artifacts/quant/review_clean.log`. La répétition des 16 évaluations de politique a reproduit tous les signaux et transactions, comme l’indique `artifacts/rl_recheck/parity.json`.

Le contrôle de l’ensemble de la suite avec le Python de `.venv-clean` a ensuite réussi, 135 tests en 24,08 secondes, trace `artifacts/quant/full_clean.log`. L’unique avertissement concerne l’argument `rsuffix` de `DataFrame.join` dans la construction des instantanés. Le verrou actuel le prend en charge. Avant le passage à pandas 4, remplacer cet argument par `suffixes` et vérifier à nouveau la parité des colonnes.
