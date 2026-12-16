# Campagne locale unifiée 16000 r1
Inventaire du 15 décembre 2026. Avant lancement, quatre L40S libres, 64 CPU logiques, aucun travail V2 actif, aucune reprise V2 disponible. Les anciens pilotes V1 interrompus demeurent intacts. Les campagnes complètes de référence sont recherche-v2 et annuel-v1. Les données sont filtrées en amont de 2025. Le gel du protocole est dans protocole.sha256 et les empreintes antérieures dans artifacts/v2_16000/avant.sha256.

Vague 1. Unités et historiques natifs, catalogue et diagnostic des retards, calcul et reprise ont été délégués à unites, pivots et calcul. Coordination des premiers passages, du calendrier, des contrôles et de l’intégration par le responsable principal. Les GPU sont réservés à la seconde vague. N’exécuter aucune commande de gestion de versions ou d’accès distant.

## Reprise du 16 décembre 2026

Les six affectations ont été exécutées en deux vagues de trois sous-agents. La seconde a réuni reseaux, prevision et decisions. La coordination a ajouté le moteur de barrières, les plis, les témoins, la calibration, l’intégration CLI, l’analyse commune et le lecteur HTML. Revue indépendante des plis et du moteur par calcul, avec contre-épreuves et correction de l’horodatage d’un contact à l'ouverture et du statut d’une sortie IRL non exécutée. Les limites de calcul n’autorisent que trois sous-agents simultanés. Le lot prevision a été relancé après interruption de session.

Le pli smoke a terminé toutes ses étapes à 01 h 21 UTC, contrôle Chromium réussi. Les 12 entrées du consensus donnent 4 dépassements et 1 liquidation nette au-delà de 16 000. Le bloc de calibration baissier n’a aucun succès. Les comparaisons empiriques restent exploratoires. Les sources de portefeuille ont été corrigées et les étapes en dépendant relancées.

La recherche a démarré à 01 h 22 UTC sous le PID initial 2422745, journal externe `artifacts/v2_16000/logs/launch-20261216T012202Z-6TJgb3.log`. Les étapes prix, audit, sonde, catalogue, étiquettes, plis, historiques et référence ont réussi. Les deux sorties de référence du kit et du moteur principal concordent sur 4 243 entrées par sens. Le fichier `artifacts/v2_16000/research/journal.jsonl` est la source de vérité pour les étapes qui suivent. Vérifier le processus et le verrou avant toute reprise.

## Clôture des calculs du 16 décembre 2026

**État actuel — exécution locale achevée, évaluation prospective bloquée.** La campagne de recherche a terminé ses 16 étapes le 16 décembre à 01 h 28 min 44 s UTC. L’enrichissement du rapport avec le regroupement tous sens et les témoins est enregistré à 01 h 31 min 26 s UTC. Les deux profils ont ensuite passé une reprise sans recalcul ni doublon. Chaque profil a son verrou système et son journal. Les instantanés prospectifs sont enregistrés séparément et ne consomment aucune période.

| Preuve | Résultat |
|---|---|
| [Journal réduit](../../artifacts/v2_16000/smoke/journal.jsonl) | Reprise 8467df26b00d4418b559b846d22bab75, 16 étapes en cache |
| [Journal complet](../../artifacts/v2_16000/research/journal.jsonl) | Reprise 085bd6fd0804448eac122dd13ff04b91, 16 étapes en cache |
| [Contrôle de livraison](../../artifacts/v2_16000/controle/final.json) | 148 fichiers initiaux et 2 fichiers de protocole inchangés. Résolutions, comptabilités, données, doublons et gels vérifiés |
| [Tests du projet](../../artifacts/v2_16000/logs/tests-release.log) | 330 réussis, 12 avertissements de dépréciation de NumPy et pandas. La campagne signale aussi les valeurs par défaut de fusion Triton et la dépréciation LightGBM de eval_set |
| [Tests du kit](../../artifacts/v2_16000/controle/kit-unittest.log) | 48 réussis. Deux démonstrations techniques et vérification sur NPZ réels, un par sens et par profil |
| [Contrôle navigateur réduit](../../artifacts/v2_16000/logs/browser-smoke-qa.log) et [complet](../../artifacts/v2_16000/logs/browser-research-qa.log) | Les lecteurs, l’avance, la révélation, le filtre des méthodes et une page d’alertes de chaque type ont été vérifiés en Chromium hors ligne |
| [Contrôle après revue](../../artifacts/v2_16000/ts2vec_groups/research/sensitivity.csv) | Quatre ajustements TS2Vec supplémentaires avec masque des groupes sur les deux années et deux graines, précédés d’un essai réduit. Leurs poids et résultats ne remplacent pas ceux du profil principal |
| [Candidat gelé](../../artifacts/v2_16000/research/prospective.json) | 253ed597a681b2493bf26362000ac8a3fe1775b0a2859222ac212ac28a13ae66. Consensus de la première graine du pli 2024, zéro changement de décision sur recomposition |

L’étape de recherche a mobilisé les quatre L40S en mode FP32 et les processus CPU. Il n’y a aucun calcul à relancer pour lire les résultats. Les anciens journaux de diagnostic restent présents. En particulier, un premier essai d’analyse du profil réduit a rencontré une incompatibilité de largeur d’entiers. La conversion explicite en int64 avant l’application des barrières, le test aux types Parquet et la reprise du profil ont résolu ce problème. Une première vérification de l’annexe HTML tentait de cliquer dans un panneau replié. Le contrôle final ouvre le panneau avant la navigation.

L’hypothèse des unités de prix reste provisoire. Manquent le contrat de cotation et les ticks utilisables, la correspondance du dessin original, des décisions humaines attestées sans futur et une période inédite autorisée. Aucune de ces absences n’est comblée par des données inventées. Les expériences synthétiques et les deux contrôles supplémentaires sont explicitement séparés. Aucun résultat économique confirmé. Aucune ouverture automatique de 2025 ou d’une autre année.

La prochaine consultation démarre par [README](README.md), [COUVERTURE](COUVERTURE.md) et [le rapport](../../reports/v2_16000/research/index.html). Après contrôle des journaux, processus et empreintes, la reprise exacte depuis la racine est `bash scripts/v2_batch.sh resume --profile research`. Les commandes complètes du kit, des étapes, des annexes, des gels et de la validation figurent dans le guide. La livraison des sources, tests, rapports et marqueurs est vérifiable par `sha256sum --check --quiet docs/v2_16000/LIVRAISON.sha256`. Les journaux évolutifs sont exclus de ce dernier manifeste.
