# Couverture de la mission Volatility 25 (1s)

La source est le [cahier des charges local](../PROMPT_CODEX_VOLATILITY_25.md). L’état s’applique à la preuve citée. Une revue vérifie des propriétés du programme ou des résultats, sans valider un avantage économique. Les restrictions et travaux ouverts figurent en fin de tableau. Voir aussi le [carnet de reprise](ETAT.md) et le [registre chiffré par approche](REGISTRE.md).

## Lecture et affectations

La colonne équipe donne l’auteur principal puis le relecteur. C désigne la coordination, D l’agent data, Q l’agent quant et H l’agent hpc. A désigne catalogue, R review_results et V review_compute. Le coordinateur intègre les contributions et réserve les cartes. Les premières revues croisées se trouvent dans [REVUE_DATA](REVUE_DATA.md), [REVUE_HPC](REVUE_HPC.md) et [REVUE_QUANT](REVUE_QUANT.md). Les contrôles indépendants ultérieurs sont dans [CONTROLE_RESULTATS](CONTROLE_RESULTATS.md) et [VERIFICATION](VERIFICATION.md).

Les modules sont sous `src/vol25`, sauf les chemins commençant par `scripts/`. La colonne tests abrège `tests/test_NOM.py`. Les preuves partent de `artifacts/`, sauf les rapports dans `reports/` et les notes de ce dossier. Les configurations sont dans `configs/`. P désigne `protocole.json`, Dg `data.json`, E `events.json`, S `sim.json` et Hc `hpc.json`. Les commandes complètes figurent dans le [guide d’exécution](../README.md). R2 désigne `run --profile research --devices auto --run-id recherche-v2`, L `long`, A1 `python scripts/annuel.py`. Les numéros renvoient aux sections du cahier des charges.

| Source et demande | Équipe | Code et configuration | Exécution | Tests | Preuve et observation | État |
|---|---|---|---|---|---|---|
| 1, 2, 9 · inventaire, contrats, délégation, reprise | C / D Q H V | core, pipeline, P | doctor, resume | pipeline, validate_run | ETAT, verify, trois campagnes contrôlées | revu |
| 3.1–2 · symbole, Parquet, schémas, anomalies, provenance | D / Q | data, Dg | audit --root Data | data, review_quant | audit/manifest.json, 21 fichiers, 119 lacunes | revu |
| 3.3–4 · disponibilité, unités natives et agrégées | D / Q | data, Dg | audit, prepare | data, review_quant | DONNEES, 5 350 211 concordances, 2 386 barres non reconstructibles | revu |
| 3.4–5 · 21 unités isolées et réunies, sous-ensembles, formation | H D / Q R | data, longstudy, P | L | longstudy, review_quant | long/results.csv, 41 variantes y compris les fenêtres et seuils | revu |
| 3.5–6 · incrément, lacunes, troncature et modification du futur | D C / Q D | data, preparation, replay, P | prepare, replay | data, review_data, pipeline, etudes | data/causality.log, 89 268 minutes et 45 partitions | revu |
| 4 · pivot, confirmation, vitesse, accélération, faux départs, précurseurs | Q C / D | events, preparation, P E | prepare | events, review_data | prepared/catalogue.parquet et precurseurs.parquet, 46 259 et 185 036 lignes | revu |
| 1, 4 · filtres, historique avant pivot, navigation vers les cibles | A / V | scripts/catalogue.py, P | --export index.html | catalogue, scripts/browser_qa.py | catalogue/index.html, browser/results.json, six filtres, deux tailles d’écran | revu |
| 4 · hausse, baisse, neutre, ambiguïté, correction, censure, résolutions | Q / D | events, E P | prepare, python -m vol25.events | events, review_data | prepared/labels_{30,60,240}.parquet, 2 387 006 résolutions à 60 min | revu |
| 4 · cas difficiles et similaires, dédoublonnage, scanner témoin | Q C / D V | events, scripts/parite_scanner.py, E | prepare, parite_scanner.py | events, review_data | prepared/similar_failures.parquet, verify/scanner.log, 525 389 lignes identiques | revu |
| 5 · dix règles et échecs par sens | Q / C R | rules, evaluation, RuleConfig et P | R2, A1 | rules | recherche-v2/2024-01-01/42/failures.csv, résultats conservés | revu |
| 5 · fréquences, abstention, aléatoires, régressions et arbres | C H / Q R | supervised, economy, hpc_trees, P | R2, L | pipeline, review_quant, longstudy | recherche-v2/results.csv, long/paired.csv, quatre essais logistiques par pli | revu |
| 5 · huit réseaux sur OHLC, rendement et masque | C / D R | models, preparation, jobs, P | R2 | models, review_data | recherche-v2, 32 tâches de séquences hors fusions | revu |
| 5 · quatre fusions et vingt retraits, âge et disponibilité | C / D R | models, jobs, P | R2 | models, review_data | 96 tâches, normalisation ATR M15 commune même sans la branche M15 | revu |
| 5 · siamois, triplets, TS2Vec, AE, VAE, atypicité | D / H R | discovery, discovery_models, P | R2 | discovery, review_hpc | DECOUVERTE, anomalies.parquet dans les essais concernés | revu |
| 5 · voisins, K-means, HDBSCAN, GMM, inconnus, stabilité, exemples et incertitude | D / H R | discovery_families, P | R2, report | discovery, review_hpc | reports/recherche-v2/familles.csv et familles.png, références distinctes | revu |
| 5 · images, ResNet, EfficientNet, ViT, ConvLSTM, localisation YOLO | D / H | discovery_vision, P | R2 | discovery, review_hpc | DECOUVERTE, yolo/localization.json, cibles de localisation géométriques | revu |
| 5 · jetons BERT, GPT et LLaMA, graphe et génération GAN avec témoin | D / H | discovery_models, discovery_gan, P | R2 | discovery, review_hpc | DECOUVERTE, gan/gan_real_only.npy, architectures réduites | revu |
| 5 · vote, moyennes, empilement, gains marginaux, erreurs communes | C / R | supervised, evaluation, P | R2 | pipeline | consensus.joblib et prévisions par pli, 35 membres | revu |
| 1, 5 · probabilités, abstention, risque et incertitude en flux | C / R A | scripts/detecteur.py, P | detecteur.py --day et --seed | etudes, parite_modeles | detector/recherche-v2, 28 776 décisions avec répétitions, 727 alertes, aucun changement de signal du consensus | revu |
| 6.1–2 · protocole préalable, admissibilité, empreintes | C / Q | P, core, pipeline | sha256sum -c docs/PROTOCOLE.sha256 | pipeline, review_quant | PROTOCOLE, gel afcebab0…, exclusion de 2025 | revu |
| 6.3–4 · 10/3, 30/5, 45/5, long, reprise des poids et redémarrage | H / Q R V | longstudy, P | L | longstudy, review_quant | long/summary.json, 1 372 plis, 82 essais, 164 bilans | revu |
| 6.4 · sélection imbriquée, séparation, groupes, cibles mûres, calibration | C / H Q | validation, preparation, supervised, P | R2 | validation, review_hpc, review_quant | embargo 241 min, tripartition de la calibration, CONTROLE_RESULTATS | revu |
| 6.5 · interdit de test et journal du refus | C / R V | pipeline, P | evaluate --frozen artifacts/recherche-v2/frozen.json | pipeline | refusal.json, consumed=false | revu |
| 6.6 · million d’heures, permutations, décalage, fuite, signal implanté | C / H R | validation, P | controls, R2 | validation, review_hpc | recherche-v2/controls.json et real_controls.json, 78,92 % et 50,06 % | revu |
| 6.7 · appariement, rééchantillonnage, Holm, sensibilité | C H / Q R | validation, economy, P | L, R2 | validation, review_quant | long/paired.csv et final_review/annual.json, minimum ajusté 0,2706 | revu |
| 6 · courbes, calibration, rappel par épisode, avance, Brier, perte log | C / R | validation, report, P | report --run-id recherche-v2 | pipeline, validate_run | curves.json par pli, reports/recherche-v2/calibration.png | revu |
| 6 · sensibilité sur 90 jours, classement par sens et coûts | C / R | scripts/extension.py, EXTENSION.json | python scripts/extension.py | etudes, scripts/revue_extension.py | extension-90-v1/results.csv, 244 lignes, aucun double succès au coût doublé | revu |
| 6 · stabilité annuelle des poids de janvier et budget quotidien par sens | C / V | scripts/annuel.py, ANNUEL.json | A1 | etudes, controle_annuel | annuel-v1/results.csv, 312 bilans et 244 tests de perte, verify/annuel.json | revu |
| 6 · calendrier aléatoire avec barrières identiques | R / C | scripts/temoin_sorties.py, ANNUEL.json | python scripts/temoin_sorties.py | temoin_sorties | temoin_sorties/sensitivity.csv, 5 écarts sur 11 changent de signe | revu |
| 1, 6 · risques, recul, délai et motif de sortie | C / R | scripts/risque_annuel.py, ANNUEL.json | python scripts/risque_annuel.py | risque_annuel, scripts/revue_risque.py | risque_annuel/results.csv, aucun des 40 écarts quadratiques moyens sur les décisions résolues ne favorise les arbres | revu |
| 6 · seuil du consensus, quatre multiplicateurs, mêmes probabilités | V / C | scripts/seuils.py, artifacts/seuils/protocole.json | python scripts/seuils.py | seuils | seuils/results.csv et verify/seuils.log, 16 pertes nettes aux deux coûts | revu |
| 7 · simulateur lent et rapide, ordre, prix, contraintes, rejets, ticks, coûts | Q / H | sim, S P | R2, replay | sim, review_hpc | SIMULATION, trades.parquet, 1 376 mesures de coût | revu |
| 7 · confirmation, repli, invalidation, abstention, latence, bornes, 1 pour 10 | Q C / H R | sim, evaluation, S P | R2, A1 | sim, pipeline | results.csv, colonnes realized_ratio, ambiguous et expectancy | revu |
| 7 · Gymnasium, DQN, PPO discret et continu, SAC, gestion et incidents | Q / H | rl, rl_study, S P | python -m vol25.rl_study | rl, review_hpc | rl_recheck, journaux natifs et projection commune distincts | revu |
| 7 · prédictions chronologiques, expert causal, clonage, oracle isolé, AIRL | Q / H R | rl, rl_study, P | idem | rl, review_hpc | rl_recheck/parity.json, 16 bilans reproduits, 12 abstentions dans la projection | revu |
| 7 · démo et paper, parité opération par opération | C / R | replay, P | replay --mode paper et demo | pipeline, sim | paper.log, demo.log, 7 exécutions de la régression sur 7 200 décisions | revu |
| 7 · connecteurs et détection de flux périmé | D / Q | feeds, Dg | python -m vol25.feeds --minutes 1000 | feeds, review_quant | data/latency.json, chronométrage de la règle sur flux synthétique | testé sur exemple |
| 8 · inventaire, quotas, topologie, budgets et stockage | H / V | hpc, Hc | doctor | hpc | hpc/doctor.json, 32 cœurs et quatre L40S | revu |
| 8 · mémoire partagée, partitions, empreintes, concurrence | H C / Q V | hpc, longstudy, jobs, P Hc | L, R2, resume | hpc, longstudy, review_data | long/inputs, verify/scanner.log, séquentiel retenu pour le scanner | revu |
| 8 · répartition dynamique, OOM, reprise, calcul distribué, précision, compilation | H / V | hpc, hpc_train, Hc | benchmark --devices auto | hpc | hpc/benchmark.json, 3,73 fois pour tâches indépendantes, 1,12 pour DDP synthétique | revu |
| 8 · arbres, optimisation bornée, points de reprise | H C / D V | hpc_trees, models, supervised, P | R2, resume | hpc, models, review_data | CALCUL, verify/recherche-v2.json, reprise par époque ou essai | revu |
| 8 · réglages mesurés par famille à l’inférence | A / C | scripts/banc_inference.py, P | cpu, cuda, report | banc_inference | banc_inference/best.json, 347 choix admissibles sur 364, lot de 512 pour GNN et 1 024 pour les sept autres familles sur cette fenêtre | revu |
| 9 · parité CPU et GPU, rechargement de 61 prédicteurs | A / C R | scripts/parite_modeles.py, P | python scripts/parite_modeles.py | parite_modeles | parite_modeles/summary.json, 6 alertes discordantes sur CPU et aucune sur L40S au lot de 256 | revu |
| 9 · installation, panne, reprise et intégrité | C / V | requirements.lock, pyproject, pipeline | smoke-cpu, verification-v2, recherche-v2 | pipeline, validate_run | verify, 204 tâches uniques après interruption et reprise | revu |
| 9 · rapport, exports, galerie et navigation hors ligne | C / R V | report, scripts/browser_qa.py, P | report, browser_qa.py | validate_run | reports/recherche-v2, browser/results.json | revu |
| 9 · synthèse annuelle et registre des expériences | C / V pour les données | scripts/bilan.py et bilan.html, ANNUEL.json | python scripts/bilan.py | bilan, scripts/controle_bilan.py | reports/annuel-v1, browser/annuel.json, 78 scénarios interactifs | évalué sur historique |

## Restrictions et travaux ouverts

| Source | État | Justification et suite |
|---|---|---|
| 3, 7 · mai 2020, ticks, Ask, contrat et coûts monétaires | bloqué | Historique M1 à partir du 4 juin, métadonnées insuffisantes. Les calculs restent en unités de prix ou d’ATR. L’ordre précis des extrêmes ne peut pas être rétabli. |
| 5, 7 · images privées et démonstrations humaines | bloqué | Aucun fichier de ce type trouvé. Les études de voisinage et d’imitation reposent sur les données et politiques locales. |
| 6.5 · évaluation finale unique | bloqué | Aucun segment inédit attesté. Le refus est opérationnel. Un parcours autorisant une consommation effective reste à implémenter et vérifier sur un segment indépendant admissible. |
| 7 · suivi prospectif réel | bloqué | Aucun flux externe configuré et vérifié. Les adaptateurs locaux ne prouvent ni la comparabilité entre fournisseurs ni la faisabilité de ces coûts. |
| 8 · généralisation des gains de calcul | à faire | Les mesures DDP et de précision concernent un banc dédié. Les variantes de découverte, les arbres et les politiques reprennent à l’essai. Les plafonds de ressources ne constituent pas une isolation système stricte. |
