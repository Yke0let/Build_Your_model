# Registre des méthodes exécutées

Lecture complémentaire de la [matrice](COUVERTURE.md). Chaque ligne du parcours de cinq jours réunit deux périodes et deux graines. Les autres colonnes sont les **nets moyens par graine en ATR** sur la période indiquée au coût de 0,1 ATR par transaction. Une répétition par graine ne crée pas une nouvelle observation du marché. Un tiret indique une comparaison absente. Un zéro avec zéro transaction est une abstention.

La colonne rapide indique la présence dans le parcours CPU de juillet 2022. Les vingt retraits supplémentaires sont des réentraînements du parcours de recherche. Les lignes de politiques n’ont qu’une année de comparaison longue, 2024, après apprentissage en 2023. Leurs prévisions logistiques d’entrée sont mises à jour chronologiquement, tandis que les autres méthodes annuelles conservent les poids de janvier.

Les trajectoires de janvier et l’extension de 90 jours sont incluses dans les années complètes. Leurs résultats ne s’additionnent pas. Les variantes d’entrée sont conditionnées par le consensus. Le témoin de durée identique est attaché à chaque simulation. Les 41 configurations de la [référence progressive](LONG.md) figurent séparément dans [les 164 bilans](../reports/recherche-v2/long_results.csv).

| Groupe | Identifiant | Rapide | Bilans 5 j | 90 j 2023 | 90 j 2024 | 2023 | 2024 |
|---|---|:---:|---:|---:|---:|---:|---:|
| Références | `frequency` | oui | 4 | 0,00 | 0,00 | 0,00 | 0,00 |
| Références | `logit` | oui | 4 | −32,45 | −13,81 | −96,60 | −76,04 |
| Références | `forest` | oui | 4 | −20,95 | −13,25 | −59,67 | −26,71 |
| Références | `xgboost` | oui | 4 | −50,10 | −1,16 | −179,24 | 1,41 |
| Références | `lightgbm` | oui | 4 | 5,17 | −22,97 | 7,16 | −33,19 |
| Séquences | `cnn` | oui | 4 | −25,80 | −16,34 | −93,81 | −113,65 |
| Séquences | `tcn` | oui | 4 | −38,22 | −8,23 | −97,11 | −63,13 |
| Séquences | `lstm` | oui | 4 | −3,76 | −1,67 | −57,75 | −25,70 |
| Séquences | `gru` | oui | 4 | −33,40 | −4,75 | −121,28 | −40,37 |
| Séquences | `transformer` | oui | 4 | −2,77 | −11,84 | −40,77 | −53,12 |
| Séquences | `patchtst` | oui | 4 | −24,86 | −13,78 | −72,00 | −183,07 |
| Séquences | `tft` | oui | 4 | −15,74 | −20,66 | −53,39 | −63,15 |
| Séquences | `mamba` | oui | 4 | −49,72 | −17,19 | −217,40 | −45,74 |
| Fusion | `concat` | oui | 4 | −23,23 | −10,73 | −125,59 | −21,04 |
| Fusion | `weighted` | oui | 4 | −10,91 | −12,82 | −50,69 | −92,57 |
| Fusion | `branches` | oui | 4 | −47,89 | −18,89 | −178,86 | −76,00 |
| Fusion | `cross` | oui | 4 | −9,01 | −16,78 | −30,22 | −77,94 |
| Ablation | `concat_no_M1` | — | 4 | −22,98 | −9,13 | −119,48 | −18,84 |
| Ablation | `concat_no_M5` | — | 4 | −14,40 | −9,72 | −91,29 | −18,59 |
| Ablation | `concat_no_M15` | — | 4 | −25,92 | 5,10 | −131,31 | −16,01 |
| Ablation | `concat_no_H1` | — | 4 | −23,37 | −1,44 | −64,27 | −67,47 |
| Ablation | `concat_no_H4` | — | 4 | −46,17 | −37,28 | −188,53 | −66,35 |
| Ablation | `weighted_no_M1` | — | 4 | −9,41 | −20,64 | −46,17 | −88,10 |
| Ablation | `weighted_no_M5` | — | 4 | −8,75 | −4,06 | −57,06 | −36,02 |
| Ablation | `weighted_no_M15` | — | 4 | −19,83 | 16,03 | −74,90 | 22,04 |
| Ablation | `weighted_no_H1` | — | 4 | −28,09 | −24,07 | −107,06 | −122,91 |
| Ablation | `weighted_no_H4` | — | 4 | 17,70 | −19,91 | −47,75 | −44,53 |
| Ablation | `branches_no_M1` | — | 4 | −31,49 | −13,73 | −132,67 | −59,94 |
| Ablation | `branches_no_M5` | — | 4 | −21,39 | −15,68 | −122,82 | −90,59 |
| Ablation | `branches_no_M15` | — | 4 | −21,57 | −14,05 | −102,70 | −69,62 |
| Ablation | `branches_no_H1` | — | 4 | −26,15 | −14,75 | −77,71 | −154,70 |
| Ablation | `branches_no_H4` | — | 4 | −31,40 | −43,54 | −184,37 | −126,07 |
| Ablation | `cross_no_M1` | — | 4 | −7,26 | −11,87 | −30,25 | −37,89 |
| Ablation | `cross_no_M5` | — | 4 | −1,12 | −9,79 | −9,22 | −70,31 |
| Ablation | `cross_no_M15` | — | 4 | −0,86 | −19,18 | −93,18 | −46,41 |
| Ablation | `cross_no_H1` | — | 4 | −0,79 | −9,74 | −39,21 | −67,45 |
| Ablation | `cross_no_H4` | — | 4 | −7,70 | −12,25 | −117,72 | −39,96 |
| Représentations | `siamese` | oui | 4 | −17,38 | 4,30 | −121,08 | −38,36 |
| Représentations | `triplet` | oui | 4 | −79,96 | −34,01 | −253,70 | −133,94 |
| Représentations | `ts2vec` | oui | 4 | −21,23 | −7,04 | −43,29 | −69,50 |
| Représentations | `ae` | oui | 4 | −24,41 | −8,35 | −114,17 | −58,74 |
| Représentations | `vae` | oui | 4 | −68,28 | −1,81 | −256,18 | −22,84 |
| Voisinage et groupes | `knn` | oui | 4 | −40,63 | −8,99 | −134,91 | −46,21 |
| Voisinage et groupes | `kmeans` | oui | 4 | 0,00 | −0,55 | 0,00 | −1,08 |
| Voisinage et groupes | `hdbscan` | oui | 4 | −8,74 | −0,21 | −18,01 | −9,83 |
| Voisinage et groupes | `gmm` | oui | 4 | 0,00 | −4,39 | 0,00 | −6,04 |
| Images | `resnet` | oui | 4 | −19,56 | −59,34 | −100,60 | −146,98 |
| Images | `efficientnet` | oui | 4 | −63,19 | −38,45 | −165,47 | −85,70 |
| Images | `vit` | oui | 4 | −48,19 | −23,40 | −139,45 | −51,12 |
| Images | `convlstm` | oui | 4 | −86,57 | −43,37 | −315,02 | −229,92 |
| Images | `yolo` | oui | 4 | −67,90 | −36,55 | −191,68 | −156,12 |
| Jetons | `bert` | oui | 4 | −15,79 | −1,76 | −99,53 | −32,40 |
| Jetons | `gpt` | oui | 4 | −40,78 | −27,74 | −145,54 | −124,47 |
| Jetons | `llama` | oui | 4 | −57,71 | −21,88 | −189,21 | −131,85 |
| Graphe et génération | `gnn` | oui | 4 | −49,99 | −11,53 | −204,40 | −22,70 |
| Graphe et génération | `gan` | oui | 4 | −63,20 | −33,89 | −278,14 | −119,17 |
| Graphe et génération | `gan_real_only` | oui | 4 | −67,70 | −16,28 | −182,59 | −166,44 |
| Combinaison | `stacking` | oui | 4 | −12,08 | −19,92 | −66,80 | −67,77 |
| Exécution | `entry_confirmation` | oui | 4 | — | — | −74,11 | −68,31 |
| Exécution | `entry_pullback` | oui | 4 | — | — | −75,05 | −58,84 |
| Exécution | `entry_invalidation` | oui | 4 | — | — | −73,15 | −66,75 |
| Exécution | `entry_abstain` | oui | 4 | — | — | 0,00 | 0,00 |
| Exécution | `upper_bound` | oui | 4 | — | — | −66,80 | −67,77 |
| Exécution | `ratio_10` | oui | 4 | — | — | −69,35 | −70,37 |
| Exécution | `delayed` | oui | 4 | — | — | −80,51 | −57,23 |
| Combinaison | `mean` | oui | 4 | −19,14 | −11,24 | −67,20 | −29,90 |
| Combinaison | `weighted_mean` | oui | 4 | −11,76 | −13,34 | −60,98 | −58,63 |
| Combinaison | `vote` | oui | 4 | −15,50 | −0,56 | −64,18 | 4,19 |
| Chandeliers | `rule_body` | oui | 4 | — | — | −1 074,99 | −1 073,34 |
| Chandeliers | `rule_wick` | oui | 4 | — | — | −1 176,13 | −822,06 |
| Chandeliers | `rule_engulfing` | oui | 4 | — | — | −1 177,57 | −965,73 |
| Chandeliers | `rule_tweezers` | oui | 4 | — | — | −949,44 | −991,36 |
| Chandeliers | `rule_double_w_m` | oui | 4 | — | — | −308,42 | −401,27 |
| Chandeliers | `rule_rejection` | oui | 4 | — | — | −856,83 | −823,32 |
| Chandeliers | `rule_compression` | oui | 4 | — | — | −84,59 | −67,98 |
| Chandeliers | `rule_breakout` | oui | 4 | — | — | −911,36 | −989,14 |
| Chandeliers | `rule_momentum` | oui | 4 | — | — | −1 209,19 | −939,17 |
| Chandeliers | `rule_mean_reversion` | oui | 4 | — | — | −919,51 | −943,95 |
| Politiques | `rl_same_signal_rule` | oui | 4 | — | — | — | −116,23 |
| Politiques | `rl_bc` | oui | 4 | — | — | — | 0,00 |
| Politiques | `rl_bc_oracle_train_only` | oui | 4 | — | — | — | 0,00 |
| Politiques | `rl_dqn` | oui | 4 | — | — | — | −269,29 |
| Politiques | `rl_ppo` | oui | 4 | — | — | — | 0,00 |
| Politiques | `rl_ppo_cont` | oui | 4 | — | — | — | −491,73 |
| Politiques | `rl_sac` | oui | 4 | — | — | — | 0,00 |
| Politiques | `rl_airl` | oui | 4 | — | — | — | 0,00 |
