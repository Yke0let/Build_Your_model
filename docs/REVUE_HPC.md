# Revue indépendante du temps, de la simulation, du RL et de la découverte

Le responsable du calcul a relu les modules de validation et d'appariement du coordinateur, le simulateur et le RL de l'agent quantitatif, ainsi que les représentations et variantes de découverte de l'agent données. Les corrections de ces composants ont été transmises à leurs auteurs. Les contrôles indépendants figurent dans `tests/test_review_hpc.py`. L'étude longue et les composants de calcul sont mes propres contributions. Leurs contrôles d'intégration sont décrits séparément.

## Résultats des revues croisées

| Module | Anomalie ou risque | Correction vérifiée |
|---|---|---|
| `validation.split` | Retirer les groupes lus dans les résultats du bloc de test rendait l'entraînement dépendant du futur. | La purge utilise les identifiants confirmés dans la marge antérieure, avec vérification de la date de résolution. Le bloc de prévision conserve tous les instants. |
| `validation.controls` | Une normalisation calculée sur la série entière pouvait utiliser le futur. | Le modèle de contrôle estime ses statistiques sur le préfixe d'apprentissage. Le témoin implanté sur rendements réels reçoit une échelle estimée sur le premier tiers de la série. Les permutations et décalages sont des témoins artificiels. |
| `economy.long_pair` | Chaque fichier de transactions contient deux années. La première décision de l'année utilise la barre de la veille. | Filtrage de la bonne année, ajout de la minute de contexte, retrait de la colonne journalière de contexte avant comparaison. Les 164 gains nets journaliers ont été rapprochés du bilan de simulation. |
| `sim.simulate` | Un arrondi au tick après remplissage pouvait dépasser le prix limite sur repli. | La limite est arrondie dans le sens protecteur avant le test de franchissement. Vérifié sur achat et vente avec tick de 0,2 et repli de 0,25. |
| `sim.diagnostics` | Une sortie à minuit appartient à la bougie qui vient de se terminer. | Le jour de la liquidation est calculé à partir de la fin exclusive moins une seconde. |
| `rl.Market` | Une petite augmentation continue de taille pouvait remettre à zéro le délai de sortie. | Le compteur est conservé et la base actualisée selon le poids des tranches. Une augmentation de 0,001 par minute sur prix constant se termine après 60 minutes d'exposition. |
| `discovery_models`, `discovery_families` | À 92 minutes d'écart, la première observation de la nouvelle séquence peut encore appartenir au dernier horizon de résolution. Un épisode connecté peut durer davantage. | La séparation minimale passe à 93 minutes avec délai d'entrée. L'identifiant de l'épisode est également exclu des paires supervisées et de l'index des exemples. Une répétition à 120 minutes ne crée pas de nouveau voisin. |
| `discovery_vision` | Des observations manquantes étaient dessinées comme des chandeliers ordinaires. | Le masque retire les observations invalides du cadrage et des pixels. Une rupture annotée exige deux observations valides. |

## Tests supplémentaires et limites

- Dans une barre touchant les deux barrières, la convention pessimiste produit −1,1 ATR. Les trois cotations ordonnées de test au même horodatage, avec franchissement favorable en premier, donnent +1,9 ATR. La simulation Python et la version compilée coïncident sur cette transaction.
- Le test RL modifie les prix à compter de la troisième barre. L'observation initiale et celle de l'étape précédente restent identiques. Le premier signal attend la minute d'exécution imposée. Le contrôle de sortie sur augmentation continue couvre un cas où l'âge de position risquait de ne jamais atteindre son maximum.
- Pour GPT et LLaMA compacts, modifier les jetons à partir de l'indice 12 laisse identiques les représentations des douze premiers jetons. Pour chacune des 19 méthodes du registre de découverte, le traitement isolé de la première fenêtre est comparé à son traitement en présence de fenêtres futures perturbées. Les sorties du réseau figé ou ses représentations sont inchangées aux tolérances du test.
- Ces essais de réseau n'établissent pas la qualité statistique des prévisions. La classification des situations atypiques, les associations de groupes et le contrôle des voisins dépendent aussi des objets ajustés sur l'apprentissage. Les tests de l'auteur vérifient séparément la sérialisation. Une distance d'encodage ne se convertit pas directement en probabilité de réussite.
- Les politiques RL disposent d'un portefeuille propre avec exposition et protection variables. La comparaison commune projette les expositions souhaitées en signaux directionnels et applique la même convention de sortie que les autres méthodes. Les deux séries de performances répondent à des questions différentes. Le sens d'un signal HOLD dépend du portefeuille interne de l'agent. Une récompense IRL élevée ne constitue pas une preuve de rendement net positif.
- Les calendriers appariés préservent des durées réalisées et des tailles de position. Ils servent à la comparaison rétrospective. Une entrée en conditions réelles ne pourrait pas connaître cette durée future.

## Contrôle de l'intégration de l'étude longue

Le module d'étude longue a été exécuté une première fois puis relancé par le coordinateur via la CLI. Pour la campagne de version `5fc3850fe6ef5691`, le contrôle des sorties a couvert 82 profils et 1 372 plis. Les 86 287 944 prévisions sont les mêmes minutes réutilisées par plusieurs variantes. Elles ne fournissent pas autant d'observations indépendantes. Les dates de décision sont croissantes et uniques par variante, toutes antérieures à 2025. Les probabilités sont normalisées. Toutes les dates de résolution maximales des plis précèdent leur borne d'entraînement. Les blocs observés sont contigus. Le contrôle a retrouvé le sens signé de chaque transaction dans les prévisions sauvegardées, puis vérifié les dates de décision, de remplissage et de liquidation des 243 017 transactions simulées et leur total net.

L'appariement des 164 bilans annuels avec `paired.csv` est univoque. Les différences entre gain net et référence aléatoire correspondent aux différences journalières publiées à moins de 10⁻⁹ près. La plus petite valeur de p après Holm est 0,270586. Les prévisions et les signaux complets du profil 45/5 sont identiques entre les deux exécutions pour les graines 42 et 137. La trace `artifacts/hpc/annual_review.log` comprend aussi des avertissements de dépréciation de pandas dus à l'emploi d'un argument positionnel dans la commande ponctuelle de vérification.

L'outil optionnel de réconciliation des diagnostics a initialement rencontré une divergence de type pandas sur la colonne catégorielle vide des quatre périodes d'abstention totale. Ce contrôle a échoué avant toute écriture. Le coordinateur a repris la correction et relancé l'étude complète. La vérification des 164 bilans utilise les résultats de cette réexécution.

## Exécution

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= .venv/bin/python -m pytest -q tests/test_review_hpc.py tests/test_hpc.py tests/test_longstudy.py tests/test_validation.py tests/test_sim.py tests/test_rl.py tests/test_discovery.py
```

La suite groupée donne **81 tests réussis en 24,48 secondes** sur CPU, voir `artifacts/hpc/combined-review.log`. La suite des trois fichiers produits par ce lot donne 36 contrôles réussis dans `artifacts/hpc/review.log`. Les tests sont inclus dans la suite globale. Aucune connexion externe et aucun ordre réel ne sont requis.
