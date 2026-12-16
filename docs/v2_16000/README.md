# Volatility 25 (1s) · campagne unifiée V2 et V2.1

[Rapport HTML de recherche](../../reports/v2_16000/research/index.html) · [Synthèse complète](../../reports/v2_16000/research/SYNTHESE.md) · [Matrice](COUVERTURE.md) · [État de reprise](ETAT.md) · [Contrôle final](../../artifacts/v2_16000/controle/final.json)

## Ce que disent les données locales

La convention de travail est **plus de 16 000 unités de prix affiché**. Le point MT5, le pas négociable, les côtés Bid/Ask et le coût réellement subi ne sont pas certifiés. Les données M1 ne permettent pas une estimation monétaire. Aucune connexion au courtier. Aucun ordre réel.

Du 4 juin 2020 à fin 2024, 308 grandes jambes ont dépassé le seuil sur les hauts et bas M1 au niveau de retournement de 8 000. Parmi ces seules jambes, 112 conservaient plus de 16 000 après confirmation puis exécution différée. Ce dénominateur sélectionné après coup exclut les fausses alertes. En repartant de toutes les minutes possibles, les fenêtres d’entrée gagnantes se regroupent en **94 épisodes de hausse et 101 de baisse**. En fusionnant les recouvrements des deux sens, il reste **69 groupes temporels**. Aucune de ces conventions ne garantit l’indépendance statistique. Les 413 fenêtres du choix maximal sans recouvrement peuvent découper une tendance en plusieurs occasions.

Les périodes de développement 2023 et 2024 avaient déjà été explorées. La [synthèse V1](../../reports/annuel-v1/SYNTHESE.md) constate 0 combinaison sur 156 bénéficiaire dans les deux années au coût de 0,1 ATR. Cette fois le coût simulé est 100 unités de prix par aller-retour et la cible a changé. Les comparaisons directes utilisent des témoins réentraînés sur la cible V2 aux mêmes dates.

| Pli et graine | Entrées | Franchissements en position | Liquidations nettes > 16 000 | Net par jour | Fraction nette moyenne du potentiel admissible |
|---|---:|---:|---:|---:|---:|
| 2023 · 42 | 87 | 13 | 5 | −789,53 | 46,5 % |
| 2023 · 137 | 87 | 14 | 5 | −784,33 | 41,3 % |
| 2024 · 42 | 88 | 14 | 10 | −374,39 | 65,9 % |
| 2024 · 137 | 78 | 15 | 5 | −646,73 | 40,9 % |

La fraction est la moyenne des rapports net / excursion maximale pour les entrées du consensus dont le potentiel au stop ou à 14 jours dépasse 16 000. Le net journalier tient compte de toutes les entrées et des jours inactifs. Aucun des quatre bilans du consensus n’est positif, même avant frais. Les deux graines partagent les mêmes dates.

Un exemple du [lecteur H4](../../reports/v2_16000/research/index.html) illustre l’écart entre potentiel et résultat. Le 31 juillet 2023 à 01 h 40 UTC, le consensus de graine 42 entre à la baisse à 491 975,70. Le seuil depuis l’entrée est dépassé le 2 août à 03 h 07. L’invalidation le 7 août à 11 h 08 laisse −8 100 net. Sur les mêmes entrées, le maintien contre l’objectif fixe coûte 58 356,23 et 78 725,39 en 2023. Il apporte 97 729,07 avec la graine 42 en 2024 et coûte 87 241,23 avec la graine 137. Ces chiffres ne justifient aucune sortie universelle.

**Prédiction.** Sur les huit cellules année × graine × sens, moyenne arithmétique sans pondération, Brier de 0,2152 pour la fréquence, 0,2615 pour le consensus, 0,2597 avec les voisins, 0,2433 sans calibration. Un Brier plus bas est préférable. Le bloc baissier de calibration 2023 ne comporte qu’un succès sur 573 points retenus. Aucun gain significatif face à la fréquence dans les [comparaisons neuronales par blocs](../../artifacts/v2_16000/neural_tests/research/paired_brier.csv). Parmi 320 comparaisons complémentaires, deux différences face à la sonde de la même représentation passent Holm, sans apporter de supériorité face à la fréquence.

**Économie.** Sur 105 scénarios, les dix règles de bougies et le témoin logistique v1_32 ont un net positif sur les deux années pour les deux graines. Les graines des règles déterministes ne donnent aucune réplication indépendante. Aucun de ces onze scénarios ne bat son calendrier apparié après correction. Les 20 écarts significatifs sur 978 tests concernent des politiques déficitaires. Les valeurs corrigées proches de 0,049 correspondent au plancher empirique de 20 000 tirages avant correction. La granularité est insuffisante pour interpréter finement ces valeurs limites. Les calendriers appariés conditionnent les durées réalisées et peuvent conserver certaines opérations en cas d’interruption.

**Contrôle complémentaire après lecture des résultats.** Le [tirage du sens des alertes](../../artifacts/v2_16000/directions/research/summary.csv) conserve la minute de chaque alerte, remplace sa direction par un tirage équiprobable, puis réapplique latence, position unique, invalidation, horizon et frais. 256 répétitions par série pour 32 séries, soit 8 192 simulations. Les variantes déterministes sont testées une seule fois par année. La proportion de bilans positifs pour le calendrier des cassures vaut environ 72 % en 2023 et 93 % en 2024. Les colonnes d’exposition et de nombres de transactions montrent ce qui varie. Ces proportions descriptives ne sont pas des probabilités de profit futur. Le critère économique initial est conservé.

**Sensibilité TS2Vec.** L’objectif auto-supervisé initial contraste des vues d’une même fenêtre et peut opposer d’autres fenêtres appartenant à une même impulsion. Le [contrôle supplémentaire](../../artifacts/v2_16000/ts2vec_groups/research/sensitivity.csv) retire ces négatifs quand un groupe d’entraînement est commun dans au moins un sens. Même calendrier et même budget. Ce changement fait varier 54 654 décisions TS2Vec sur les quatre essais. Le Brier moyen passe de 0,265009 à 0,264620, avec amélioration dans trois des huit cellules seulement. Le calcul reste extérieur aux décisions économiques et au gel du consensus.

**Limites.** Les 98 interruptions et la fin de l’observation censurent les suivis incomplets. L’estimation d’incidence repose sur un suivi potentiellement informatif. La cohorte de contrôle ne comprend que 60 origines distantes de 28 jours sur l’historique, 14 sur chaque année de test. Le lecteur choisit ses passages dans un catalogue rétrospectif. La collecte humaine, distincte, n’a fourni aucune démonstration authentifiée. Les compressions neuronales, les budgets, les écarts de précision numérique et la cadence de 15 minutes sont détaillés dans [RESEAUX](RESEAUX.md). L’[audit d’exécution](PORTEFEUILLE.md) décrit les prix aux trous et les bornes OHLC. 2025 demeure exclue, même pour terminer une position ou une étiquette de décembre 2024.

## Reprise vérifiée depuis la racine

La CLI locale V2 se lance dans le paquet existant par `python -m vol25.v2`. Ce point d’entrée séparé préserve les empreintes de la CLI V1 et des configurations antérieures. Le lanceur charge le même environnement, borne les bibliothèques numériques et place les fichiers temporaires dans le projet. Les chemins comportent des espaces.

```bash
cd '/home/31940242/AI FOR SCIENCE/PERSONAL'
source scripts/v2_env.sh
sha256sum --check --quiet artifacts/v2_16000/avant.sha256
sha256sum --check docs/v2_16000/protocole.sha256
tail -n 4 artifacts/v2_16000/research/journal.jsonl
ls -la artifacts/v2_16000/research/.checkpoints
ps -eo pid,etime,comm,args | grep -E '[p]ython -m vol25[.]v2 '
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

Après vérification qu’aucun calcul du profil n’est actif, reprendre avec la commande suivante. La présence du fichier de verrou après la fin est normale. Le verrou système exclusif est libéré par le processus.

```bash
bash scripts/v2_batch.sh resume --profile research
```

Le mode détaché hors Slurm est `bash scripts/v2_batch.sh --detach resume --profile research`. L’utiliser seul, dans l’allocation encore valide. Les journaux uniques et leurs PID sont dans `artifacts/v2_16000/logs/`. Sous Slurm, utiliser le lanceur au premier plan dans le job alloué. Aucune installation de Slurm détectée sur ce nœud.

## Reproduction des deux profils et des contrôles

Les empreintes avant modification restent la référence. Les fichiers historiques se trouvent sous `Data/deriv_mt5_parquet`. Ne jamais effacer les points de reprise pour forcer un nouveau calcul. Les commandes ci-dessous utilisent les résultats compatibles. Les deux premiers diagnostics préliminaires ne sont recalculés que si absents.

```bash
source scripts/v2_env.sh
(
  cd V25_LAB_16000
  python -m unittest discover -s tests -v
  python -m vol25_v21.demo --workers 2
  python -m vol25_v21.demo --workers 2 --null
)
CUDA_VISIBLE_DEVICES="" python -m pytest tests -q -o cache_dir=artifacts/v2_16000/cache/pytest
test -s artifacts/v2_16000/pivots/summary.json || python -m vol25.v2.pivots
test -s artifacts/v2_16000/faisabilite/summary.json || python -m vol25.v2.passage
bash scripts/v2_batch.sh run --profile smoke
bash scripts/v2_batch.sh run --profile research
```

Pour cibler une étape, les actions dans l’ordre sont `audit`, `catalogue`, `prepare`, `reference`, `train` (ou `networks` puis `tabular`), `predict`, `replay`, `evaluate`, `report`. Par exemple `bash scripts/v2_batch.sh evaluate --profile research`. Une étape isolée suppose ses dépendances déjà réalisées. Le parcours complet valide les entrées et les sorties de chaque étape. Le profil réduit se termine avant avril 2022. Le profil de recherche prédit chaque minute des deux années à partir des plis purgés. Les sorties sont dans `artifacts/v2_16000/{smoke,research}/` et `reports/v2_16000/{smoke,research}/`.

Les annexes de contrôle et les graphiques tabulaires sont produits en dehors des dossiers scellés. Pour réexécuter les contrôles sans modifier les calculs principaux, après les vérifications préalables ci-dessus, lancer depuis la racine les commandes suivantes.

```bash
source scripts/v2_env.sh
CUDA_VISIBLE_DEVICES="" python -m vol25.v2.controls
CUDA_VISIBLE_DEVICES="" python scripts/v2_exemples.py
CUDA_VISIBLE_DEVICES="" python tests/v2/test_runner.py
CUDA_VISIBLE_DEVICES="" python tests/v2/test_portfolio_blind.py
for profile in smoke research
do
  bash scripts/v2_batch.sh resume --profile "$profile"
  bash scripts/v2_batch.sh prospective --profile "$profile"
  python scripts/v2_ts2vec.py --profile "$profile"
  CUDA_VISIBLE_DEVICES="" python -m vol25.v2.tab_review --profile "$profile"
  CUDA_VISIBLE_DEVICES="" python -m vol25.v2.directions --profile "$profile"
  CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_audit.py "$profile"
  CUDA_VISIBLE_DEVICES="" python tests/v2/test_neural_brier.py "$profile"
  CUDA_VISIBLE_DEVICES="" python tests/v2/test_portfolio.py --profile "$profile"
  PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers" .venv-qa/bin/python scripts/v2_browser.py "$profile"
done
CUDA_VISIBLE_DEVICES="" python scripts/v2_verify.py
ruff check src/vol25/v2 tests/v2 scripts/v2_*.py
```

Le contrôle final exige une reprise où toutes les étapes étaient déjà valides. En cas de réparation effective d’une étape, vérifier sa sortie et exécuter une seconde fois `resume` après la fin du calcul. Le test d’interruption crée un répertoire temporaire distinct sous `controle/`. Le journal contient volontairement une interruption. Les archives et les poids ne sont pas des sources de données à déverrouiller.

## Gel prospectif

Le [manifeste prospectif](../../artifacts/v2_16000/research/prospective.json) conserve l’identité du consensus prédéfini du dernier pli, graine 42, les poids, le code, les seuils et la calibration. Le choix de la première graine est mécanique. Les 526 903 décisions de 2024 sont reconstruites à partir des sorties brutes archivées, avec zéro écart. Ce contrôle vérifie la composition des prévisions. Le rechargement des modèles est vérifié séparément sur échantillon. Le gel ne transforme aucune année explorée en test indépendant.

La commande `prospective` n’ouvre aucune nouvelle période et maintient `consumed=false`. Un test prospectif exigerait un historique inédit attesté postérieur au gel, un périmètre explicitement autorisé, le contrôle des conditions de cotation et une fenêtre fixée avant observation. Conserver le critère journalier défini dans [DECISIONS](DECISIONS.md), la même convention d’entrée et les mêmes comparateurs. Aucune rentabilité n’est établie.
