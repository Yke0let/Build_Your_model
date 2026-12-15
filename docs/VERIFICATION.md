# Vérification indépendante des campagnes du 15 décembre 2026

## Reproduire le contrôle

Depuis la racine, avec les données et les sorties gelées locales, exécuter les commandes suivantes. Le script dépend uniquement de la bibliothèque standard Python. Il lit les fichiers par blocs pour les empreintes et ne désérialise aucun poids.

```bash
set -e
mkdir -p artifacts/verify
for run in recherche-v2 smoke-cpu verification-v2
do
  .venv-clean/bin/python scripts/validate_run.py --run-id "$run" > "artifacts/verify/$run.tmp" 2> "artifacts/verify/$run.log"
  mv "artifacts/verify/$run.tmp" "artifacts/verify/$run.json"
done
.venv-clean/bin/python -m pytest -q tests/test_validate_run.py
```

Un code de sortie non nul indique un contrôle refusé. Consulter le journal avant de réutiliser un ancien JSON. Les sept tests couvrent également les fichiers manquants ou modifiés, les doublons, les coûts manquants, les reprises, les UUID inconnus et les mesures impossibles.

## Résultat sur les fichiers présents

| Campagne | Entrées de la signature | Sorties d’étapes | Dont gelées | Tâches distinctes | Scénarios par pli et graine, total | Lignes de coûts |
|---|---:|---:|---:|---:|---:|---:|
| recherche-v2 | 55 | 1 072 | 722 | 204 | 344 | 1 376 |
| smoke-cpu | 55 | 229 | 155 | 31 | 66 | 264 |
| verification-v2 | 55 | 229 | 155 | 31 | 66 | 264 |

Les trois contrôles ont réussi. L’inventaire du script énumère les approches indépendamment du registre d’entraînement. Pour la recherche, 31 approches et 20 ablations donnent 51 tâches par couple de pli et de graine. Les 35 scénarios supplémentaires donnent 86 scénarios par couple. Les contrôles imposent chaque combinaison exacte, les quatre niveaux de coût du protocole, les budgets déclarés, les empreintes SHA-256 des fichiers, les liens du gel et les copies CSV des rapports.

L’étude longue couvre 41 variantes, deux graines et les deux années 2023 et 2024. Le contrôle retrouve 82 profils, 164 bilans appariés et 1 372 plis. Il vérifie 246 fichiers de modèles, prévisions et transactions, ainsi que les bornes temporelles consignées pour chaque pli.

## Reprise et attribution du calcul

Les 380 démarrages et 376 terminaisons de `recherche-v2` incluent quatre démarrages interrompus sans fin enregistrée et des tâches rejouées. Le décompte retient la dernière fin validée de chacun des 204 indices. L’écart entre les horodatages de fin des contrôles et de fin des réseaux atteint 315,106 s, interruption et reprise comprises, soit 2 330,6 tâches distinctes par heure. Le champ `networks.seconds` de 97,061 s mesure seulement la dernière invocation.

Le journal enregistre l’UUID physique. Chaque processus ne voit qu’une seule carte, localement désignée par `cuda:0`. Le rapprochement avec `artifacts/hpc/doctor.json` donne les valeurs suivantes. Les UUID complets figurent dans `artifacts/verify/recherche-v2.json`.

| L40S | Début de l’UUID | Tâches finales | Maximum des pics de tenseurs PyTorch par tâche (Mio) | Maximum d’utilisation échantillonné pendant le banc synthétique |
|---|---|---:|---:|---:|
| 0 | GPU-b9c074fa | 50 | 438,9 | 68 % |
| 1 | GPU-8c25fd28 | 51 | 443,5 | 57 % |
| 2 | GPU-c5f70e5b | 53 | 439,7 | 39 % |
| 3 | GPU-80e3a4c9 | 50 | 443,7 | 7 % |

La dernière colonne ne décrit pas l’utilisation pendant la campagne. Les maximums de mémoire du pilote relevés sur le banc synthétique atteignent respectivement 829, 829, 827 et 827 Mio. Le banc synthétique mesure à charge constante une accélération de 3,729 pour quatre tâches indépendantes et de 1,123 pour un seul entraînement distribué sur quatre cartes. Le script recalcule les médianes et les accélérations à partir des répétitions. Les échantillons d’utilisation ont été examinés séparément.

## Scanner CPU

La relecture des huit partitions 2023 a reproduit exactement les 26 colonnes du calcul monolithique sur 525 389 lignes à horizon 60. Les données M1 rechargées correspondent au tableau partagé. La concaténation suit l’ordre des partitions, puis les épisodes sont recalculés globalement et les types catégoriels harmonisés avant comparaison exacte. Aucun identifiant d’épisode n’a changé sur cet échantillon. Voir `artifacts/verify/scanner.log`.

Les médianes de trois répétitions après échauffement valent 1,496 s en série et 4,995 s à quatre processus, soit un rapport de 0,299. Les mesures englobent les échanges Parquet et le lancement du groupe de processus. Conserver ici le calcul séquentiel. Pour refaire les mesures sans remplacer celles du rapport, utiliser un dossier distinct.

```bash
CUDA_VISIBLE_DEVICES="" .venv-clean/bin/python -c 'from scripts.parite_scanner import compare; print(compare("artifacts/verify/scanner-replay"))'
```

## Limites

Ce contrôle vérifie la cohérence des manifestes locaux et la couverture du protocole de cette version. Il ne constitue pas une authentification indépendante de leur origine. Les empreintes des rapports portent sur les entrées externes déclarées, le gel, le générateur et les CSV. Une modification du protocole ou de l’inventaire doit faire évoluer les attentes explicites du script. Le contrôle ne réentraîne aucun modèle, ne juge pas la rentabilité et laisse la période de test réservée intacte.
