# Choix mesuré des lots d’inférence

Le banc compare 52 prédicteurs neuronaux du gel `recherche-v2` sur les 7 200 minutes du 1er au 5 janvier 2024 UTC, graine 42. Il inclut les vingt ablations et mesure séparément les deux têtes du GAN. Les cinq références tabulaires et les quatre consensus sont évalués dans [le contrôle de parité](PARITE_MODELES.md). Ils restent hors du chronométrage de ces réseaux.

## Exécution et reprise

Depuis la racine, utiliser l’environnement du projet avec les quatre L40S allouées. Chaque commande passe par le planificateur commun. Les deux campagnes peuvent être lancées en parallèle avec dix fils de calcul, trois processus CPU à deux fils et quatre processus GPU à un fil. Les UUID visibles et les réservations de cartes sont gérés par `vol25.hpc`.

```bash
export PYTHONPATH=scripts:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv-clean/bin/python scripts/banc_inference.py cpu
.venv-clean/bin/python scripts/banc_inference.py cuda
.venv-clean/bin/python scripts/banc_inference.py report
.venv-clean/bin/python -m pytest -q tests/test_banc_inference.py
```

Les étapes `cpu` et `cuda` peuvent être relancées après interruption. Le cache local du planificateur reprend chaque campagne par appareil et taille de lot. Les empreintes couvrent les sources, les scripts de parité et de rechargement, le manifeste gelé, le pli, la graine et les réglages. Les journaux dans `artifacts/banc_inference/{cpu,cuda}/journal.jsonl` contiennent les PID et les UUID. La vérification du gel s’applique à chaque fichier chargé. Le rapport refuse de combiner des campagnes de configurations différentes.

## Ce qui est mesuré

La grille comporte les lots 128, 256 et 512 sur CPU et 128, 256, 512 et 1 024 sur L40S. Chaque taille GPU est affectée à une carte exclusive. Une configuration exécute un passage complet d’échauffement puis trois passages chronométrés. Une synchronisation CUDA encadre chaque passage. La durée comprend la prédiction, le transfert des résultats vers le CPU et la calibration. Le chargement des poids et le transfert des entrées en mémoire de l’appareil précèdent la mesure. Le premier passage ne suppose aucune purge du cache disque. Les pics de mémoire mesurent le RSS du processus et les allocations PyTorch de la carte avec les poids résidents.

Les mesures portent sur le débit à chaud de cette inférence par lots. Elles ne quantifient ni l’entraînement, ni la latence d’une décision isolée, ni un gain distribué sur un réseau. Chaque lot GPU étant attribué à une seule carte, la comparaison reflète également les différences entre cartes et la charge du nœud. Aucun réglage retenu n’est appliqué au gel.

Pour chaque passage, le calcul confronte les trois probabilités calibrées et les signaux aux valeurs archivées à la même minute. La configuration est exclue si une classe maximale ou une alerte change, si l’écart absolu de probabilité dépasse 10⁻⁴ ou si l’écart entre répétitions et échauffement dépasse 10⁻⁷. Ces tolérances servent au banc. Elles ne modifient aucun seuil de décision. Le choix par modèle minimise la médiane des trois durées valides. Pour chaque famille, les durées des modèles sont additionnées par rang de répétition puis la médiane de ces trois sommes est minimisée. Une configuration de famille exige la stabilité de chacun de ses modèles. Sans solution admissible, le rapport inscrit `null`.

## Fichiers de preuve

Dans `artifacts/banc_inference/`, les fichiers `cpu.json` et `cuda.json` enregistrent les mesures individuelles et les maxima d’erreur, `families.json` les mesures agrégées et `best.json` les configurations retenues par famille et par modèle, ainsi que les exclusions. Le champ `speedup_vs_cpu256` rapporte la durée du passage CPU mesuré avec le lot 256 à celle de la configuration retenue. Le champ `cpu256_stable` précise si cette référence satisfait elle-même les contrôles. Un rapport de durées avec référence instable ne constitue pas une accélération à résultat équivalent.

## Résultats du pli mesuré

Parmi les 364 couples prédicteur et configuration, 347 passent les contrôles. Les trois lots CPU du LSTM dépassent la tolérance de probabilité avec un maximum de 0,001098. Le lot 128 sur L40S entraîne quatorze exclusions en fusion et en ablation, avec six alertes discordantes au total et un écart maximal de 0,000721. Les lots L40S de 256, 512 et 1 024 préservent toutes les alertes et les classes. Les répétitions d’une même configuration reproduisent exactement les probabilités de l’échauffement.

| Famille | Prédicteurs | Lot L40S retenu | Durée médiane cumulée en ms | Prévisions par seconde |
| --- | ---: | ---: | ---: | ---: |
| Séquences | 8 | 1 024 | 84,12 | 684 712 |
| Fusion | 4 | 1 024 | 23,55 | 1 223 100 |
| Ablations | 20 | 1 024 | 126,19 | 1 141 102 |
| Représentations | 9 | 1 024 | 96,44 | 671 920 |
| Vision | 5 | 1 024 | 52,80 | 681 853 |
| Langage | 3 | 1 024 | 22,77 | 948 784 |
| Graphes | 1 | 512 | 12,01 | 599 269 |
| GAN et témoin | 2 | 1 024 | 4,31 | 3 341 191 |

Chaque débit compte les 7 200 décisions multipliées par le nombre de prédicteurs. La sélection individuelle retient 47 lots de 1 024, quatre lots de 512 et un lot de 256, tous sur L40S. Les pics observés atteignent 1 281 Mio de RSS pour un processus CPU, 2 137 Mio pour un processus GPU et 316 Mio d’allocations PyTorch sur une carte. Le comportement sur d’autres dates, d’autres graines ou des machines différentes reste à vérifier avant un déploiement de ces réglages.
