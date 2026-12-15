# Relecture des modèles gelés sur CPU et L40S

Le contrôle concerne `artifacts/recherche-v2`. Il couvre les décisions disponibles du 1er au 5 janvier UTC en 2023 (7 188 minutes) et en 2024 (7 200 minutes), chacune avec les graines 42 et 137. Les 61 prédicteurs comprennent 20 ablations, quatre consensus et le témoin GAN entraîné sur les seuls exemples réels. Le total de 1 755 336 prévisions compte chaque couple modèle et minute pour chaque graine. Les deux graines partagent les mêmes dates.

## Reproduire

Depuis la racine, sur une L40S libre, exécuter les commandes suivantes.

```bash
export PYTHONPATH=scripts:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 .venv-clean/bin/python scripts/parite_modeles.py
.venv-clean/bin/python -m pytest tests/test_parite_modeles.py -q
.venv-clean/bin/ruff check scripts/parite_modeles.py tests/test_parite_modeles.py
```

Pour répartir les calculs dans le temps, exécuter le script avec `--mode cpu`, puis `--mode resume-gpu` quand la carte est disponible. Le mode `--mode report` reconstruit le bilan à partir des huit archives NPZ locales. Réserver ce dernier mode aux archives issues de la même exécution. Les fichiers produits vont dans `artifacts/parite_modeles/`.

## Protocole et contrôles

Le script vérifie par SHA-256 les tableaux d’entrée, les horodatages, les seuils, les poids, les calibrateurs et les prévisions de référence au moyen du manifeste gelé. Il recharge un `Detector` distinct par bloc, graine et appareil. La fonction `extension.forecasts` rejoue les prévisions sur les entrées déjà préparées, par lots de 256. Les modèles tabulaires et la calibration s’exécutent sur CPU dans les deux configurations. La comparaison porte sur les résultats après rechargement et inclut les effets de l’appareil et du découpage en lots. Elle ne mesure pas séparément l’effet de la sérialisation. Le flux de bougies et le coût d’exécution des ordres sont hors de ce contrôle.

Chaque tableau doit avoir trois colonnes finies entre 0 et 1 dans l’ordre baisse, neutre, hausse. La somme par ligne doit valoir 1 à 10⁻⁷ près. Les alertes utilisent le maximum des deux probabilités directionnelles, strictement supérieur au seuil gelé, et un ATR M15 positif. Une égalité entre les probabilités directionnelles donne zéro. Le script recalcule aussi toutes les alertes de référence et échoue si elles ne correspondent pas aux valeurs enregistrées. Aucune cible future ne sert à ajuster le calcul.

Dans `detail.csv`, chacune des 244 lignes décrit un prédicteur pour une date de départ et une graine. Les suffixes `cpu_ref`, `cuda_ref` et `cpu_cuda` indiquent les deux sorties comparées. La moyenne absolue porte sur les trois probabilités par minute. La colonne `over_1e-6` compte les minutes dont au moins une probabilité diffère de plus de 10⁻⁶. Ce repère descriptif ne détermine aucune alerte. `changed` compte les désaccords de signal et `argmax` les différences de classe la plus probable. Le fichier `summary.json` agrège ces mesures par famille, pondérées par le nombre de prévisions. Les cas où le signal change figurent dans `divergences.csv`, avec le seuil et les probabilités directionnelles. `inference.json` consigne l’environnement et les temps de rechargement et de calcul.

## Mesures obtenues

| Comparaison | Écart moyen absolu | Écart maximal | Minutes au-delà de 10⁻⁶ | Changements de classe | Désaccords d’alerte |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU et gel | 2,043 × 10⁻⁶ | 0,112543 | 347 440 | 0 | 6 |
| L40S et gel | 3,075 × 10⁻⁹ | 0,00007732 | 638 | 0 | 0 |
| CPU et L40S | 2,045 × 10⁻⁶ | 0,112543 | 347 860 | 0 | 6 |

La L40S retrouve les 33 144 alertes archivées. Le CPU en produit 33 146. Le GRU perd deux alertes et en ajoute une. EfficientNet en ajoute une et ConvLSTM deux. Tous ces cas concernent janvier 2023 et des alertes baissières. Les quatre consensus et les vingt ablations conservent toutes leurs alertes sur les deux appareils. La parité de décision CPU reste donc partielle.

### Origine du plus grand écart du consensus

Dans `attribution.csv`, pour chaque bloc et appareil, on sélectionne la minute où l’écart absolu de probabilité du stacking est le plus grand. On remplace alors chacune des entrées du métamodèle à tour de rôle par sa version archivée. La ligne désigne le remplacement qui réduit le plus l’erreur résiduelle. Cette expérience décrit une minute par bloc et par appareil. Elle ne classe pas les méthodes par importance globale.

Le 3 janvier 2023 à 13 h 34 UTC, graine 42, remplacer seulement HDBSCAN réduit l’écart du stacking sur CPU de 0,02537335 à 0,00001957. Les fichiers `hdbscan_cpu.csv` et `hdbscan_cuda.csv` rejouent la projection de cette minute dans le même lot. Sur CPU, l’ancre d’indice 24 461 donne les groupes 3 et 0. Sur L40S, l’ancre 7 533 donne le bruit (−1) pour les deux variantes. L’écart entre les distances aux deux ancres les plus proches vaut environ 5,96 × 10⁻⁷ sur CPU et 4,77 × 10⁻⁷ sur GPU. Le choix discret du voisin amplifie ici une faible différence numérique. Les poids et seuils du gel restent inchangés.
