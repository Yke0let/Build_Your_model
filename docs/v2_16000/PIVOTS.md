# Catalogue hiérarchique et retards après confirmation

Le décompte descriptif du 4 juin 2020 à fin 2024 compte **308 mouvements** dépassant strictement 16 000 unités de prix sur 935 jambes principales, avec 157 hausses et 151 baisses. À la première ouverture strictement postérieure à la clôture M1 confirmant un retournement de 8 000, **112 de ces 308** laissent encore plus de 16 000 jusqu’à leur extrême, dont 57 hausses et 55 baisses. Tous les 112 franchissements respectent le délai de 14 jours et précèdent la perte de 8 000. Ces taux sont conditionnés aux seules grandes jambes découvertes après coup. Les alertes sans grande jambe et la performance nette relèvent de la simulation séparée.

## Reproduire

Depuis la racine du projet, avec l’environnement local et les données disponibles, lancer les commandes suivantes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$PWD/artifacts/v2_16000/tmp" NUMBA_CACHE_DIR="$PWD/artifacts/v2_16000/tmp/numba"
.venv-clean/bin/python -m vol25.v2.pivots
.venv-clean/bin/python -m pytest tests/v2/test_pivots.py -q
```

Les [sorties de référence](../../artifacts/v2_16000/pivots/) séparent `catalogue.parquet`, [les comptages](../../artifacts/v2_16000/pivots/counts.csv), `delay_cases.parquet`, [les retards](../../artifacts/v2_16000/pivots/delays.csv) et `summary.json`. Les dix tests incluent les quatre situations schématiques sans rattachement à une date réelle, le miroir baissier, les prix au centième autour du seuil, le segment plat et la coupure à une lacune.

## Pivots et horloges

Les prix entiers représentent des centièmes, sous hypothèse d’unité affichée. Les points MT5 restent inconnus. La segmentation recommence après chaque lacune. Chaque jambe s’étend d’un extrême à l’extrême opposé. La direction est établie au premier écart au moins égal au seuil de retournement entre deux barres distinctes. Le premier pic égal est conservé. Si une extension et une inversion sont possibles dans la même M1, l’extension est conservée et l’incertitude signalée. La jambe terminale reste visible avec confirmation de fin absente. Aucun franchissement à travers une lacune n’est imputé.

Les indices `a` et `b` renvoient aux M1 admissibles. Les heures sont en secondes UTC. `start_time` et `end_time` identifient les ouvertures des minutes extrêmes. `confirm_time`, `end_confirm_time` et `cross_time` identifient les clôtures observables correspondantes, avec −1 si absentes. `duration` et `cross_delay` sont en minutes depuis l’ouverture du pivot. Le rendement et la vitesse sont orientés dans le sens de la jambe. L’efficacité divise l’amplitude par le chemin absolu des clôtures entre les extrêmes. Les bornes de recul encadrent l’incertitude intraminute, avec une borne basse issue d’extrêmes successifs ordonnés et une borne haute autorisant le pire ordre au sein de chaque minute.

Les lignes `hl` utilisent hauts et bas et les lignes `close` les seules clôtures. Les niveaux fixes de 4 000 et 8 000 référencent par `parent_id` la jambe englobante du niveau immédiatement supérieur si elle existe, sinon −1. Les 308 grandes jambes principales ont toutes un parent. Le contrôle `atr3` retient trois ATR14 H4 achevés à la minute extrême, arrondis au centième et maintenus jusqu’au prochain extrême. Le démarrage sans ATR utilise 8 000. Les échelles se recouvrent et leurs nombres ne s’additionnent pas. Les jambes adjacentes partagent leur pivot, sans garantie d’indépendance statistique. L’épisode de premier passage depuis une entrée constitue une mesure différente.

| Base des extrêmes | 4 000 | 8 000 | 16 000 | 3 ATR H4 |
|---|---:|---:|---:|---:|
| Hauts et bas | 161 | 308 | 244 | 288 |
| Clôtures | 162 | 301 | 235 | 281 |

Dans le tableau des comptages, les modalités 0 de l’année, du sens et de l’horizon donnent les totaux correspondants. Sur le niveau principal, 27 fins sont non confirmées dont 26 à une lacune. Aucune ambiguïté de retournement n’y a été observée. Le premier franchissement survient après 2 355,5 minutes en médiane et 4 397 minutes au 90e centile. Aucune des 308 grandes jambes ne franchit initialement le seuil au-delà de 14 jours. La durée entre pivots a pour médiane 4 071 minutes en hausse et 3 234 minutes en baisse.

## Sensibilité à l’entrée

| Origine du délai | 1 min | 5 min | 15 min | 30 min | 60 min | 240 min | 480 min | 720 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ouverture de la M1 du pivot | 297 | 283 | 264 | 249 | 240 | 189 | 163 | 148 |
| Clôture de cette M1 | 292 | 279 | 261 | 248 | 238 | 191 | 161 | 146 |

Les deux références de délai fixe connaissent le pivot rétrospectif. Les entrées utilisent l’ouverture au délai indiqué. Le dénominateur est 308 à chaque délai, sans cas manquant. Une minute après la clôture reproduit la latence stricte V1. Pour les confirmations par couleur de bougie, on sélectionne les clôtures de la couleur requise **après** `confirm_time`, sans exiger qu’elles soient consécutives, puis l’ouverture une minute après. Le potentiel est mesuré jusqu’au seul extrême de la jambe initiale. Une entrée après cet extrême est manquée, une trajectoire interrompue avant d’observer une entrée sur une jambe encore non confirmée est non observable. À la première, deuxième et troisième confirmation H4, le décompte vaut 111, 87 et 69 sur 308, avec 0, 2 et 7 entrées postérieures au pic et aucune non observable. Le détail M1 à M30 suit la même convention.

Les entrées virtuelles avec potentiel suffisant sont aussi contrôlées contre la limite adverse avant franchissement. Si les deux extrêmes coïncident dans une M1, seule une ouverture déjà au-delà de la cible tranche en faveur du succès. Les excursions jusqu’au pic restent descriptives. L’excursion adverse comprend la barre du pic entière par prudence. Aucun spread ou frais n’est retranché dans ce diagnostic d’amplitude.
