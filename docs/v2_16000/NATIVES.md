# Cotation et historiques par unité

Le lot 1 couvre les sections 3 et 5 de V2 et les sections 2 et 3 de V2.1. L’agent unites a vérifié le symbole, la grille et la correspondance entre les bougies, écrit `src/vol25/v2/units.py` et `native.py`, puis relu le diagnostic de l’agent pivots. La relecture du calendrier de confirmation a notamment signalé le cas de la borne droite d’une trajectoire non confirmée.

## Unités disponibles

Les 21 fichiers de `Data/deriv_mt5_parquet` identifient Volatility 25 (1s) Index par leur nom. Le schéma comporte une date UTC, une ouverture Unix en secondes et les prix flottants. Les seules clés de métadonnées sont celles de pandas et d’Arrow. Aucun contrat du symbole avec `digits`, `point`, `trade_tick_size` n’est fourni. La présence d’un spread brut ne résout pas son unité.

Sur les 2 406 904 ouvertures M1 du 4 juin 2020 au 31 décembre 2024 à 23 h 59 UTC, le PGCD des différences des OHLC en centièmes vaut 1. L’erreur maximale avant arrondi vaut 7,45 × 10⁻⁹ centième. Les comparaisons utilisent des entiers après contrôle de la précision. Le seuil de travail correspond à **1 600 000 centièmes de prix, strictement dépassés**. L’unité de prix affiché est une hypothèse provisoire. Le point MT5 et le pas négociable restent inconnus. Le mode `Grid("mt5_points")` refuse la conversion sans valeur de point. Une fois le contrat attesté, fournir `point` et `trade_tick_size` distinctement, et réduire `step` si nécessaire. La méthode `statistics` calcule prix, amplitude, pourcentage et rapports en ATR et en points lorsque les paramètres correspondants sont renseignés.

L’[audit](../../artifacts/v2_16000/native/audit.json) dénombre 98 interruptions représentant 776 minutes, jusqu’à 73 minutes par interruption. Il retrouve exactement 6 798 337 bougies admissibles sur toutes les unités, dont M1, sans divergence et laisse 1 947 barres non reconstructibles. L’export est filtré avant calcul. Une semaine qui se termine après la limite est exclue au scan. La dernière ouverture M1 de 2024 peut résoudre un mouvement. Toute requête de prédiction à partir du 1ᵉʳ janvier 2025 est rejetée. Le lecteur local `ticks` accepte des Parquet de cotations Bid/Ask à horodatages `time_msc` croissants ou égaux, en millisecondes UTC, du symbole exact. Aucun fichier réel de ticks n’est disponible. S1 reste absent.

## Construction

Le calcul utilise uniquement les minutes achevées. Les intervalles sont ceux du calendrier MT5 vérifié en V1, semaines commençant le dimanche UTC et mois civils. Chaque période doit être intégralement couverte. Un trou invalide son créneau, conservé avec masque nul. La grille conserve ainsi la distance temporelle réelle et ne duplique aucune bougie achevée à l’intérieur d’une séquence. Une même séquence H4 peut rester observable plusieurs minutes d’affilée.

| Branche | Créneaux |
|---|---:|
| M1 | 512 |
| M2, M3, M4, M5, M6, M10, M12, M15, M20, M30, H1, H2, H3, H4 | 256 |
| H6, H8, H12 | 128 |
| D1 | 64 |
| W1 | 32 |
| MN | 12 |

Le choix des branches W1 et MN limite la mémoire initiale à environ sept mois et un an respectivement. Chaque lot `Store(out).batch(indices)` produit par échelle un tableau (lot, profondeur, 7) en float32. Les canaux sont les quatre prix centrés sur la dernière clôture disponible dans la fenêtre et divisés par 16 000, le rendement logarithmique multiplié par 1 000, le masque et l’âge depuis la clôture rapporté à la profondeur en secondes. Seule la normalisation de l’âge utilise 30 jours conventionnels pour MN. Le premier rendement et les rendements traversant un trou valent zéro. Aucune statistique d’apprentissage n’intervient dans ces transformations. Le dossier contient les matrices compactes OHLC, les bornes des créneaux et les dates des décisions. L’accès par lots repose sur la mémoire mappée.

Les 362 descripteurs comprennent par branche corps, mèches, rendement, accélération, étendue relative, cassure des 20 dernières bougies, volatilité, distances aux derniers pivots confirmés après deux bougies à droite, profondeurs et durées depuis les extrêmes récents, tendance, masque et âge. Cinq descripteurs comparent l’ordre des dernières cassures entre échelles, avec zéro en cas d’égalité ou d’historique insuffisant. Les 120 descripteurs partiels sont dans une matrice distincte. Ils utilisent les minutes de la bougie en formation jusqu’à la dernière clôture M1 disponible, avec masque et fraction écoulée. Sur les clôtures exactes, le masque de la branche partielle est nul.

## Reproduction

Depuis la racine du projet, avec les partitions V2 distinctes et l’environnement local, reproduire l’audit et la vérification réduite ainsi.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export TMPDIR="$PWD/artifacts/v2_16000/tmp" NUMBA_CACHE_DIR="$PWD/artifacts/v2_16000/cache/numba"
.venv-clean/bin/python -m pytest -q tests/v2/test_native.py -o cache_dir=artifacts/v2_16000/cache/pytest-native
.venv-clean/bin/python - <<'PY'
from pathlib import Path
import numpy as np
from vol25.data import load_m1
from vol25.v2.units import audit
from vol25.v2.native import build, Replay, Store
audit()
bars=load_m1(start="2022-12-01",end="2023-02-01")
out=Path("artifacts/v2_16000/native/trial")
print(build(bars,out))
store=Store(out)
stream=Replay()
for i in range(0,len(bars),2003):
    chunk=bars.iloc[i:i+2003]
    stream.update(chunk)
    got=store.batch([i+len(chunk)-1])
    for key,expected in stream.latest().items():
        np.testing.assert_array_equal(expected,got[key][0])
PY
```

Le [lot de contrôle](../../artifacts/v2_16000/native/trial/coverage.json) de 89 268 minutes a pris 5,11 secondes pour la construction, pour 182 917 856 octets de tableaux. Les séquences des 21 branches concordent exactement avec le rejeu indépendant aux 45 frontières de lots. La couverture mesure séparément la part de créneaux valides, celle des historiques entièrement disponibles et celle du dernier créneau. La période de deux mois laisse naturellement certaines branches longues incomplètes. Le [journal de test](../../artifacts/v2_16000/logs/native-tests.log) indique neuf succès, dont la parité avec le corps et l’âge des bougies H4 du kit, les cas stricts et symétriques, les retards, la modification et la troncature du futur. Six avertissements NumPy signalent la future dépréciation de l’ajout d’une unité mensuelle implicite dans le calendrier des mois civils.
