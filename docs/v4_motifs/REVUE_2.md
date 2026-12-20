# Revue indépendante du lot 2 par le lot 1

## Verdict

Les dénominateurs contrôlés et les étiquettes concordent avec le recalcul indépendant. Le fichier `tests/v4/review_events.py` lit uniquement les vues V4 des deux périmètres et leurs résultats, sans importer le kit, les scanners V2 ou le code de production V4. Aucune écriture dans les sorties de la campagne.

Commandes exécutées depuis la racine, retour 0.

```bash
source scripts/v4/env.sh
ruff check tests/v4/review_events.py
python tests/v4/review_events.py
```

## Méthodes de contrôle

- Vérification des dates M1, des intervalles interdits étendus, des coupures et du verrou avant lecture des prix. Les décalages, seuils et prix sont entiers. La cible stricte est le premier déplacement favorable d'au moins 1 600 001 centièmes. Le seuil adverse inclusif vaut 800 000 centièmes.
- Reconstruction du retournement à 8 000 sur extrêmes M1. L'automate indépendant retrouve les indices de départ, d'extrême et de confirmation ainsi que le sens des jambes. Les huit catalogues sont ensuite contrôlés sur leur amplitude, leur chronologie, l’appartenance au segment et les 16 diagnostics par grande jambe. Les autres segmentations n'ont pas fait l'objet d'une seconde détection exhaustive des pivots.
- Recalcul intégral des premiers contacts par piles monotones de records futurs, indépendamment des arbres de recherche de V2. Chaque pile est réinitialisée à la coupure. La lecture va jusqu'à 28 jours depuis l'ouverture à T + 60 s. En cas de double contact, la priorité va à l'ouverture lorsqu'elle tranche, sinon le résultat demeure ambigu. Les 8 120 084 décisions directionnelles M1 ont été contrôlées à 14 jours, y compris l'entrée, le prix en centièmes, la durée observée, les deux issues et leurs dates de résolution.
- Les deux étiquettes des 236 782 combinaisons H4 × sens × horizon ont été comparées aux résultats dérivés des piles. Les 560 lignes de censure ont été vérifiées sur les effectifs, succès complets et précoces, absences d'entrée, inconnues, ambiguïtés et bornes. Les mesures de prix auxiliaires MFE et MAE et les statistiques d'anticipation restent couvertes par les tests du lot 2, hors de ce recalcul.
- Fusion indépendante, directement sur les fenêtres positives dans les deux sens réunis. Deux intervalles [ouverture, clôture du premier contact[ sont joints s’ils se recouvrent strictement. Le contrôle retrouve chaque début et fin de période et chaque multiplicité. Les jambes, leurs accès aux huit délais et les H4 accessibles ont été rattachés à ces périodes, puis comparés à `periods.csv` et `cluster_access.csv`.

## Résultats reproduits

| Périmètre | Grandes jambes sur extrêmes à retournement de 8 000 | Pivot + 1 min | Confirmation + 1 min | Confirmation + 4 h | Confirmation + 12 h |
|---|---:|---:|---:|---:|---:|
| Principal | 270 | 258 | 97 | 90 | 69 |
| Élargi | 255 | 245 | 95 | 88 | 68 |

Ce tableau mesure le potentiel jusqu'au sommet ou au creux de la jambe, sans plafond de 14 jours. Le pivot n'est identifiable qu'après coup.

| Périmètre et suivi | Succès M1 larges | Succès M1 avant barrière | Périodes | Avec pivot + 1 min | Avec confirmation + 1 min | Avec H4 éligible |
|---|---:|---:|---:|---:|---:|---:|
| Principal, connus | 1 410 396 | 1 055 172 | 63 | 61 | 40 | 38 |
| Principal, complets | 918 228 | 638 795 | 32 | 30 | 20 | 24 |
| Élargi, connus | 1 361 581 | 1 018 867 | 59 | 58 | 39 | 36 |
| Élargi, complets | 887 187 | 618 542 | 30 | 28 | 20 | 23 |

Les quatre dernières colonnes coïncident pour les deux définitions sur chaque ligne, après deux regroupements distincts. Les succès connus incluent les dépassements observés avant une coupure. Le rattachement exige un contact sous 14 jours au plus tard à l'extrême de la jambe. Ces périodes disjointes au sens du recouvrement ne garantissent aucune indépendance statistique.

| Évaluation 2023–2024 | H4 éligibles | Complètes | Succès larges complets | Avant barrière complets | Succès larges avant coupure sur suivi incomplet | Larges inconnues |
|---|---:|---:|---:|---:|---:|---:|
| Principal, baisse | 2 059 | 460 | 135 | 81 | 248 | 1 351 |
| Principal, hausse | 2 059 | 460 | 304 | 254 | 590 | 1 009 |
| Élargi, baisse | 1 849 | 418 | 96 | 65 | 233 | 1 198 |
| Élargi, hausse | 1 849 | 418 | 296 | 246 | 532 | 899 |

La sélection par suivi complet est forte. À titre d'exemple, le taux observé de 304/460 en hausse dans le principal ne s'applique pas aux 2 059 dates éligibles. Pour l'ensemble de ces dates la proportion se situe entre (304 + 590)/2 059 et (304 + 590 + 1 009)/2 059, soit 43,4 % à 92,4 %.

## Point de maintenance signalé

À la lecture initiale de `src/vol25/v4/events.py`, la signature de reprise de l'étape `legs` ne comprenait pas `events_catalogue.py`. Un changement futur de ce module risquait de laisser un ancien résultat en cache. Ce point a été transmis à l'intégration. Il n'affecte pas les contrôles numériques sur les sorties examinées.
