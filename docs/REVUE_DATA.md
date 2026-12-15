# Revue indépendante des cibles, des séquences et de la reprise

Le sous-agent données a relu `events.py` du sous-agent quant et `preparation.py`, `models.py`, `jobs.py` du coordinateur. Il a écrit ses propres tests dans `tests/test_review_data.py`. Les corrections de ces modules reviennent à leurs auteurs.

## Observabilité et résolution

* Le moteur de cibles distingue ouverture, disponibilité et remplissage. La décision après la barre i est disponible à son ouverture plus 60 secondes. Le premier prix retenu strictement ultérieur est l'ouverture i + 2, soit 60 secondes plus tard. Le contrôle exige une résolution postérieure au remplissage. La parité monolithique et partitionnée est vérifiée sur 1 000 barres synthétiques avec trois minutes retirées et des lots de 91 lignes. Une troncature à la ligne 810 conserve exactement les cibles déjà résolues.
* Les OHLC ne permettent pas de déterminer l'ordre intraminute des extrêmes. Le cas où une excursion sous l'objectif puis un repli pourraient précéder la réussite est classé ambigu. Les excursions de la barre terminale doivent donc se lire comme des bornes descriptives de la barre, sans prétendre reconstituer une trajectoire. La politique de censure et d'ambiguïté conditionne la prévalence mesurée. Les transactions doivent continuer à considérer toutes les décisions admissibles.
* Le contrôle des variables manuelles et brutes inclut les barres autour de la frontière de jour, deux modes de disponibilité et les douze modèles temporels et de fusion figés. Toutes les valeurs et prédictions antérieures sont identiques après modification par un décalage de prix de 1 000 ou suppression de toutes les observations futures.
* Le travailleur rejette deux injections distinctes, une date d'apprentissage égale au premier instant d'inférence et un résultat révélé au milieu du bloc caché. Ces contrôles valident le contrat d'entrée. L'admissibilité des dates de résolution relève du constructeur de plis, qui effectue la purge avant cet appel.

## Anomalies corrigées et vérifiées

| Constat | Correction contrôlée | Test |
|---|---|---|
| Les indices négatifs étaient consultés avant masquage dans le contrôle du temps. Un préfixe de moins de 31 lignes pouvait échouer. | Indices bornés à zéro avant lecture. Le test vérifie cinq lignes, 32 pas et le masque. | `test_prefix_shorter_than_lookback` |
| Le cache initial identifiait seulement x et pouvait ignorer une altération des étiquettes. | Le constructeur enregistre l'empreinte des fichiers du pli et des sources. L'altération contrôlée de y provoque un refus. | `test_fold_hash_includes_training_labels` |
| Le point de reprise neuronal initial dépendait des hyperparamètres sans identifiant de pli. | L'empreinte participe à la configuration des poids. Le test vérifie la reprise à l'identique puis la modification des prédictions avec nouvelles étiquettes et nouvelle empreinte. | `test_checkpoint_changed_digest` |

Le journal `artifacts/data/final-tests.log` indique 43 tests réussis en 16,18 s sur CPU lors de l'exécution suivante.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pytest tests/test_review_data.py tests/test_discovery.py tests/test_feeds.py tests/test_data.py -q
```

## Corrections reçues des autres relecteurs

Le sous-agent hpc a relevé la nécessité d'ajouter la minute de latence à la séparation des fenêtres ainsi que le traitement des pixels correspondant aux minutes manquantes. La séparation minimale est désormais de 93 minutes. Une revue complémentaire des épisodes d'apprentissage des pilotes a montré 19 puis 14 épisodes d'au moins 92 minutes, jusqu'à 240 et 154 minutes. La chaîne interdit aussi la réutilisation d'un même identifiant d'épisode dans les paires supervisées et l'index des références. Le contrôle `PYTHONPATH=src .venv/bin/python artifacts/data/check_episodes.py` trouve 695 et 685 références espacées d'au moins 93 minutes, sans doublon d'épisode. La trace est `artifacts/data/review-episodes.json`.

Le sous-agent quant a signalé que le curseur MT5 pouvait recevoir un Ask non fini ou inférieur au Bid. Le contrôle de cohérence précède désormais toute mutation du curseur. Les heures non finies ou négatives sont aussi rejetées. Le test `test_ask_and_clock` vérifie l'absence de mutation. Aucune connexion externe n'a servi à la revue.

Cette revue vérifie des propriétés du code et des comparaisons locales. Elle ne certifie ni le flux réel ni une performance économique au-delà des blocs mesurés.
