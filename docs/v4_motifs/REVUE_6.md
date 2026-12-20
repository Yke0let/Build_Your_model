# Revue du lot 6 par le lot 4

## Périmètre et méthode

J’ai relu le lanceur local, la gestion des jalons, les producteurs de données de l’Atlas et le lecteur. Les contrôles ci-dessous portent sur les fichiers livrés dans `reports/v4_motifs`. J’ai exécuté les trois scripts depuis la racine du projet, après vérification des processus et de l’allocation. La revue n’exécute aucun entraînement historique et ne réécrit aucune sortie de production.

```bash
source scripts/v4/env.sh
python tests/v4/review_atlas_data.py
.venv-qa/bin/python tests/v4/review_atlas_browser.py
python -u tests/v4/review_atlas_resume.py
```

## Raccord aux archives

Le contrôleur décompresse les paquets directement, sans importer le générateur de l’Atlas ni exécuter le JavaScript. Il recompose les prix des 21 unités depuis les M1 admissibles de chaque périmètre, y compris les semaines commençant le dimanche UTC, les mois civils et les bougies en formation. Il vérifie les segments, les coupures et la borne de disponibilité strictement antérieure à 2025. Les prix en centièmes et les horodatages concordent exactement. Les comparaisons des champs flottants exportés en JSON tolèrent une erreur absolue et relative de 10⁻¹³.

| Contrôle exécuté | Principal | Élargi |
|---|---:|---:|
| Bougies closes des 21 unités | 5 847 177 | 5 620 240 |
| Clôtures H4 | 8 624 | 8 289 |
| Étiquettes et jointures directionnelles | 17 248 | 16 578 |
| Jambes strictement au-delà de 16 000 dans les huit catalogues | 1 747 | 1 654 |
| Méthodes | 213 | 213 |
| Lignes directionnelles rapprochées de `occurrences.parquet` | 1 699 740 | 1 557 030 |
| Lignes des sept horizons et deux définitions | 111 720 | 102 340 |
| Fiches de familles, masques compris | 4 008 | 4 008 |
| Contrastes rapprochés de `validation.csv` | 14 472 | 14 472 |
| Départs distincts du rejeu | 96 | 96 |
| Paquets du rejeu | 672 | 672 |
| Paquets vides après coupure | 10 | 35 |
| Bougies closes présentes dans les paquets | 1 950 426 | 1 898 393 |
| Bougies partielles présentes dans les paquets | 3 279 | 3 181 |

Les huit segmentations se recouvrent. Ces volumes contrôlent la correspondance des fichiers. Ils ne dénombrent pas des preuves indépendantes. Le contrôleur vérifie aussi les empreintes des prédictions figées et des six sources inscrites dans `artifacts/v4_motifs/atlas/publication.json`. Les probabilités, masques et clés d’appariement de chaque ligne concordent avec les archives. Leur intérêt statistique relève de la revue du lot 5.

## Rejeu à futur masqué

La sélection à graine 42 est reproductible à partir du calendrier admissible de test, indépendamment des issues. Chacun des 1 344 paquets contient exclusivement l’instant courant, les bougies closes du segment courant et les partielles disponibles à cet instant. Les paquets vides correspondent aux ruptures. Aucune donnée postérieure au pas demandé n’a été trouvée.

Sous Chromium 160.0.8195.19 hors ligne, le même parcours a réussi sur bureau 1 360 × 860 et en émulation tactile 390 × 860. Avant révélation, le navigateur a lu la page et exactement douze paquets aveugles par parcours. Le premier cas suit six pas H4. Le second est interrompu au quatrième pas. La touche d’avance ne franchit pas le trou. L’accès aux étiquettes est refusé avant révélation. Les vingt H4 visibles et le SVG concordent avec le paquet courant. Les notes enregistrées avant et après la révélation ont des états distincts et gardent l’horodatage initial. Le tirage suivant recharge uniquement son propre premier paquet. Aucun appel externe n’a été observé.

**Anomalie corrigée et retestée.** En retardant artificiellement le premier paquet, une avance au clavier pouvait décaler la décision initiale de 1 720 022 400 à 1 720 036 800 secondes UTC. Le lecteur bloque désormais l’avance pendant le chargement et retrouve l’origine à partir du pas. `slow_first` vérifie que la flèche droite laisse l’état initial à zéro tant que le fichier manque, puis que la première clôture est bien celle du pas zéro. `stale_reply` vérifie le double clic et inverse les réponses de deux tirages. Une réponse ancienne ne remplace plus le tirage courant. Les deux régressions passent sur la page publiée. Son empreinte SHA-256 est `87023f074f7dd0003faeeea3bbe25d7a7294f71bb55e50b422d310f326fb45d6`.

Le mode aveugle s’applique à `aveugle.html`. L’étude de `index.html` est rétrospective. Un utilisateur peut toujours ouvrir manuellement les archives locales. Les essais mobiles utilisent Chromium émulé, sans téléphone physique. Les essais au navigateur échantillonnent les interactions. Le contrôle des paquets couvre tous les cas.


## Calcul, reprise et limites

La commande `scripts/v4/run.sh status` vérifie désormais les empreintes du pilote et son gel. Elle se contentait initialement de la présence du fichier de validation. Le contrôle indépendant retrouve les huit pièces attendues pour chaque périmètre. Une tentative de reprise sans profil a renvoyé le code 2. Un verrou concurrent simulé dans un répertoire temporaire du projet a empêché tout nouveau lancement. Le journal `pilot/restart.json` confirme une interruption provoquée avec le code 75, trois lots et des sorties identiques.

Les journaux des branches simples, classiques et neuronales attestent la réutilisation de **57 étapes**. Les **428 empreintes** distinctes d’entrées et de sorties contrôlées concordent. Les douze états neuronaux couvrent 144 époques exécutées par quatre processus. Chacun contient l’optimiseur, les générateurs CPU et GPU et les mêmes poids que le modèle final. Le lot 3 a revu les affectations et les écarts de précision séparément dans [la revue du lot 4](REVUE_4.md).

J’ai provoqué un arrêt brutal après l’écriture atomique de la première époque de TS2Vec, sur 36 exemples artificiels temporaires. Sur CPU puis sur une L40S, le processus enfant a quitté avec le code 75 avant la publication des poids. Après reprise, les 17 tenseurs du réseau, les pertes des deux époques et les états des générateurs sont identiques bit à bit à ceux de l’exécution continue sur le même périphérique. Le contrôle ne compare pas les poids du CPU à ceux de la carte.

`scripts/v4/run.sh` prévoit une exécution détachée avec `nohup` et `setsid`. Je n’ai pas provoqué de coupure SSH ni de perte de nœud. La survie d’un processus dépend de l’allocation. La reprise après un arrêt réel suppose le stockage persistant du projet et une allocation disponible. Cette revue confirme le fonctionnement des jalons déjà produits et du scénario d’interruption isolé. Elle ne lance pas la commande de reprise globale sur la production.

**Conclusion.** Les contrôles exécutés passent sur les deux périmètres. Les deux défauts relevés dans l’état du pilote et l’avance précoce du lecteur ont été corrigés. Aucune divergence de raccord ni fuite de futur n’a été constatée dans les paquets et parcours contrôlés.

