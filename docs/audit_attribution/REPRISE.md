# Ouvrir, reproduire et reprendre l’audit V2.2

À la racine du dossier ouvert, lancer le navigateur sur [index.html](../../reports/v2_16000/audit_attribution/index.html). Conserver les dossiers frères `data`, `links`, `annex` et `lots` avec cet index. Le lecteur ne demande aucun serveur. Il utilise des blocs de script locaux, la décompression gzip du navigateur et les bougies disponibles à la clôture en UTC. Un aperçu HTML qui désactive JavaScript ou refuse les scripts voisins ne permet pas ce mode de lecture. La recette a utilisé Chromium fourni localement.

- [Rapport et visite guidée de cinq minutes](../../reports/v2_16000/audit_attribution/RAPPORT.md)
- [Première vue verticale](../../reports/v2_16000/audit_attribution/verticale.html)
- [Premier lot](../../reports/v2_16000/audit_attribution/lots/lot-001.json) et [index des 322 lots](../../reports/v2_16000/audit_attribution/lots/index.html). Dans [ATELIER_VOL25.html](../../ATELIER_VOL25.html), utiliser « Rejeu » puis « Ouvrir les traces JSON ».
- [Matrice](MATRICE.csv). Dans ses colonnes, les chemins courts de code partent de `src/vol25/audit/`, les tests de `tests/audit/` et les preuves de `artifacts/v2_16000/audit_attribution/`. Les chemins commençant par `scripts/` partent de la racine.
- [Tests Python](../../artifacts/v2_16000/audit_attribution/logs/tests.log), [recette graphique](../../artifacts/v2_16000/audit_attribution/checks/qa.json), [validation des imports](../../artifacts/v2_16000/audit_attribution/exports/browser/resultats.json), [contrôle de précision dans Chromium](../../artifacts/v2_16000/audit_attribution/review/reader.json).

## Commande unique

Depuis la racine, la même commande exécute ou reprend l’audit. Les environnements `.venv-clean` et `.venv-qa`, les navigateurs locaux et les résultats V2.1 préexistants sont nécessaires. Aucun téléchargement. Le script ne lance aucune campagne d’entraînement. Les 64 processeurs accessibles sur le nœud lors du contrôle n’impliquent pas 64 écritures concurrentes. Les lots emploient au plus six travailleurs et les bibliothèques numériques un fil par processus. CUDA est désactivé pendant cette recette. Les quatre L40S n’apportent pas de bénéfice établi pour ces vérifications d’archives, de séquences et d’interface.

```bash
bash scripts/audit/run.sh
```

Le script vérifie les empreintes V2 avant les calculs, prend un verrou global et utilise les verrous des lots. Chaque marqueur décrit le code, les entrées, les sorties et les empreintes de l’étape. Une interruption laisse les autres étapes valides. La reprise revalide les fichiers et reconstruit ce qui manque. La page, les tests, les captures, les journaux et le manifeste de livraison sont renouvelés. Les seules nouvelles sorties concernent V2.2. L’état persistant est `artifacts/v2_16000/audit_attribution/ETAT.json`. Les journaux `journal.jsonl` dans chaque lot indiquent les étapes terminées, réutilisées ou interrompues.

## Contrôles sans relancer les simulations

```bash
source scripts/audit/env.sh
sha256sum --quiet --check "$AUDIT/LIVRAISON.sha256"
sha256sum --quiet --check "$AUDIT/checks/initial.sha256"
sha256sum --quiet --check docs/audit_attribution/PROTOCOLE.sha256
python scripts/audit/inputs.py
```

Le premier contrôle porte sur les fichiers livrés lors de la dernière recette. Les autres vérifient la photographie de départ, le protocole scientifique et les 1 127 entrées scellées. Le README a été conservé dans l’état trouvé au début de V2.2. Une différence avec son empreinte plus ancienne, antérieure à cette intervention, a été consignée sans restauration du fichier.

## Régénération ciblée

Pour régénérer les lots et contrôler l’import dans la maquette, conserver les comptes et lancer les commandes suivantes.

```bash
source scripts/audit/env.sh
python -m vol25.audit.exports
.venv-qa/bin/python scripts/audit/exports_browser.py
```

Pour republier la page après modification des vues ou de leur configuration, utiliser les commandes suivantes sur les résultats déjà présents.

```bash
source scripts/audit/env.sh
python -m vol25.audit.assets
python -m vol25.audit.links
python scripts/audit/support.py
.venv-qa/bin/python src/vol25/audit/review_reader.py
python -m vol25.audit.publish
.venv-qa/bin/python scripts/audit/qa.py
python -m pytest -p no:cacheprovider -q --tb=short tests/audit | tee "$AUDIT/logs/tests.log"
ruff check src/vol25/audit scripts/audit tests/audit
python scripts/audit/seal.py
sha256sum --quiet --check "$AUDIT/LIVRAISON.sha256"
```

## Limites de lecture

Le masque est appliqué au lecteur local et aux infobulles. Les archives sur disque restent lisibles. La mutation remplace les cours postérieurs, les données dérivées postérieures demandées, les signaux, les résultats et les bilans dans une copie mémoire. Elle contrôle neuf nœuds dans cinq situations. Elle ne réentraîne aucun modèle et ne certifie aucune autre collecte. La comparaison des préfixes historiques est illustrative, les trajectoires de gain latent sont échantillonnées pour le tracé. Les événements, journaux et calculs de résultat utilisent la résolution M1 disponible. Les tests mobiles reproduisent une largeur de 390 pixels dans Chromium. Les notes de test sont produites dans un profil jetable. Les notes personnelles restent dans le stockage du navigateur de l’utilisateur, à exporter pour les sauvegarder.

## Rôles et revues

Six spécialistes ont traité les comptes, les impulsions, le factoriel, la calibration, les exports et la revue indépendante en deux vagues selon les places disponibles. Les confirmations et les simulations ont été relues réciproquement. La calibration et l’export ont contrôlé les livres. La revue indépendante vérifie horloges, refus, frais, parité et multiplicité. Le contrôle d’intégration vérifie le lecteur, les lots et l’absence de réseau. Les dossiers [comptes](COMPTES.md), [impulsions](SIGNAUX.md), [facteurs](FACTEURS.md), [calibration](CALIBRATION.md), [exports](EXPORTS.md) et [revue](REVUE.md) contiennent leurs résultats et leurs limites.
