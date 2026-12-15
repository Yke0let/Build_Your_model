# Contrôle du catalogue et du rapport dans Chromium

Le 15 décembre 2026, les quatre contrôles ont réussi sous Chromium 160.0.8195.19 avec Playwright 1.66.0. Les pages locales ont été ouvertes directement avec le réseau désactivé. Le profil de bureau mesure 1 440 × 960 pixels CSS. Le profil mobile émule une fenêtre de 390 × 844 pixels CSS et des interactions tactiles. Les deux profils utilisent la locale française et le fuseau Africa/Johannesburg pour vérifier les affichages UTC.

## Rejouer

Depuis la racine avec l’environnement QA local et le navigateur déjà installé, lancer la commande suivante. Le code de sortie vaut zéro lorsque les quatre contrôles réussissent.

```bash
PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers" CUDA_VISIBLE_DEVICES="" taskset -c 0-3 .venv-qa/bin/python scripts/browser_qa.py
```

Le [journal JSON](../artifacts/browser/results.json) conserve les empreintes des pages et des captures, les dimensions d’affichage, les décomptes, les téléchargements, les réponses locales, les exceptions et les messages de console. Les contrôles n’ont émis aucune requête externe et n’ont signalé aucune erreur de console ou de script.

| Capture | Bureau | Mobile |
|---|---|---|
| Catalogue initial | [PNG](../artifacts/browser/bureau-catalogue.png) | [PNG](../artifacts/browser/mobile-catalogue.png) |
| Détail après filtrage | [PNG](../artifacts/browser/bureau-detail.png) | [PNG](../artifacts/browser/mobile-detail.png) |
| Rapport recherche-v2 | [PNG](../artifacts/browser/bureau-rapport.png) | [PNG](../artifacts/browser/mobile-rapport.png) |

## Résultats

Le script recalcule en Python les lignes attendues à partir des valeurs intégrées au catalogue. La comparaison porte sur le compteur, les dates affichées, leur ordre et le détail du mouvement sélectionné.

| Contrainte cumulative | Mouvements |
|---|---:|
| Catalogue complet | 46 259 |
| À partir du 1er janvier 2024 | 10 097 |
| Avant le 1er février 2024 | 831 |
| Hausse | 416 |
| Impulsion | 204 |
| Amplitude minimale 3 000 | 100 |
| Vitesse minimale 50 | 29 |

Le script vérifie les tris par date, vitesse, durée et amplitude. Le bouton suivant conduit aux quatre dernières lignes de la deuxième page. Le choix de la troisième ligne affiche l’épisode 1705924680, son pic, sa confirmation, les quatre clôtures antérieures et la commande d’inspection correspondante. Le retour, la désactivation des boutons aux extrémités, le cas sans résultat et la réinitialisation fonctionnent. Sur cette machine, Chromium présente les champs de date natifs au format mois/jour/année. Les valeurs ISO et les bornes UTC contrôlées sont correctes.

Le rapport affiche six tableaux de 28, 16, 4, 28, 6 et 86 lignes. Le script vérifie le défilement des conteneurs jusqu’à leur extrémité. Aucune page ne déborde horizontalement. Les quatre images intégrées se décodent, sont visibles, disposent chacune d’un texte alternatif et d’une légende et correspondent octet par octet aux PNG du rapport. Les quatre liens CSV déclenchent des téléchargements dont les SHA-256 concordent avec les originaux. Chromium marque la navigation remplacée par un téléchargement avec `net::ERR_ABORTED`. Le script ne classe cette interruption comme attendue qu’après vérification du fichier téléchargé. Aucun échec inexpliqué ne subsiste.

La vérification se limite à cette version des pages dans Chromium. L’émulation ne mesure ni les performances d’un téléphone réel ni le comportement de Safari ou Firefox. Le recomptage porte sur les données embarquées et ne valide pas à lui seul la construction scientifique des pivots.

## Rapport annuel

Le contrôle additionnel couvre les [312 bilans annuels](../reports/annuel-v1/index.html), les 78 choix de scénario et les deux courbes pour les tailles 1 440 × 960 et 390 × 844. Le filtre croisé du groupe des ablations et de `cross_no_H4` a d’abord échoué à cause de la casse du nom d’unité dans la recherche. La page normalise désormais les deux textes comparés. Les tests contrôlent les quatre lignes correspondantes, le tri, le changement de graine et d’année, une trajectoire sans transaction, l’absence de débordement horizontal de la page et l’absence d’erreur réseau ou de console.

```bash
PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers" .venv-qa/bin/python scripts/controle_bilan.py
```

Voir [la trace](../artifacts/browser/annuel.json), [la capture sur bureau](../artifacts/browser/annuel-1440.png) et [la capture mobile](../artifacts/browser/annuel-390.png). L’environnement QA distinct contient Playwright 1.66.0 et sa distribution Chromium Headless Shell. Sa création a utilisé `uv pip install --python .venv-qa/bin/python playwright==1.66.0` puis `PLAYWRIGHT_BROWSERS_PATH="$PWD/.venv-qa/browsers" .venv-qa/bin/python -m playwright install chromium --only-shell`.
