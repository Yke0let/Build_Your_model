# Explorer les mouvements rétrospectifs

Ouvrir [la page interactive locale](../artifacts/catalogue/index.html) depuis le répertoire du projet. Elle contient les 46 259 mouvements de la préparation principale, sans dépendance réseau. La sélection d'une date affiche le pic, la confirmation éventuelle, les quatre clôtures antérieures et la commande pour retrouver les bougies M1. Les prix sont en unités de l'export et les heures en UTC. Le tableau est paginé par groupes de 25.

Le catalogue décrit les mouvements après observation du résultat. **La date d'un pivot ne constitue pas une alerte exploitable au même instant.** Pour un pivot clôturé à 19 h 31, sa bougie ouvre à 19 h 30 et le dernier instantané antérieur est la clôture de 19 h 30. Les trois autres instantanés remontent 5, 15 et 60 minutes en arrière depuis cette clôture. Les mesures indisponibles restent manquantes.

| Famille | Mouvements du 4 juin 2020 à fin 2024 |
|---|---:|
| Impulsion · `impulse` | 19 973 |
| Faux départ · `failed_breakout` | 10 502 |
| Sous le seuil · `subthreshold` | 15 744 |
| Censuré sans cible atteinte · `censored` | 40 |
| Mouvement lent · `slow` | 0 |

La préparation contient 185 036 emplacements d'instantanés. Une étoile dans la page signale une fin non confirmée. Les 75 cas correspondants comprennent les 40 mouvements de famille censurée et 35 impulsions ayant déjà atteint le seuil favorable avant la coupure. L'option `--confirmed` écarte les 75 cas.

## Requêtes reproductibles

Depuis la racine du projet, utiliser les Parquet créés par `python -m vol25 prepare` dans `artifacts/prepared`. L'option `--root` permet de spécifier un autre dossier de préparation du même protocole. La borne temporelle gauche est incluse et la droite exclue pour la clôture du pivot. Les deux bornes numériques sont incluses. La plage réservée à partir du 1er janvier 2025 est verrouillée.

```bash
source .venv-clean/bin/activate
python scripts/catalogue.py --export index.html
python scripts/catalogue.py --start 2024-01-01 --end 2025-01-01 --family failed_breakout --min-amp 1000 --min-speed 100 --direction down --order speed --export echecs.csv
python scripts/catalogue.py --episode 1735673460 --view snapshots --export snapshots.parquet
python scripts/catalogue.py --episode 1735673460 --view bars --export bars.parquet
python scripts/catalogue.py --episode 1735673460 --view decisions --export decisions.parquet
python scripts/catalogue.py --episode 1735673460 --view labels --horizon 60 --export labels.parquet
python scripts/catalogue.py --episode 1735673460 --view hard-negatives --export hard-negatives.parquet
```

La recherche exporte 188 faux départs baissiers, amplitude au moins 1 000 et vitesse au moins 100 unités par minute. L'option `--limit` réduit seulement l'aperçu terminal. Les exports locaux sous `artifacts/catalogue` contiennent toutes les lignes et colonnes retenues, les dates restant en secondes Unix. Le nom d'export doit être un simple nom de fichier. La page HTML contient un sous-ensemble des colonnes de la vue épisodes et les clôtures antérieures. Le tri est décroissant par début, amplitude, vitesse, durée ou recul maximal.

Les vues de contexte exigent un identifiant descriptif unique. Elles vont de la minute du plus ancien instantané à la dernière clôture du mouvement incluse, sans interpolation. Le cas `1735673460` donne 148 bougies, 148 décisions et 148 lignes de cibles, dont 12 négatifs difficiles à 60 minutes. Ces derniers désignent des décisions qui ont échoué après une forte excursion favorable. Une famille de faux départ décrit un mouvement entre pivots. Les identifiants de groupes de succès des cibles sont exposés séparément dans `success_group_id`. Les dates de résolution peuvent dépasser la fin du mouvement. Voir [les définitions du scanner](EVENEMENTS.md).

## Contrôles locaux

```bash
python -m pytest -q tests/test_catalogue.py
.venv-clean/bin/ruff check scripts/catalogue.py tests/test_catalogue.py
```

Les 11 tests hors ligne portent sur la sélection UTC, les frontières, le décalage des instantanés, les vues séparées, les exports et les refus de paramètres invalides. Les traces `page.log`, `filtre.log`, `views.log`, `lint.log`, `tests.log` et `js.log` sont dans `artifacts/catalogue`. Le test JavaScript via Node utilise un DOM simulé et couvre navigation, filtrage combiné et sélection vide. Il ne permet pas de vérifier le rendu visuel de chaque navigateur. Les données locales intégrées au HTML ne doivent pas être publiées.
