# Exploiter et reprendre la campagne V4

## Consulter les résultats

Ouvrir [l’Atlas](../../reports/v4_motifs/index.html) ou [le lecteur en aveugle](../../reports/v4_motifs/aveugle.html) directement dans le navigateur local. Conserver le dossier `assets` à côté des deux pages. Aucun serveur, accès réseau ou compte requis. La [synthèse](../../reports/v4_motifs/RETOUR_CHAT.md) donne les résultats dans les deux sens. [La matrice](COUVERTURE.csv) renvoie aux modules, tests et revues.

## Reprise vérifiée

Depuis la racine du projet, consulter les verrous, les pièces disponibles et la validité du pilote. Le lancement détaché protège le calcul d'une fermeture de terminal tant que le nœud, l'allocation et le stockage restent actifs.

~~~bash
scripts/v4/run.sh status
scripts/v4/run.sh --detach resume --profile research-v4-motifs
~~~

Le lanceur affiche le PID du superviseur et le journal. Lire le dernier journal réel sous `artifacts/v4_motifs/logs` et consulter de nouveau `scripts/v4/run.sh status`. La présence d'un ancien PID dans `logs/last.pid` ne signifie pas qu'il est encore actif. Les verrous du noyau protègent les écritures, y compris si un autre terminal tente un lancement. Les appels concurrents ont été refusés pendant les étapes de statistiques et de génération de l'Atlas. Le dernier état global se trouve dans `state/current.json` et l'historique dans `state/orchestration/journal.jsonl`. Les journaux de chaque étape contiennent les horodatages UTC et les identifiants des sessions.

Si la livraison complète est déjà scellée, la reprise vérifie ses empreintes et termine sans ajustement. Sinon, elle parcourt les phases dans l'ordre ci-dessous. Chaque phase vérifie les entrées et les sorties de ses points de reprise locaux. Une interruption pendant une époque neuronale revient à la dernière époque enregistrée. Les douze états `main/deep/state/*/epoch.pt` comprennent les générateurs aléatoires et l'optimiseur. Les étapes sans point intermédiaire repartent au début du lot. La déconnexion ne prolonge aucune allocation. En cas de perte du nœud, relancer la même commande après avoir retrouvé l’allocation et le dossier. Ne pas retirer de verrou manuellement.

La comparaison des deux pilotes historiques, les trois lots de reprise et l'arrêt provoqué au milieu du deuxième sont tracés dans `pilot/validation.json` et `pilot/restart.json`. Le code de sortie 75 du processus enfant est attendu uniquement dans ce test. Une différence avec la livraison scellée est signalée dans `checks/candidate.json`. Le lanceur ne remplace pas une référence de livraison discordante.

## Commandes par phase

Les chemins sont relatifs à la racine ouverte. Les premières étapes permettent le diagnostic, la construction des grilles et le pilote de référence. La suite requiert le profil V4 explicite. Les étapes ne consultent ni réserve ni données externes.

~~~bash
scripts/v4/run.sh doctor
scripts/v4/run.sh prepare
scripts/v4/run.sh pilot
scripts/v4/run.sh discover --profile research-v4-motifs
scripts/v4/run.sh calibrate --profile research-v4-motifs
scripts/v4/run.sh evaluate --profile research-v4-motifs
scripts/v4/run.sh atlas --profile research-v4-motifs
scripts/v4/run.sh reports --profile research-v4-motifs
scripts/v4/run.sh verify
scripts/v4/run.sh status
~~~

Le registre de réemploi est `artifacts/v4_motifs/reuse.csv`. Le gel des bornes, des grilles et du protocole est dans `GEL.sha256`. Les dossiers `main` et `wide` conservent respectivement la quarantaine principale et la sensibilité élargie. Les fichiers `m1.npz` constituent une interface interne avec le kit via `pilot.py` du projet, qui transmet les tableaux au pilote fourni et ajoute toutes les coupures. Les exports internes ne sont pas des entrées de la CLI autonome du kit. Son exécution directe ignorerait les coupures supplémentaires.

La phase de découverte réalise les branches simples, classiques et profondes. La calibration estime C sur les seuls plis internes, ajuste les modèles de contexte et les appartenances, gèle les probabilités puis joint les issues. L'évaluation lance les contrôles et comparaisons, la simulation isolée et les tableaux de portraits. L'Atlas est ensuite assemblé et testé hors ligne. Les modules détaillés et les commandes indépendantes sont décrits dans [les unités](UNITES.md), [les événements](EVENEMENTS.md), [les classiques](CLASSIQUES.md), [les réseaux](RESEAUX.md), [la validation](VALIDATION.md) et [l’Atlas](ATLAS.md).

## Environnement et preuves

L'environnement isolé est fourni par `scripts/v4/env.sh`. Python 3.13.13, NumPy 2.5.4, pandas 3.1.1, PyArrow 26.0.1, SciPy 1.18.1, scikit-learn 1.9.1, Numba 0.68.1, PyTorch 2.15.0 et CUDA 13.2 ont été utilisés localement. Le navigateur Chromium 160 et Playwright se trouvent dans l’environnement QA local. Les caches, fichiers temporaires et journaux sont confinés à l’arborescence V4.

Le diagnostic `checks/probe.json` indique 64 processeurs visibles, un budget mémoire de calcul de 60 Gio et quatre L40S de 47 667 740 672 octets chacune. Aucun identifiant de tâche SLURM ou PBS n’a été fourni au processus de coordination. Les processus utilisent le masque visible, une tâche par GPU, des lectures par colonnes et des tableaux mappés. Les pools CPU utilisent spawn, avec une limite de threads BLAS à un par processus. Les fichiers `main/scales/probe.json`, `main/events/benchmark.json`, `main/classic/benchmark.json` et `main/deep/benchmark.json` séparent mesures sur petit lot et campagne. Les démonstrations et les tests artificiels n’entrent dans aucun agrégat historique.

Les scripts de revue et leurs commandes figurent dans [la revue 1](REVUE_1.md), [la revue 2](REVUE_2.md), [la revue 3](REVUE_3.md), [la revue 4](REVUE_4.md), [la revue 5](REVUE_5.md) et [la revue 6](REVUE_6.md). Les tests d’intégration peuvent aussi être lancés seuls.

~~~bash
source scripts/v4/env.sh
python -m pytest -q -o cache_dir="$V4/cache/pytest" tests/v4
.venv-qa/bin/python scripts/v4/atlas_browser.py
~~~

Les preuves de la recette se trouvent dans `artifacts/v4_motifs/atlas/browser.json` et les captures PNG de ce dossier. Voir aussi `checks/tests.json`, `checks/numeric.json`, `checks/prior.json` et `checks/release.json`. Les horodatages, caches temporaires, diagnostics volatils et journaux ne sont pas des entrées scientifiques de la livraison.
