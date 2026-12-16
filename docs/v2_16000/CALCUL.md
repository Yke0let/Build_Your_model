# Calcul et reprise V2

Les preuves de ce lot se trouvent dans `artifacts/v2_16000/controle`. Le 15 décembre 2026 la sonde du processus trouve 64 processeurs logiques autorisés, 32 cœurs physiques, 1 006,9 Gio de RAM physique et quatre NVIDIA L40S visibles. Le profil V1 commun plafonne son budget de travail à 60 Gio. Aucun job Slurm ni exécutable sbatch détecté. La lecture de la configuration HPC et des propriétés PyTorch ne lance aucun entraînement. `probe(out)` écrit exclusivement dans le dossier fourni par la CLI V2.

Depuis la racine du projet, les trois commandes du kit ont été exécutées avec deux processus pour chaque démonstration et des bibliothèques numériques limitées à un fil. Les 48 tests réussissent en 1,318 s. Les temps muraux des démonstrations sont 1,258 et 1,266 s. Les deux sens partagent les mêmes 72 épisodes synthétiques d’apprentissage et 24 de contrôle. Les scores de Brier ci-dessous se calculent sur les 24 observations résolues.

| Simulation | Sens | Base | Voisins | Siamois | Risques |
|---|---|---:|---:|---:|---:|
| Signal implanté | Hausse | 0,25077 | 0,04134 | 0,08105 | 0,04308 |
| Signal implanté | Baisse | 0,25521 | 0,07487 | 0,08333 | 0,07461 |
| Sans signal | Hausse | 0,18422 | 0,18685 | 0,23617 | 0,20842 |
| Sans signal | Baisse | 0,16667 | 0,19124 | 0,31722 | 0,22301 |

Le contrôle de code retrouve les limites suivantes. La fonction de premier contact du kit reçoit les seuls extrêmes. L’intégration doit traiter les ouvertures connues qui lèvent une ambiguïté. L’identifiant de groupe d’une requête doit provenir du passé. Le moteur d’incidence suppose une censure non informative et la régression de risque écarte le dernier intervalle incomplet. La démonstration d’arrêt emploie un prix de liquidation immédiatement observable. En présence de latence, il faut séparer l’estimation courante du gain réellement réalisé. Ces simulations vérifient la chaîne technique et ne permettent aucune conclusion économique sur le marché.

```bash
source scripts/v2_env.sh
export PYTHONDONTWRITEBYTECODE=1
(
  cd V25_LAB_16000
  python -m unittest discover -s tests -v
  python -m vol25_v21.demo --workers 2
  python -m vol25_v21.demo --workers 2 --null
)
python -m pytest -p no:cacheprovider -q tests/v2/test_runner.py
python tests/v2/test_runner.py
```

Le test d’interruption crée un dossier distinct à chaque exécution. Dans `interruption-t8v0dl4_/journal.jsonl`, le premier processus a achevé la première étape. Un second écrivain a été refusé. Un SIGINT volontaire a interrompu la deuxième étape pendant une écriture partielle. Les deux reprises suivantes valident au total deux réalisations, une interruption et trois réutilisations des étapes achevées. Les quatre tests réussissent. `interruption.log` contient la trace KeyboardInterrupt attendue.

Le verrou exclusif du système est associé au répertoire de campagne. Les fichiers d’entrée, les paramètres et les sorties sont vérifiés par étape. L’appelant fournit les sources concernées parmi les entrées et conserve des dossiers de sortie distincts. Le marqueur validé est écrit par remplacement atomique dans `.checkpoints` après retour de la fonction et nouvelle vérification des entrées. Une interruption ne supprime pas les sorties partielles. Toute étape sans marqueur valide est à rejouer depuis son début ou depuis ses propres points de reprise internes. Chaque étape doit donc réécrire ses sorties de façon idempotente. La vérification de tous les octets des fichiers peut prendre du temps sur le stockage partagé. La protection vise les exécutions concurrentes par la CLI et les altérations accidentelles. Elle n’authentifie pas les fichiers.

`bash scripts/v2_batch.sh` accepte les arguments de `python -m vol25.v2`. Avec `--detach` en première position hors Slurm, le lanceur utilise nohup et setsid et écrit un journal unique et un fichier PID dans `artifacts/v2_16000/logs`. Contrôler le processus et son identifiant de session avant tout arrêt par SIGINT. La persistance au-delà de l’allocation reste soumise aux règles du cluster. Sous Slurm, transmettre le script à sbatch depuis la racine avec les ressources accordées et le masque du job. Le lancement Slurm n’a pas pu être éprouvé sur ce nœud.
