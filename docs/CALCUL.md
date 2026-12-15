# Ressources, parallélisme et mesures de calcul

## Périmètre

Le module `vol25.hpc` fournit le diagnostic, les réservations locales, les travaux indépendants et les bancs de mesure. Le fichier `configs/hpc.json` fixe le budget de ce lot. Les mesures du 15 décembre 2026 portent sur la machine de travail. Les mesures de débit d'attention utilisent des tenseurs synthétiques. La comparaison des arbres utilise un pli chronologique réel. Aucune mesure de débit ne permet de conclure à une anticipation de prix.

Depuis la racine du projet et après activation de l'environnement, les commandes suivantes régénèrent les preuves.

```bash
python -m vol25 doctor
python -m vol25 benchmark --devices auto
python -m vol25.hpc_trees --base artifacts/pilot-research/2023-01-01 --devices single
python -m pytest -q tests/test_hpc.py tests/test_longstudy.py tests/test_review_hpc.py
```

La troisième commande attend un dossier de pli préparé contenant `tab.npy`, `times.npy`, `train.npy`, `infer.npy` et `y.npy`. On peut lui passer le dossier équivalent d'une autre campagne de recherche. Le dernier exemple d'apprentissage doit précéder 2023. Les cibles d'inférence doivent toutes être cachées. En l'absence de carte, utiliser `--devices cpu`.

## Machine observée

| Ressource | Observation |
|---|---|
| Hôte | Linux x86-64, Python 3.13.13, deux sockets Intel Xeon Gold 6526Y |
| CPU | 32 cœurs physiques, 64 processeurs logiques autorisés, aucun quota plus bas trouvé dans les ancêtres cgroup v1, aucun job Slurm ou PBS signalé |
| RAM | 1 006,9 Gio physiques, 973,8 Gio disponibles au contrôle, dont 498,0 Gio d'espace libre dans le système de fichiers de mémoire partagée. Éviter de les additionner |
| Stockage de travail | NFS, 6 467 Gio libres annoncés sur le volume, quota individuel inconnu. Sonde de 16 Mio avec synchronisation à 101,7 Mio/s en écriture et lecture immédiatement répétée à 2 000 Mio/s sous cache |
| GPU | 4 NVIDIA L40S, 46 068 Mio annoncés par carte par le pilote 595.71.05. PyTorch rapporte environ 45 460 Mio par carte, avec environ 44 991 Mio libres lors du contrôle |
| Bibliothèques | PyTorch 2.15.0+cu132, exécution CUDA 13.2, capacité 8.9, BF16 disponible sur toutes les cartes, NCCL 2.30.7 testé en groupe |
| Interconnexion | Paires 0–1 et 2–3 sur le même nœud NUMA, passages inter-sockets entre les paires |

Ces valeurs ne s'appliquent pas automatiquement à un nouvel appel. Le contrôle vérifie l'aller-retour hôte/carte et un produit scalaire par carte. Les UUID, l'affinité, la topologie, la mémoire libre de chaque carte et l'inventaire du pilote sont consignés dans `artifacts/hpc/doctor.json` et `probe.log`. L'inventaire du pilote peut montrer davantage de matériel que les appareils autorisés par PyTorch.

## Planification et reprise

- Le budget plafonne le lot de mesure à 16 threads de calcul et 60 Gio de RAM. L'estimation est de 4 Gio par worker. Le maximum effectif de workers dépend de l'affinité, des quotas de cgroup, des variables Slurm et du nombre de tâches. Il s'agit d'une estimation de placement. Aucun nouveau cgroup n'est créé pour imposer la mémoire.
- Les profils de `devices_for` sont `cpu`, `single`, `auto`, `l40s` ou `4xl40s` et les nombres de GPU demandés. Sous Slurm, conserver le masque attribué. L'absence d'identifiants et de masque explicites dans une tâche Slurm conduit au profil CPU. En dehors de Slurm, toute carte visible par PyTorch est candidate. Conserver les restrictions du site avant de lancer des calculs.
- `parallel_map(fn, jobs, workers)` utilise un pool CPU en mode `spawn`, masque les GPU et limite à deux travaux en attente par processus. Le résultat conserve l'ordre d'entrée. Avec un seul worker, la même fonction s'exécute directement. Un appel depuis un worker existant reste séquentiel. Les variables de threads couvrent OpenMP, MKL, OpenBLAS, NumExpr, Polars et Numba. Les arbres définissent aussi leur nombre de threads dans leurs constructeurs.
- `dispatch(fn, jobs, devices, workers, run_dir, retries, timeout_s)` appelle une fonction importable de signature `fn(job, device)`. Le point d'entrée est protégé par `if __name__ == "__main__"`. Un processus persistant par carte reçoit un masque CUDA ne désignant que cette carte. L'identifiant visible par la fonction est alors `cuda:0`. Le processus redemande une tâche en fin de travail. Utiliser des chemins, des plages et des empreintes dans les paramètres. Les gros tableaux sont lus en mémoire mappée. Les poids et les prévisions restent dans le dossier de l'expérience.
- Les appels d'ordonnancement se font dans le processus principal, sans appels concurrents depuis plusieurs threads du même interpréteur. Le masque est fixé avant le démarrage du processus enfant. Les verrous exclusifs portent sur le dossier de campagne et sur le couple hôte–UUID. Un groupe DDP prend tous ses verrous avant son lancement. Une collision rend une erreur explicite. Ces verrous coordonnent les processus coopérant dans ce dépôt. Ils ne réservent aucune ressource auprès du centre de calcul.
- `journal.jsonl` relie numéro de tâche, clé, PID, carte, tentative, durée et erreur. Les sorties du planificateur sont écrites par remplacement atomique avec taille et SHA-256. Une sortie manquante ou partielle est recalculée. La clé inclut la fonction, les sources du paquet, l'ordre, le type de dispositif et les paramètres. Le demandeur fournit l'empreinte des données et le pli. Le cache peut être invalidé largement par une modification de code. Les objets `pickle`, `joblib` et points de reprise sont réservés à des dossiers locaux de confiance.
- Un délai expiré ou une panne met fin au worker concerné. La nouvelle tentative est bornée. Une erreur explicite de mémoire avec lot pair permet de diviser le lot par deux et de doubler l'accumulation. Cette compensation exige que le modèle consomme le paramètre `accumulation`. Les modèles de découverte consomment le lot réduit sans garantie de lot global identique. Les échecs après épuisement du budget remontent au demandeur.
- `hpc_train.checkpoint` et `restore` enregistrent poids, optimiseur, ordonnanceur, scaler, états aléatoires Python, NumPy, PyTorch et CUDA, étape, mesures, configuration et essai. Ils s'utilisent après une mise à jour complète. La campagne temporelle possède sa propre sauvegarde par époque dans `models.py`. Le test d'interruption termine réellement un worker avec un code non nul. Un second test détruit un modèle, le recharge avec l'état aléatoire et reproduit la perte suivante à l'identique. Le test de cache tronque un résultat et vérifie que seuls les résultats intacts sont relus. Ces preuves ne couvrent pas une panne matérielle réelle de GPU ou du réseau NCCL.

## Expériences à travail constant

La boucle `vol25.hpc_train` travaille sur 4 096 séquences de longueur 48 et huit canaux, générées avec la graine 42. Elle utilise une projection QKV, quatre têtes d'attention causale, deux couches linéaires avec GELU, une normalisation et trois logits. Le lot global reste à 256. Chaque comparaison comporte un premier passage d'échauffement puis trois passages chronométrés. La médiane exclut le premier. Les mesures synchronisent CUDA et prennent le temps du rang le plus lent. La marche séquentielle CPU utilise deux threads.

Le banc indépendant réalise les mêmes quatre entraînements courts sur 1, 2 puis 4 cartes. Chaque rang traite des permutations distinctes. Le banc d'entraînement unique utilise `torch.distributed.run` et NCCL à partir de deux cartes. Il pose le rang local, partitionne les données avec `DistributedSampler`, règle l'époque et réduit pertes, succès et effectifs. Les tailles non divisibles sont refusées pour éviter tout doublon. L'écriture est réservée au rang zéro. Le calcul DDP ici concerne ce banc d'attention. La campagne multi-modèles utilise les tâches indépendantes.

| Exécution | Médiane en ms | Exemples/s | Gain sur une carte, même travail |
|---|---:|---:|---:|
| CPU, un entraînement | 596,93 | 6 862 | — |
| Une carte, un entraînement | 28,75 | 142 479 | 1,00 |
| Deux cartes, un entraînement DDP | 27,17 | 150 744 | 1,06 |
| Quatre cartes, un entraînement DDP | 25,60 | 160 020 | 1,12 |
| Une carte, quatre entraînements | 112,12 | 146 135 | 1,00 |
| Deux cartes, quatre entraînements | 57,05 | 287 209 | 1,97 |
| Quatre cartes, quatre entraînements | 30,07 | 544 930 | 3,73 |

L'écart maximal entre les 24 logits de contrôle CPU et GPU après entraînement unique est inférieur à 2,4 × 10⁻⁷. Le pic des tenseurs CUDA du rang zéro passe de 83,4 Mo à 27,2 Mo entre une et quatre cartes en DDP. Les RSS maximales des processus à quatre rangs sont voisines de 1,47 Go chacune. Les rangs indépendants conservent environ 83,4 Mo de tenseurs par GPU. La mémoire physique suivie par le pilote inclut aussi les contextes et bibliothèques. Les temps d'attente incluent l'itération du chargeur et excluent la copie vers CUDA.

Le très faible travail par lancement expose un coût initial important. Les premiers passages indépendants durent entre 2,97 et 3,81 s, sans compter l'ouverture des interpréteurs. L'utilisation échantillonnée toutes les 250 ms est souvent nulle durant les importations sur NFS. Les pics d'utilisation par carte atteignent 68, 57, 39 et 7 %. Les débits par heure inscrits dans `trials_h` extrapolent les seuls passages chauds. Pour une campagne complète, utiliser les horodatages du journal du planificateur. Un cache froid absolu du système n'a pas été imposé sur cet hôte partagé.

Sur CPU, 32 768 réplications de bootstrap de blocs de sept jours sur une série synthétique de 730 jours donnent des quantiles identiques. Les temps médians sont de 119,10 ms en séquentiel et 42,74 ms sur quatre processus, soit un rapport de 2,79. Le premier passage parallèle coûte 853,50 ms avec la création des processus. Le pool doit donc être réutilisé pour amortir les petits travaux.

## Choix de précision et arbres

| Variante de l'attention sur une carte | Médiane en ms | Écart maximal des logits de contrôle |
|---|---:|---:|
| FP32 | 26,69 | 0 |
| BF16 | 29,98 | 0,00114 |
| FP16 avec GradScaler | 32,74 | 0,00026 |
| TF32 | 27,52 | 0,00043 |
| Accumulation sur deux micro-lots | 40,86 | 1,49 × 10⁻⁷ |
| Mémoire épinglée et copie non bloquante | 27,82 | 0 |
| Même transfert et un worker persistant, deux lots anticipés | 24,10 | 0 |
| Attention mathématique explicite | 33,09 | 2,38 × 10⁻⁷ |
| SGD fusionné | 26,00 | 0 |
| Compilation PyTorch | 31,03 | 1,19 × 10⁻⁷ |

Le chargeur persistant donne la médiane minimale du banc intégré. Une première exécution séparée plaçait le SGD fusionné de peu en tête. Ce classement dépend du contexte de charge. La compilation prend 17,36 s au premier passage. Le critère de conservation exige un écart maximal de logits de 0,02 et une différence de perte inférieure à 0,005. Le choix est conservé par le banc d'attention, sans généralisation automatique à des réseaux, optimiseurs ou tailles de lot différents.

Les arbres sont entraînés et interrogés sur les mêmes 64 559 lignes d'apprentissage antérieures à 2023 et 14 388 lignes d'inférence, avec les mêmes paramètres, dont 72 arbres et deux threads. La médiane de XGBoost 3.4.1 atteint 0,551 s sur CPU contre 0,206 s sur CUDA. L'écart maximal de probabilité est de 1,19 × 10⁻⁷. L'inférence reçoit des tableaux hôtes et XGBoost utilise DMatrix pour le transfert. LightGBM 4.7.0 n'a pas été compilé avec le moteur CUDA. Le moteur OpenCL disponible a pris 0,727 s contre 0,620 s sur CPU et produit un écart maximal de 0,0572. Le seuil de 0,02 l'écarte. Le meilleur choix mesuré est consigné dans `trees.json` pour chaque bibliothèque. Le contrôle OpenCL est réservé à un hôte sans masque CUDA ni allocation Slurm ou PBS car OpenCL ne suit pas ce masque.

## Preuves et références

Le tableau reprend la campagne intégrée. Une première série a lancé les composants séparément et observé un rapport de débit de 3,96 sur quatre tâches indépendantes et de 1,16 sur un entraînement distribué. Les deux exécutions figurent dans le journal chronologique. Les sorties brutes sont dans `artifacts/hpc/cpu.json`, `gpu1.json`, `gpu2.json`, `gpu4.json`, `optim.json`, `bootstrap.json`, `util.csv`, `trees.json`, `trees.log` et `measure.log`. Leur synthèse se trouve dans `benchmark.json`. Le parcours CPU intégré a aussi été exécuté dans `artifacts/hpc/cpu_check`. Les tests et revues ont leurs traces dans `tests.log` et `review.log`.

Le choix des processus s'appuie sur les [précautions de multiprocessing PyTorch](https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html). Le chargement suit les [options de DataLoader](https://docs.pytorch.org/docs/2.15/data.html). Le banc distribué suit les contrats de [DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) et du [lanceur torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html). La [fiche NVIDIA L40S](https://www.nvidia.com/en-us/data-center/l40s/) décrit le matériel. Les modes d'arbres suivent la [documentation XGBoost GPU](https://xgboost.readthedocs.io/en/stable/gpu/index.html) et les [paramètres de LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
