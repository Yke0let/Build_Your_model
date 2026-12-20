# Volatility 25 (1s) Index · Détection des impulsions

**Les simulations ne mettent en évidence aucun avantage économique robuste.** Sur les deux années de développement, 2023 et 2024, aucune des 156 combinaisons de scénario et de graine conservant les paramètres de janvier ne dégage de gain net positif les deux années au coût de 0,1 ATR par transaction. La référence fondée sur les fréquences de classe obtient la plus faible perte logarithmique moyenne. Ces résultats ne prouvent pas que toute anticipation soit impossible.

## Livrables disponibles

- [Rapport annuel interactif](reports/annuel-v1/index.html)
- [Catalogue interactif des impulsions](artifacts/catalogue/index.html)
- [Rapport scientifique initial et graphiques](reports/recherche-v2/index.html)
- [Registre des 86 approches](docs/REGISTRE.md)
- [Matrice de couverture](docs/COUVERTURE.md)
- [État persistant et procédure de reprise](docs/ETAT.md)
- [Guide complet d’installation et d’exécution](README.md)

### Livrables V2 · seuil exploratoire de 16 000

- [Rapport HTML interactif et rejeu H4](reports/v2_16000/research/index.html)
- [Synthèse scientifique](reports/v2_16000/research/SYNTHESE.md)
- [Catalogue des motifs neuronaux](artifacts/v2_16000/research/families/index.html)
- [Consultation graphique des voisins](artifacts/v2_16000/tab_tests/research/index.html)
- [Matrice exhaustive de couverture](docs/v2_16000/COUVERTURE.md)
- [État persistant du projet](docs/v2_16000/ETAT.md)
- [Guide de reproduction et commandes](docs/v2_16000/README.md)

### Prévisualiser les pages HTML

Dans cette fenêtre SSH, l’aperçu direct `file://` est refusé par la règle de dossiers approuvés du navigateur. Démarrer donc la tâche VS Code **Prévisualiser les pages HTML du projet** via **Tâches : Exécuter la tâche**. VS Code transfère le port distant 8000; si nécessaire, le transférer manuellement depuis l’onglet **Ports**. Ouvrir ensuite les URL ci-dessous dans le navigateur intégré.

Pages principales :

- [Rapport V2 avec rejeu H4](http://127.0.0.1:8000/reports/v2_16000/research/index.html)
- [Rapport annuel V1](http://127.0.0.1:8000/reports/annuel-v1/index.html)
- [Catalogue V1](http://127.0.0.1:8000/artifacts/catalogue/index.html)
- [Catalogue des motifs V2](http://127.0.0.1:8000/artifacts/v2_16000/research/families/index.html)
- [Voisins V2](http://127.0.0.1:8000/artifacts/v2_16000/tab_tests/research/index.html)

Le serveur est en lecture seule et ne se lie qu’à l’interface locale. Dans le navigateur, `http://127.0.0.1:8000/` affiche l’arborescence du projet; les liens relatifs entre les pages HTML fonctionnent. `Data/` et `reports/` sont inclus dans le dépôt. Les modèles entraînés, journaux et autres artefacts de calcul de `artifacts/` restent locaux et ne sont pas versionnés.

## Trois résultats à consulter

1. **Catalogue descriptif**. [Les filtres du catalogue](docs/CATALOGUE.md) permettent de retrouver 46 259 mouvements et 185 036 instantanés antérieurs. Ouvrir une ligne pour voir les bougies précédentes et retrouver les décisions proches. Un pivot peut dépendre du futur. Il ne déclenche aucune décision rétroactive.
2. **Détecteur causal**. À chaque clôture M1, le détecteur donne les probabilités de baisse, de neutralité et de hausse, un signal avec abstention, l’entropie, les estimations d’excursions, de recul, de durée et de correction et leur dispersion entre arbres. Le signal combine 35 prévisionnistes. [Les entrées et seuils](docs/MODELES.md) sont figés avant la période. Le [rejeu du consensus](scripts/detecteur.py) est distinct du mode paper de la CLI, qui vérifie la référence logistique plus légère.
3. **Simulateur**. Le [moteur événementiel](docs/SIMULATION.md) suit les entrées et sorties avec coûts. Le rapport annuel juxtapose chaque trajectoire à ses 32 témoins. Le [test de sensibilité des sorties](docs/TEMOIN_SORTIES.md) montre que les conclusions relatives aux témoins dépendent du mode de liquidation. Les gains restent en unités d’ATR, sans conversion monétaire.

## Portée et calendrier

Le protocole est dans [configs/protocole.json](configs/protocole.json) et [docs/PROTOCOLE.md](docs/PROTOCOLE.md). La première ouverture M1 disponible date du 4 juin 2020. Les 21 exports contiennent 2 932 421 minutes jusqu’au 31 décembre 2025, avec 859 minutes absentes. L’indication « 1s » appartient au nom du produit. Les barres les plus fines durent une minute. Le prix Bid ou Ask exact, les spécifications de contrat et l’ordre des extrêmes intraminute ne sont pas certifiés. La [revue des données](docs/DONNEES.md) détaille les hypothèses.

Les variables sont datées à la clôture et le premier prix d’entrée retenu est l’ouverture M1 strictement ultérieure. La [cible](docs/EVENEMENTS.md) principale cherche un mouvement de deux ATR en 60 minutes avec une limite adverse et un recul maximal d’un ATR. L’ATR est la moyenne des étendues vraies des quatorze M15 achevées. Les simulations utilisent toutes les décisions, y compris celles dont la cible ne sera jamais résolue. La classification ne compte que les cibles résolues.

| Expérience | Données de développement | Lecture des résultats |
|---|---|---|
| Parcours court | Juillet 2022, dix jours d’apprentissage puis calibration et trois jours observés | [Contrôle fonctionnel CPU](reports/smoke-cpu/index.html) |
| Recherche initiale | 45 jours puis cinq jours de calibration, cinq jours observés début janvier 2023 et 2024, graines 42 et 137 | [86 scénarios, dont 61 prévisionnistes](docs/REGISTRE.md). Les 204 entraînements de la partie neuronale incluent les ablations. |
| Validation progressive | Historique croissant ou fenêtres glissantes, 1 372 plis couvrant 2023 et 2024 | [82 essais de référence](docs/LONG.md). Aucun double succès annuel. |
| Politiques | Prédictions chronologiques sur 2023, politiques figées en 2024 | 16 bilans locaux non versionnés. Douze abstentions dans la projection commune, quatre pertes. |
| Prolongement de 90 jours | À partir du 6 janvier de chaque année, sans nouvel ajustement | [244 bilans](reports/annuel-v1/90-jours.csv). Les deux succès sur les deux fenêtres échouent au stress de 0,2 ATR. |
| Années entières | 2023 et 2024, poids et seuils de janvier figés | [312 bilans](reports/annuel-v1/results.csv), dont 9 positifs et 16 sans transaction. Les 11 écarts significatifs après correction de Holm correspondent tous à des pertes nettes. |

Les deux prolongements sont exploratoires et incluent des dates déjà examinées. Les graines réemploient les mêmes observations. Les 128 379 624 triplets de probabilités annuels et les 574 187 transactions simulées correspondent à des méthodes concurrentes. Les 1 052 292 décisions distinctes ne sont pas indépendantes. Le test de 2025 reste fermé faute de preuve que la période est inédite. Seul l’audit de qualité inclut cette année. Aucun historique 2026, exemple annoté ou journal de démonstration humaine n’a été trouvé. Aucun ordre réel n’est émis.

## Vérifier immédiatement le projet existant

Exécuter depuis le dossier contenant ce fichier. Les scripts accèdent à des poids et caches locaux de confiance.

```bash
source .venv-clean/bin/activate
sha256sum -c docs/PROTOCOLE.sha256
sha256sum -c docs/LIVRAISON.sha256
python scripts/validate_run.py --run-id recherche-v2
python scripts/controle_annuel.py
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest
ruff check src tests scripts
ruff format --check src tests scripts
```

La [vérification du gel](docs/VERIFICATION.md) lit les empreintes sans désérialiser les modèles. [Le contrôle annuel](docs/CONTROLE_ANNUEL.md) recalcule notamment les calendriers et les statistiques. Le dossier `artifacts/verify` contient les comptes rendus originaux. Les contrôles navigateur sont facultatifs et isolés dans un environnement distinct. Voir [NAVIGATEUR](docs/NAVIGATEUR.md).

## Réinstaller séparément

La distribution testée est Linux x86-64, Python 3.13.13 et PyTorch 2.15.0 avec CUDA 13.2. L’environnement propre fourni est `.venv-clean`. Pour créer une autre installation avec uv et l’interpréteur de cette machine, choisir un dossier neuf. Le verrou fixe les versions de 69 distributions. Le projet local est installé ensuite.

```bash
.venv/bin/uv venv .venv-reproduction --python /home/apps2/mambaforge/bin/python
UV_LINK_MODE=copy .venv/bin/uv pip sync --python .venv-reproduction/bin/python requirements.lock
.venv/bin/uv pip install --python .venv-reproduction/bin/python --no-deps --no-build-isolation -e .
.venv/bin/uv pip check --python .venv-reproduction/bin/python
source .venv-reproduction/bin/activate
```

## Chaîne de calcul exécutée

Les commandes de génération écrivent dans `artifacts/` et `reports/`. Les identifiants ci-dessous désignent les campagnes locales terminées. Pour les consulter, commencer par les contrôles ci-dessus. La reprise vérifie les signatures. Pour changer le protocole, créer une expérience distincte et conserver le gel et ses données sources.

```bash
python -m vol25 doctor
python -m vol25 audit --root Data
python -m vol25 prepare
python scripts/catalogue.py --export index.html
python -m vol25 run --profile smoke --devices cpu --run-id smoke-cpu
python -m vol25 benchmark --devices auto
python -m vol25 long
python -m vol25.rl_study
python -m vol25 run --profile research --devices auto --run-id recherche-v2
python -m vol25 resume --run-id recherche-v2
python -m vol25 replay --mode paper --run-id recherche-v2
python -m vol25 replay --mode demo --run-id recherche-v2
python -m vol25 report --run-id recherche-v2
python -m vol25 evaluate --frozen artifacts/recherche-v2/frozen.json
```

La dernière commande consigne un refus explicite dans le fichier local `artifacts/refusal.json`. Aucun test final n’est consommé. Les flux Deriv et MT5 restent désactivés. Les tests de connecteurs et la mesure locale recourent à des flux simulés. Les détails de l’interface et les limites de compatibilité du terminal Windows sont dans [DONNEES](docs/DONNEES.md).

### Détecteur et prolongements

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
for year in 2023 2024
do
  for seed in 42 137
  do
    CUDA_VISIBLE_DEVICES="" python scripts/detecteur.py --day "${year}-01-01" --seed "$seed"
  done
done
python scripts/extension.py
python scripts/annuel.py
python scripts/risque_annuel.py
python scripts/seuils.py
python scripts/temoin_sorties.py
python scripts/bilan.py
```

Le détecteur lit les barres du pli et ne consulte la référence qu’après inférence. Les sorties sont dans `artifacts/detector/recherche-v2/DATE/GRAINE/`. Pour limiter un diagnostic, ajouter par exemple `--limit 256`. La [parité par modèle](docs/PARITE_MODELES.md) identifie six changements d’alerte sur CPU, aucun pour le consensus. Le détecteur complet de chaque année et graine est dans `artifacts/risque_annuel/ANNÉE/GRAINE/detector.parquet`. Les 35 184 alertes cumulées sur les deux graines sont très déséquilibrées, avec 34 582 hausses et 602 baisses. Sur les décisions résolues, les arbres de risque ne surpassent la moyenne d’apprentissage dans aucune des 40 comparaisons d’erreur quadratique moyenne. Voir [les mesures du risque](reports/annuel-v1/risque.csv) et [les contrôles](docs/REVUE_RISQUE.md). La [sensibilité du seuil](docs/SEUILS.md) conserve des résultats nets négatifs pour les 16 comparaisons aux deux niveaux de coût.

Les fichiers `index.json`, `times.npy` et `probabilities.npy` de chaque prolongement associent méthodes, dates de décision en secondes UTC et triplets dans l’ordre baisse, neutre, hausse. Les quatre dossiers de `annuel-v1` ajoutent les signaux, les courbes, les cibles séparées, les transactions et les écarts quotidiens. Le champ `start` du manifeste est la frontière du pli de janvier. Les bornes précises d’apprentissage et de calibration se trouvent dans le `fold.json` du pli source.

Les deux plans de prolongement renvoient au manifeste `recherche-v2` présent sur cette machine. La synthèse croise aussi les sorties du contrôle RL et du test de sensibilité. Une nouvelle campagne avec d’autres empreintes nécessite des plans et sorties distincts. Les plans d’origine doivent continuer de désigner les preuves publiées.

## Calcul et traçabilité

Le [banc d’inférence](docs/BANC_INFERENCE.md) conserve dans le fichier local `best.json` les réglages stables mesurés par modèle et par famille. Sur le pli de janvier 2024 et la graine 42, 347 configurations sur 364 respectent les seuils numériques et les signaux. Ces choix ne modifient pas les calculs gelés.

Les [mesures de calcul](docs/CALCUL.md) ont été réalisées sur 32 cœurs physiques, 64 threads, 1 006,9 Gio de mémoire et quatre NVIDIA L40S. Le profil de recherche limite la concurrence à quatre travailleurs. Le débit mesuré sur le banc d’attention est multiplié par 3,73 pour des tâches indépendantes et par 1,12 pour un entraînement distribué. Ces facteurs ne s’appliquent pas automatiquement à la campagne. La comparaison du scanner favorise le calcul séquentiel. Les expériences de [découverte](docs/DECOUVERTE.md) et les réseaux temporels sont des variantes compactes documentées.

La [matrice](docs/COUVERTURE.md) consigne les auteurs, relecteurs, tests, commandes et preuves. Le [carnet](docs/ETAT.md) consigne les interruptions, les reprises et les restrictions. Les empreintes protègent la cohérence des fichiers locaux. Le répertoire initial ne contenait aucun dépôt Git.
