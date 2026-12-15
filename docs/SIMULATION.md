# Simulation et apprentissage de politiques

## Contrat et limites

Tous les comptes et ordres sont fictifs. Les résultats sont exprimés en unités d’ATR figées à la décision. Les paramètres de référence figurent dans `configs/sim.json`. Le scénario de base débite un coût synthétique aller-retour de 0,1 ATR. Il ne dépend ni du spread en points présent dans l’export, ni d’une devise. Les spécifications du contrat, la taille du point, le pas de prix et les commissions réelles n’ont pas été fournis.

Le moteur `vol25.sim.simulate` accepte un tableau de signaux −1, 0, 1 aligné sur les minutes et un tableau d’ATR. Chaque ligne du journal référence la décision par son identifiant UTC et le modèle ou la règle par `source`. La première exécution admissible suit strictement la décision. Une seule position est active. Après sa sortie, le moteur attend la prochaine barre de décision. Un défaut de continuité interrompt la trajectoire sur la dernière clôture valide. La fin de l’échantillon entraîne une liquidation au dernier cours disponible. Ces sorties de diagnostic sont indiquées par `incident` ou `end`.

Les modes d’entrée sont les suivants.

| Option | Traitement |
|---|---|
| `immediate` | Ouverture strictement postérieure, i+2 avec le délai par défaut |
| `confirmation` | Demande un mouvement strictement dans le sens de la position à la clôture de contrôle, puis attend l’ouverture suivante strictement postérieure |
| `invalidation` | Annulation si la correction atteint au moins 0,25 ATR à la clôture de contrôle |
| `pullback` | Ordre limite à 0,25 ATR de repli, valable cinq minutes et arrondi vers l’intérieur du prix autorisé |
| `abstain` | Aucun engagement |

En cas de double touche sur une barre, le stop prévaut. Le paramètre `optimistic=True` mesure l’autre borne. La même incertitude existe si un objectif a pu précéder le remplissage d’un ordre limite. Une série de ticks ordonnés fournie en colonnes `time`, `bid`, `ask` sert à lever l’ambiguïté lorsque le franchissement est identifié. Les minutes seules ne révèlent ni l’instant intraminute d’un ordre limite ni l’ordre des extrêmes. `fill_time` est alors l’ouverture de la minute de remplissage et `exit_time` sa borne de sortie exclusive. Les excursions hautes et basses sont des bornes descriptives de la barre.

Avec `cost=0` et un `point_size` explicitement vérifié, le moteur traite les OHLC comme Bid et reconstruit un Ask en ajoutant le spread de la barre en unités de prix. L’achat se fait à l’Ask, la vente au Bid. Le seul spread payé est celui de l’entrée longue ou de la sortie courte. Le contrat rejette l’ajout simultané d’un coût synthétique et d’un spread natif. Glissement par jambe, commission aller-retour, détention par minute, taille, limites, pas de taille, pas de prix et rejets explicites sont paramétrables. L’agrégation des frais reste visible transaction par transaction. Une hypothèse de spread constant sur une minute n’est justifiée que dans un scénario.

Le calcul Python et le calcul Numba suivent le même moteur événementiel. La parité est vérifiée transaction par transaction pour les cinq modes sur une série synthétique avec rupture. Des cas manuels séparés contrôlent le montant des coûts, les deux bornes, l’ordre connu par ticks, les arrondis et les rejets.

```python
import json
from pathlib import Path
from vol25.data import load_m1, features
from vol25.rules import signals
from vol25.sim import simulate, diagnostics

df = load_m1(start="2023-01-01", end="2023-01-20")
atr = features(df, ("M15",)).M15_atr14.to_numpy()
params = json.loads(Path("configs/sim.json").read_text())["execution"]
journal = simulate(df, signals(df).breakout.to_numpy(), atr, **params)
print(diagnostics(journal, len(df)))
```

Le ratio réalisé divise le gain net moyen des gagnants par la perte absolue moyenne des perdants. Le profit factor utilise les sommes. La rotation compte les deux jambes. Le drawdown et sa durée se fondent sur le capital réalisé aux sorties. Le risque extrême est le quantile à 1 % des résultats par transaction. Les ratios de Sharpe et Sortino utilisent les sommes journalières UTC, les périodes inactives, un seuil nul et une annualisation par racine de 365. Une valeur non estimable reste absente.

Une cible à 10 ATR pour une perte maximale théorique de 1 ATR ne garantit aucun rapport réalisé de 10. Dans les quatre plis pilotes de cinq jours, la stratégie `ratio_10` a effectué respectivement 18, 12, 13 et 15 transactions. Les rapports nets réalisés ont été 0,76, 1,31, 0,41 et 0,89. Les expirations à 60 minutes et les frais font partie des résultats. Source locale dans `artifacts/pilot-research/results.csv`.

## Environnement, imitation et récompenses

`vol25.rl.Market` suit l’interface Gymnasium. L’observation utilise les trois probabilités hors apprentissage, le corps normalisé, les expositions courante et en attente, les niveaux de protection, le capital, le drawdown, l’âge, le gain latent et la disponibilité. À chaque étape le moteur exécute la décision de l’étape précédente et met la nouvelle instruction en attente. Le journal distingue le temps du signal exécuté de celui de l’action courante. L’épisode s’arrête en cas d’incident, de drawdown atteignant cinq ATR ou en fin de bloc. La longueur habituelle est 256 minutes.

DQN et PPO discrets choisissent attendre à plat, acheter, vendre, conserver, réduire de moitié, sortir ou resserrer la protection. PPO continu et SAC choisissent une exposition de −1 à 1 et une protection entre 0,5 et 1 ATR. L’ajout à une position de même direction conserve l’horloge de risque et combine les sensibilités au prix. La sortie après 60 minutes reste active. Les frais par variation d’exposition sont de 0,05 ATR par unité. La récompense explicite correspond au mouvement du portefeuille moins les frais et une pénalité de 0,002 fois l’exposition au carré. Les historiques indiquent les composantes séparément ainsi que les dérives d’exposition entre les deux moitiés du bloc.

Les algorithmes utilisent [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html), deux environnements d’apprentissage simultanés et des réseaux de deux couches de 32 unités. Les nouveaux plis réinitialisent les mémoires et les politiques. Les prédictions de la campagne courte sont celles de la régression logistique brute, ajustée avant le bloc de démonstration. Les politiques figées sont évaluées par lots d’épisodes indépendants.

L’expert causal compare les probabilités de hausse et de baisse avec un seuil d’écart de 0,035, réduit le risque après dégradation, et peut protéger une position positive. Les états, actions, transitions et dates de démonstration figurent dans `demos.npz`. Un CSV humain optionnel à colonnes `decision_time` et `action` est accepté seulement sur les décisions d’apprentissage. Sa disponibilité historique devrait être attestée avant utilisation. Aucun exemple humain n’a été fourni.

Le clonage comportemental apprend les actions par entropie croisée. Une variante isolée dans `oracle_train_only` imite une décision rétrospective connaissant le mouvement de la prochaine barre exécutable de l’apprentissage. Les mesures de cette variante sont purement diagnostiques. Les fichiers `*_timing.parquet` rapportent après évaluation le décalage avec la meilleure ouverture ultérieure de la position, l’écart de prix, la correction, le score annoncé et le résultat.

La variante [AIRL](https://imitation.readthedocs.io/en/latest/algorithms/airl.html) entraîne une récompense dépendant de l’état et de l’action, ainsi qu’un potentiel d’état. Le logit du discriminateur vaut
`g(s,a) + 0,99 × (1−fin) × h(s') − h(s) − log π(a|s)`.
Trois alternances mettent à jour le discriminateur puis un générateur PPO sur le logit, avec copie de la politique antérieure pendant chaque phase. Une politique PPO indépendante réapprend ensuite sur la seule récompense figée `g`. Les poids de cette récompense sont dans `reward.pt`. Le témoin à deux contextes et deux actions vérifie que la récompense apprise classe l’action correcte pour chacun. Les deux graines ont obtenu 100 % au témoin. Le problème de marché admet plusieurs récompenses compatibles avec les démonstrations.

## Étude longue hors apprentissage

```bash
python -m vol25 long
python -m vol25.rl_study
python -m pytest -q tests/test_sim.py tests/test_rl.py tests/test_review_quant.py
```

Le second module contrôle les empreintes, le calendrier et les résolutions des prédictions logistiques glissantes sur 45 jours d’apprentissage et 5 d’observation. Chaque graine a 525 389 décisions de 2023 pour échantillonner ses épisodes et 526 903 décisions de 2024 pour l’évaluation. La politique est figée avant 2024. Le fournisseur des probabilités reste réentraîné chronologiquement à partir des seules cibles arrivées à maturité. Le budget est de 8 192 pas par algorithme de RL explicite. AIRL réalise en plus ses alternances adversariales. Les essais ne constituent pas une démonstration de convergence.

Deux lectures sont nécessaires. Les journaux `*_portfolio.parquet` décrivent les expositions continues et les actions réellement simulées dans chaque environnement. La comparaison économique commune projette l’exposition souhaitée sur −1, 0 ou 1, avec abstention jusqu’à une amplitude de 0,1 incluse. Elle passe ces propositions au même simulateur que les autres méthodes. Une politique peut ainsi conserver de faibles expositions dans son journal et ne déclencher aucune transaction dans la comparaison commune. Le témoin apparié conserve les durées et directions, puis décale aléatoirement les entrées. La comparaison porte sur l’ensemble des règles d’entrée et de sortie.

| Méthode | Graine | Transactions communes | Net ATR | Écart journalier au témoin | Exposition |
|---|---:|---:|---:|---:|---:|
| Règle sur probabilités | 42 | 1 532 | −104,46 | −0,159 | 12,69 % |
| Règle sur probabilités | 137 | 1 480 | −128,00 | −0,196 | 12,06 % |
| DQN | 137 | 6 185 | −538,58 | −0,371 | 51,06 % |
| PPO continu | 137 | 11 415 | −983,45 | −0,480 | 93,85 % |

Les douze autres combinaisons de méthode et de graine, dont AIRL et les deux clonages, se sont abstenues dans la projection commune. Les 16 valeurs p ajustées par Holm valent 1. Les journaux natifs de PPO continu ont donné −279,28 et −1 777,19 ATR, ceux de SAC −59,93 et −86,94 ATR. La couverture de l’environnement signale 5 605 transitions avec données invalides ou rupture par graine. Les fourchettes de probabilité et les résultats ne soutiennent aucune conclusion favorable. Par exemple, la règle en graine 42 anticipait 12,31 % de succès sur ses alertes résolues et en a observé 10,96 %. Les mesures demeurent exploratoires.

Les premières sorties sont dans `artifacts/rl_long`, avec `results.csv`, `run.log`, puis les dossiers par graine et empreinte. Chaque fichier `done.json` contient les empreintes et les mesures du lot. Le calcul a duré 121 et 130 secondes en parallèle sur CPU. Le premier contrôle de répétition a été interrompu volontairement au démarrage pour attendre la nouvelle empreinte de l’étude longue. Voir `artifacts/rl_recheck/aborted.log`. Après mise à jour de l’étude, les probabilités et signaux de l’ensemble des minutes se sont avérés identiques pour les deux graines dans `artifacts/rl_recheck/predictions_check.json`. Le contrôle de répétition est lancé par `python artifacts/rl_recheck/recheck.py`. La commande principale reprend par graine et recalcule les sorties incomplètes si nécessaire. En cas d’interruption volontaire, vérifier le PID inscrit dans `run.json` et arrêter uniquement le processus de cette campagne par SIGINT.

La répétition sur l’environnement propre est terminée. Les deux sources finales sont `b09622dee77882ea7067` pour la graine 42 et `50660bfdce7139c1ea74` pour la graine 137. Le calcul a duré respectivement 123,26 et 126,48 secondes en parallèle. Les 16 scénarios reproduisent exactement les signaux et les transactions du premier passage, avec les nouveaux identifiants des sources. Les métriques communes sont égales à la tolérance absolue de 10⁻¹⁰ et relative de 10⁻⁸. Les traces finales sont `artifacts/rl_recheck/results.csv`, `artifacts/rl_recheck/parity.json` et `artifacts/rl_recheck/run.log`. Pour cette étude RL, le champ `paired_lower_simultaneous` est calculé avec un seul contraste à la fois. Seule la colonne `p_holm` corrige simultanément les 16 comparaisons.
