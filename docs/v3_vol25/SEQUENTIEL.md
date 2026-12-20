# Décider de conserver ou de liquider sur une alerte

## Question et données

Ce lot évalue la gestion d’une correction, conditionnellement à une entrée admissible de la référence. Les seules options apprises sont HOLD et CLOSE_ALL. Le moteur traite les demandes pendantes, les sorties de sécurité, le risque, les cassures de fond, les réanalyses et les ajouts. Son appel au modèle est limité à une nouvelle alerte opposée, hors suspension et priorité de sortie. Aucune action apprise ne peut contourner le plafond.

Les exemples utilisent les alertes de FM et NM, qui conservent le panier. Leur union compte 661 observations dans 326 paniers. Un maintien rejoint la prochaine alerte admissible de la même trajectoire ou sa liquidation. Sa récompense est la variation du net du panier, frais et variation latente inclus. La clôture immédiate termine cette trajectoire d’apprentissage. Sa récompense est la variation de la valeur entre la clôture disponible et l’ouverture accessible une minute plus tard. La friction de référence est déjà provisionnée. Le coût de portage est nul dans cette comparaison. Le facteur d’actualisation est 1 et les valeurs sont divisées par 8 000 pendant l’ajustement. Aucune pénalité de risque n’est incluse dans la récompense.

La somme des récompenses de maintien retrouve le résultat final moins la valeur liquidative à la première alerte. Les variations quotidiennes des portefeuilles hors apprentissage se rapprochent aussi du solde initial et final. Les transitions d’apprentissage ignorent l’opportunité d’un nouveau panier après une liquidation. La simulation de test, elle, suit les comptes jusqu’au bout. Les intervenants FM et NM peuvent observer le même marché. Les 661 états sont corrélés.

Les fenêtres d’apprentissage utilisent 230 états pour 2023 et 361 pour 2024, tous les paniers étant soldés avant la marge de 43 jours précédant l’année de test. Chaque estimation d’entrée avait été produite par la référence à partir des données antérieures à son propre pli. Aucune issue, durée terminale ou raison finale n’entre dans les douze variables d’état. Les plis 2023 et 2024 s’enchaînent sans remise à zéro du portefeuille. Avant 2023, le moteur applique la règle de référence.

**Correction de sélection.** Une première extraction excluait les paniers liquidés plus tard sur une lacune. Les 125 états concernés avaient tous une M1 à l’heure de décision et une ouverture accessible à la minute requise. Le jeu final les inclut. La liquidation pour trou fait partie de la récompense réalisée. La première version, son code, les ajustements et les résultats sont conservés dans `artifacts/v3_vol25/first_sequential/`. L’audit indépendant recalcule le support exact des décisions depuis les journaux FM et NM.

## Comparaisons

- L’arrêt par moindres carrés ajuste une continuation et une valeur de sortie sur constante, variables et carrés. La régularisation quadratique vaut 0,3. L’itération de Bellman couvre la trajectoire d’alertes la plus longue de l’échantillon. C’est une approximation du problème d’arrêt.
- DQN entraîne un réseau à 24 unités tanh sur les deux actions faisables, en 128 lots de 64 transitions simulées à partir des états observés. La copie cible est mise à jour toutes les huit étapes. La perte est la perte de Huber.
- PPO emploie un acteur et un critique séparés, 128 trajectoires en parallèle pendant 64 étapes et quatre passes sur chaque lot. Le rapport de politique est borné entre 0,8 et 1,2 pour l’objectif tronqué. L’avantage utilise une étape de retour et le bonus d’entropie vaut 0,01 dans la perte uniquement. DQN et PPO réutilisent les observations. Les 8 192 transitions par travail ne sont pas des épisodes indépendants.
- La règle hiérarchique compare le déplacement orienté sur six H4 plus le net du panier au repli courant. Cette décision de tendance laisse la gestion des tranches à F ou N. Les autres interventions conservent exactement les limites de sécurité et les critères d’ajout de la référence.

Les expériences avec suffixe I permettent la réanalyse spéciale. Les suffixes E du lot séquentiel retirent tous les instants spéciaux, y compris ceux suivant les ruptures de fond. Cette différence avec E dans les neuf cellules de référence est intentionnelle pour explorer le cas sans réentrée spéciale. Le tableau [sequentiel.csv](../../reports/v3_vol25/comparaisons/sequentiel.csv) identifie explicitement ce choix dans `reverse_enabled`. Les achats et ventes ordinaires restent possibles. Le résultat PPO sur FI varie de −1 810,23 à +7 088,38 entre les graines 42 et 137. Aucun de ces essais exploratoires ne fonde une sélection de stratégie.

Chaque répertoire `artifacts/v3_vol25/sequential/<méthode>-<graine>-<politique>/` contient les six tables du moteur et les scores d’action. Les sorties de DQN sont des valeurs d’action, celles de PPO des logits. Elles ne sont pas les probabilités de franchissement des barrières. Les poids et les états aléatoires sont isolés des réseaux de prévision et des modèles V2.

## Imitation et apprentissage inverse

La procédure locale de V2 sur conserver ou sortir est réutilisée dans un répertoire V3 séparé. Le contrôle apprend sur 1 500 trajectoires artificielles et en évalue 500 séparément. Les scores de Brier sont de 0,15632 en imitation et 0,15580 en apprentissage inverse avec une régularisation de 0,001. La plus grande erreur de poids dans cette configuration est 0,01079. Deux sensibilités supplémentaires modifient la pénalisation ou les transitions. Elles sont conservées dans `irl_recovery.json`.

La collecte aveugle concerne les décisions conditionnelles sur les états FI du navigateur. Aucune vidéo, simulation ou note après révélation n’entre dans un corpus humain. Le protocole exige au moins 100 décisions admissibles, dix sessions et trois actions distinctes. Aucun corpus humain admissible n’était disponible. **IRL humain non évaluable.** Le contrôle synthétique binaire ne valide pas l’extension aux ajouts.

## Commandes locales

```bash
source scripts/v3/env.sh
python -m vol25.v3.sequential --profile research-v3
python -m vol25.v3.review
python -m pytest -p no:cacheprovider -q tests/v3/test_orchestration.py tests/v3/test_peer_ui.py tests/v3/test_review.py
```

Sur une campagne déjà validée, préférer la [reprise intégrée](REPRISE.md).
