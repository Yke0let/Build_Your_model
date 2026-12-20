# V3 · Lancement, vérification et reprise

## Ouvrir le travail

Depuis le dossier du projet, ouvrir [l’atelier](../../reports/v3_vol25/index.html) dans Chromium, en conservant son sous-dossier `studio/`. Le chemin absolu sur cette allocation est `/home/31940242/AI FOR SCIENCE/PERSONAL/reports/v3_vol25/index.html`. Pour les décisions sans futur, ouvrir directement [la session aveugle](../../reports/v3_vol25/index.html#blind). Le rapport fonctionne en fichiers locaux, sans serveur. Les fichiers V3 ne remplacent pas l’atelier HTML initial.

Lire la [synthèse](../../reports/v3_vol25/SYNTHESE.md), les [repères vidéo](../../reports/v3_vol25/VIDEOS.md), la [couverture](COUVERTURE.csv) et le [protocole](PROTOCOLE.md). Les montants sont des unités de prix pondérées. Les ordres sont simulés.

## Visite en cinq minutes

1. **Rejeu** · A1 à l’ouverture puis à la clôture. Lire ce qui est connu à 16 h, sans révéler la bougie suivante. Décomposer H4 en minutes et utiliser la règle.
2. **24 janvier** · Passer à B6, saisir un choix puis révéler. Comparer la position réelle FI avec la ligne acheteuse imposée. Les politiques S, F et N et l’ajout imposé sont affichés séparément.
3. **Transitions** · Suivre le 27, le 29 puis le 4 février. Distinguer l’ordre de liquidation, son remplissage, l’estimation du sens opposé et la réponse. Cliquer sur le solde pour voir le grand livre.
4. **Comparer** · Synchroniser NI et FI, puis SI et FI. Ouvrir le premier écart et désactiver un ajout. Comparer la simple contribution de la tranche à la trajectoire recalculée.
5. **Motifs & modèles** · Ouvrir deux voisins dont un échec, examiner l’ablation d’une unité et les quantiles. Visiter Gestion apprise. Dans Carnet, exporter la session. Réserver le mode aveugle distinct aux observations inédites pour le participant.

Le [guide d’utilisation](ATELIER.md) décrit les commandes et les limites de la collecte. Les essais Chromium sont archivés sous `artifacts/v3_vol25/studio/`.

## Environnement local

Exécuter les commandes dans Bash, depuis `/home/31940242/AI FOR SCIENCE/PERSONAL`. Le lanceur repositionne le dossier à la racine et charge `scripts/v3/env.sh`. Il utilise `.venv-clean/bin/python`, Python 3.13.13, PyTorch 2.15.0+cu132 et les modules locaux du kit. Les essais navigateur utilisent `.venv-qa/bin/python` avec Chromium déjà installé dans `.venv-qa/browsers`. Les caches CUDA, Python scientifique, Ruff et les temporaires sont placés dans le périmètre V3. Aucune installation ou clé de connexion n’est nécessaire.

La campagne a vu 64 CPU logiques, 32 cœurs physiques, quatre L40S et environ 1 007 Gio de RAM visible. La mémoire visible de l’hôte ne constitue pas un quota garanti. Le budget est plafonné par `vol25.hpc.budget`. Le groupe de 15 processus spawn utilise une file de 30 tâches maximum. Les threads de bibliothèques numériques sont limités à un par processus. Les grands tableaux de prix sont mappés en lecture seule. Un portefeuille est traité chronologiquement en entier. Les travaux neuronaux utilisent un processus par carte, pour les couples 2023 ou 2024 et graine 42 ou 137. Les [temps et mesures GPU](../../reports/v3_vol25/comparaisons/modeles/entraînement.csv) sont séparés des [mesures de précision](../../reports/v3_vol25/comparaisons/modeles/precision.csv).

Le diagnostic indique un client PBS présent mais aucun identifiant de tâche ni durée restante dans l’environnement. Le lanceur ne soumet aucune nouvelle allocation. `--detach` utilise `nohup` et `setsid`, redirige les trois flux et publie PID et journal. Ce processus peut survivre à une fermeture de terminal. L’arrêt du nœud ou la révocation de l’allocation exige une reprise sur une allocation autorisée. Aucune durée de calcul restante n’est supposée.

## Commandes exactes

```bash
cd '/home/31940242/AI FOR SCIENCE/PERSONAL'
scripts/v3/run.sh status
scripts/v3/run.sh doctor
scripts/v3/run.sh --detach research --profile research-v3
```

La dernière commande enchaîne diagnostic, données, pilote et contrôle navigateur, grille déterministe, variantes, prévisions, apprentissage séquentiel, comparaisons, audits indépendants, atelier, tests, rapports et vérification. Le profil est explicite. Sans ce profil, `research` refuse de démarrer. Un lancement au premier plan utilise `scripts/v3/run.sh research --profile research-v3`. Lancer une seule des deux formes.

Pour continuer après interruption ou certifier la campagne terminée, exécuter les commandes suivantes.

```bash
scripts/v3/run.sh status
scripts/v3/run.sh resume
```

Le journal de session `artifacts/v3_vol25/orchestration/session.json` conserve le profil initial, l’étape, les succès et les erreurs. Les sessions passées sont archivées sous `orchestration/history/`. Le dernier superviseur détaché est dans `logs/last.pid`, le fichier horodaté donné par le lanceur contient ses traces. `status` rapproche le journal et les processus réellement visibles. Une étape en cours dans un journal sans processus vivant peut correspondre à un arrêt brutal. Les verrous de fichiers cessent de bloquer à la disparition du détenteur. Ne pas effacer les fichiers de verrou ou les points de reprise.

Sur une livraison intacte, `resume` contrôle les empreintes puis retourne sans recalcul scientifique. En cas d’interruption il reprend le profil sauvegardé, réévalue les dépendances, réutilise les étapes valides et rejoue celles qui manquent. Les fichiers `.checkpoints/*.json` sont liés aux fichiers d’entrée, aux paramètres et aux productions. Le moteur sauvegarde l’état du panier, le solde, les lignes, les demandes et l’historique, y compris une demande en attente. Les expériences déterministes sont reprises par portefeuille, les ajustements séquentiels courts par étape complète avec graines fixes, les deux réseaux par pli, graine et époque. Une campagne sans profil de recherche ne reçoit pas d’autorisation implicite pendant la reprise.

Opérations isolées utiles, sur les dépendances existantes, sans nouvel ajustement de modèle.

```bash
scripts/v3/run.sh prepare
scripts/v3/run.sh pilot
scripts/v3/run.sh compare
scripts/v3/run.sh replay
scripts/v3/run.sh report
scripts/v3/run.sh verify
```

`prepare` reconstruit ou valide les traces temporelles et entrées du pilote. `pilot` vérifie A et B6, les neuf trajectoires continues du pilote, les quatre séquences isolées, les interruptions et les mutations. `compare` lit les neuf comptes et les témoins. `replay` assemble l’atelier et exécute Chromium. `report` régénère les documents mesurés et le manifeste après tests. `verify` contrôle les audits, la suite locale, les empreintes et l’existence des pièces. Après une modification, privilégier la reprise complète. Une réédition de rapport isolée ne valide pas une modification scientifique.

Les commandes détaillées des composants sont décrites dans [Données](DONNEES.md), [Simulation](MOTEUR.md), [Gestion apprise](SEQUENTIEL.md), [Modèles](MODELES.md), [Statistiques](STATS.md), [Atelier](ATELIER.md) et [Audit](AUDIT.md). Les relectures croisées sont consignées dans [l’audit des lots 1 et 4](AUDIT.md), [la contre-analyse du lot 2](REVUE_1.md), [la vérification des modèles et des scanners](REVUE_2.md), [l’audit technique du lot 6](REVUE_3.md) et [la revue de l’atelier](REVUE_4.md).

## Intégrité et limites

Le registre extrait du cahier des charges et les paramètres fixés avant les performances figurent dans [GEL.sha256](GEL.sha256). Les archives V2 et V2.2 concordent avec les manifestes locaux. Le manifeste V1 différait déjà sur `README.md` et `.gitignore` au premier diagnostic. Leur état initial est conservé dans `checks/initial.sha256`. Le diagnostic vérifie cet état directement. Les versions de travail antérieures à la correction du repli et de l’apprentissage sont isolées sous `before_drawdown/` et `first_sequential/`. Les journaux conservent aussi les essais interrompus.

Le calendrier de la V3 s’arrête avant toute disponibilité de 2025. La dernière M1 admissible clôture le 31 décembre 2024 à 23 h 59 UTC. Les étiquettes dont la durée V2 incluait la dernière minute ouverte en décembre ont été reconstruites avec le scanner sur les seules données admissibles. Aucun ordre n’est envoyé. Aucun moteur n’utilise les extrêmes ou les dates des films pour décider.
