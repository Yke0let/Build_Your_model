# Revue indépendante du lot 4

## Atelier du lot 5

Examen de la génération des paquets, des cinq modules JavaScript de l’atelier, des primitives réutilisées et du scénario Chromium du lot 5. Le journal local du lot 5 a enregistré douze contrôles, 310 requêtes locales, aucune erreur et aucun accès externe. Ce relevé porte sur l’édition disponible pendant la revue, avant réédition des deux tables manuelles et des modèles séquentiels.

Une seconde navigation indépendante dans Chromium hors ligne a couvert une session entière à 360 × 780. Les quatre décisions ont été justifiées et verrouillées, chacune depuis le préfixe courant. Douze ressources ont été chargées avant révélation dont exactement quatre paquets aveugles. Aucun journal historique ni fichier global de résultats n’était chargé. Les quatre réponses ont été reclassées en exploration après révélation. Sur le même navigateur élargi à 1 280 × 850, les fiches de liquidation, de réanalyse et de valorisation des inversions ont été ouvertes successivement pour SI, FM et NE. Sur les 21 ressources de ce parcours, toutes utilisaient le schéma local file. Aucune erreur de page.

| Point contrôlé | Constat et limites |
|---|---|
| Horloge commune et cours | La disponibilité des bougies se mesure à leur clôture. Le mode historique permet lecture, vitesse, pas M1/H4, règle et vue interne M1. Une agrégation partielle avec lacune est explicitement désactivée. |
| Décisions et risque | Chaque pas porte l’heure UTC, l’action, la raison, la variation observée et les restrictions. Le test indépendant reconstruit quantité, prix moyen pondéré, latent, réalisé, frais et risque à partir des seules lignes publiées. Il vérifie 92 891 états des neuf politiques. Entre les pas, l’état de compte est celui de la dernière décision indiquée. |
| Transitions | Les 38 145 réévaluations ont été rapprochées des sorties et des nouvelles décisions. Les douze demandes REVERSE ont un signal opposé et une probabilité strictement supérieure au seuil. Plusieurs attentes peuvent relever d’une même liquidation. |
| Comparateur | Matrice de quatre politiques et cinq témoins, premiers écarts, variantes FI, retrait de ligne à sorties fixes puis réexécution. Les retraits individuels montrent les montants terminaux. Les courbes complètes sont réservées aux politiques publiées. |
| Prédictions et preuves | Direction de référence, support, quantiles, source, légende du seuil et empreintes sont séparés des diagnostics complémentaires. L’interface précise l’absence de modèle aligné aux instants spéciaux. Les ablations et les sorties des voisins sont rétrospectives. |
| Carnet et aveugle | Le mode dédié #blind dispose de quatre observations H4 consécutives et ne précharge aucune suite. Les réponses concernent le portefeuille FI observé. Elles ne modifient pas sa trajectoire. Une révélation explicite invalide la session. Le parcours vidéo reste exploratoire avec des repères connus. |
| Persistance et accès | Archivage local et export JSON, CSV, Markdown. Import exploratoire. Un stockage navigateur modifiable ne certifie pas une provenance humaine. L’auteur doit pouvoir déclarer sa connaissance de la période. Le mobile testé est une émulation Chromium. |

Les preuves sur les fichiers déjà publiés sont reproductibles avec les commandes suivantes.

```bash
source scripts/v3/env.sh
python -m pytest -q -p no:cacheprovider tests/v3/test_peer_ui.py
```

Résultat de cette revue après correction de l’échantillon séquentiel, onze tests réussis. La suite du lot 5 contrôle séparément toutes les fenêtres aveugles, les repères, les courbes quotidiennes, les contrastes et la chronologie des voisins. Une réédition par le responsable de campagne doit aussi être suivie du scénario navigateur du lot 5.

## Contrôles du lot 4 sur les modules complémentaires

La première extraction séquentielle conservait 536 alertes sur 661. Elle excluait par anticipation 125 observations dont le panier finirait sur une lacune. Le responsable de campagne a corrigé cette sélection. Le test révisé retrouve exactement chaque alerte des politiques FM et NM, y compris les 125 issues sur lacune. Les 536 autres se répartissent en 462 ruptures, 63 replis et 11 pertes. La récompense de maintien additionnée à la valeur initiale de la première alerte retrouve le résultat terminal de chaque panier. Les métadonnées d’apprentissage sont rapprochées de la coupure à 43 jours avant le pli. Le motif futur de sortie et le résultat final sont exclus des variables de décision. Les témoins séquentiels FE et NE interrogent seulement les clôtures H4, ce qui les distingue des politiques E du registre après rupture de fond.

Le 24 janvier, les choix S, F et N depuis la même ligne fictive du 18 ont été séparés de l’ajout imposé. Aux deux horloges, les trois choix ordinaires conservent le panier faute de nouvelle continuation. Seule l’intervention explicitement imposée ajoute une ligne. Le test vérifie les quatre cas dans le fichier corrigé et leur état initial commun. Toutes ces valeurs restent hors des résultats des neuf politiques. La vérification des empreintes a signalé au responsable la nécessité de republier les deux tables manuelles après cette correction.

Le durcissement proposé pour le carnet a également été intégré au code source afin d’invalider rétroactivement les réponses antérieures d’une session lorsqu’une étape ultérieure correspond à un instant déjà visité en mode révélé. L’absence d’accès externe ou de révélation explicite pendant un test ne suffit pas à établir qu’un utilisateur ignorait les données historiques.
