# Revue indépendante du lot 2 par le lot 1

Le [contre-calcul](../../tests/v3/test_peer_stats.py) vérifie les exports statistiques à partir des journaux V3, des décisions M1 V2 et des ouvertures admissibles. Il n’importe ni le moteur ni les modules de statistiques. Les sept tests ont réussi. Les contrôles n’ont nécessité ni réentraînement ni nouvelle simulation. Les résultats détaillés restent dans [STATS.md](STATS.md).

## Comptes et inférence

Les neuf comptes couvrent les mêmes 1 672 jours. Les soldes de fin moins ceux de début permettent de retrouver les 114 effets exportés pour les deux échantillons et les trois longueurs de blocs. Les 74 journées incomplètes restent dans la chronologie avec un poids nul dans la mesure principale. Sur 75 paniers touchant la fenêtre vidéo, tous les jours de détention sont déjà inclus dans les dates vidéo. Après exclusion il reste 1 564 journées complètes.

Le contrôle construit directement les différences journalières par politique puis utilise des fenêtres glissantes circulaires sur ces différences. Les derniers blocs sont tronqués. Les 20 000 tirages communs, graine 42, reproduisent les 18 intervalles principaux pour des blocs de 28, 56 et 84 jours sur les deux échantillons. Les valeurs bilatérales centrées et les corrections de Holm concordent. Seuls les trois contrastes du calendrier complet à 56 jours ont le statut principal.

| Contraste | Écart par jour | Intervalle à 95 % | p ajusté |
|---|---:|---:|---:|
| Flexible moins strict | +0,28 | [−21,07 · +20,42] | 1,00 |
| Inversion moins maintien | +43,98 | [−58,11 · +147,53] | 1,00 |
| Interaction | −4,23 | [−37,81 · +30,47] | 1,00 |

L’incertitude demeure pour chaque question. Le signe positif du deuxième écart compare des politiques déficitaires. Les conduites I et E étant identiques dans les comptes continus à filtre donné, l’apport spécifique de l’inversion après alerte locale reste non identifiable.

## Anticipation et fuites temporelles

- Les 277 925 lignes M1 des deux graines et des deux années concordent avec les signaux et les scores V2, avec disponibilité à la décision. La paire H4 utilise la clôture prévue à la minute du signal ou après celle-ci, à sens inchangé, uniquement quand la référence H4 est valide. Les statuts H4 sont joints pour l’évaluation. Les prix futurs et l’accord ultérieur des signaux ne conditionnent pas l’inclusion initiale.
- Pour les premiers signaux vendeurs intrabougie de 2024, graine 42, l’avance médiane de 123 minutes porte sur les 2 702 alertes alignables parmi 2 758. Sur les 2 110 paires résolues elle vaut 121,5 minutes. Les 252 succès M1 contre 245 en H4 reposent sur seulement 261 clôtures H4 distinctes et 15 groupes de succès M1. Le nombre de paires ne mesure donc pas la taille effective d’un échantillon indépendant.
- Les dates de confirmation, les écarts orientés en centièmes et l’ouverture une minute après confirmation reproduisent les nombres accessibles aux huit variantes du catalogue. Les 308 grandes jambes et les 112 accessibles appartiennent au catalogue haut-bas à retournement de 8 000. Les 195 groupes directionnels qui réunissent les fenêtres gagnantes se réduisent à 69 intervalles disjoints. Dix traversées du catalogue adaptatif précèdent la confirmation. Leur durée signée négative indique un seuil déjà franchi au moment où le pivot devient identifiable.
- Les cellules de calibration sont reconstruites séparément pour chaque sens et année avec les seules résolutions antérieures au pli, après retrait des décisions des 43 derniers jours et des groupes de succès connus dans cette marge. Le lissage et les conditions de support reproduisent toutes les probabilités H4. Les scores de Brier concordent. Les 28 cellules évaluables disposent de 1,14 à 6,52 blocs annuels de 56 jours, toutes sous le minimum de huit.

## Témoins, motifs et renforcements

Les 220 scénarios de contrôle et de sensibilité ont le même calendrier. Les moyennes journalières, sommes nettes et proportions de témoins au moins aussi favorables concordent. Les effectifs et classes des motifs sont cohérents. Le calcul indépendant de chaque différence de taux et de net disponible utilise les écarts par cellule pondérés par les effectifs traités. Les poids reproduisent l’appariement publié. Les intervalles des motifs restent exploratoires.

Les 6 196 états partagés présentent les mêmes caractéristiques avant intervention entre branches. Les 27 800 paires conservent les différences de net, repli, frais et exposition, avec censure commune dès qu’une des branches est censurée. Sur les 922 retraits d’ajouts, l’effet à sorties fixes concorde avec chaque ligne et l’effet rejoué avec la différence de portefeuille. Les 594 cas nuisibles selon au moins une mesure sont tous présents. Le contrôle ne réexécute pas les trajectoires alternatives.

## Sensibilité additionnelle aux épisodes des vidéos

Le masque hors vidéos des motifs retire les fenêtres directes de suivi et les vingt H4 de préparation. Il conserve onze fenêtres vendeuses réussies, dont trois filtrées, dans un groupe M1 commencé pendant les vidéos. Ce point limite l’interprétation du mot « hors » au niveau des épisodes. Le masque principal des portefeuilles exclut bien les trajectoires des paniers touchant les vidéos.

À titre exploratoire, `test_overlap_sensitivity` retire également tout jour recouvert par l’un des sept groupes M1 de succès touchant les vidéos. Sur les 1 546 journées complètes restantes, les trois écarts sont −1,17, +55,25 et +0,95. Sur ce masque journalier, les ventes filtrées donnent 115 succès sur 401 dans 24 groupes et les achats 43 sur 127 dans 13 groupes. Cette sensibilité rétrospective dépend des issues historiques. Elle ne sert à aucune décision ou sélection et conserve les paramètres déjà fixés. Les valeurs non arrondies sont imprimées par le test.

## Reproduire la revue

```bash
source scripts/v3/env.sh
ps -u "$USER" -o pid,etime,cmd | grep -E '[p]ython.*(test_peer_stats|vol25.v3.stats)'
ls -la "$V3/stats/.checkpoints"
python -m pytest -q -s -p no:cacheprovider tests/v3/test_peer_stats.py
ruff check tests/v3/test_peer_stats.py
```

La revue porte sur les exports présents. Les procédures d’origine de l’entraînement V2, les inférences GPU, le rendu dans le navigateur et la parité du simulateur relèvent des autres revues.
