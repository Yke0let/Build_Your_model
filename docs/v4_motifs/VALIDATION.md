# Validation statistique V4

## Résultat du test principal

Le modèle enrichi des huit groupes K-means ne réduit pas l'erreur de prévision de manière établie. Le contraste unique fixé avant les nouveaux ajustements porte sur les deux directions réunies à poids égal, le déplacement large à 14 jours et la quarantaine principale.

| Périmètre et sens | H4 | Jours | Δ Brier | Intervalle nominal à 95 %, blocs de 56 jours |
|---|---:|---:|---:|---|
| Principal, ensemble | 460 | 88 | +0,000222 | [−0,002156 à +0,002985] |
| Principal, baisse | 460 | 88 | −0,001683 | [−0,005672 à +0,001130] |
| Principal, hausse | 460 | 88 | +0,002127 | [−0,000474 à +0,006416] |
| Quarantaine élargie, ensemble | 418 | 80 | +0,000803 | [−0,001364 à +0,003986] |

L'augmentation du Brier traduit une dégradation. Les erreurs journalières moyennes principales sont 0,284509 pour l'augmentation et 0,284288 pour le contexte. La fréquence de calibration seule atteint 0,270091. Le témoin par familles lissé, recalculé sur la grille commune, atteint 0,270172. La référence technique du kit possède sa propre grille et ses propres fréquences. Il faut les lire dans le dossier du pilote.

La différence principale donne p = 0,855469 sous symétrie de signe des contributions des blocs. Pour 28 et 84 jours, les intervalles sont respectivement [−0,001740 à +0,002617] et [−0,002203 à +0,002925]. L'effet vaut +0,000724 sur 267 dates en 2023 et −0,000410 sur 193 dates en 2024. La direction change selon l'année. Le seuil de 0,50 ne produit aucune alerte K8 augmentée sur les fenêtres complètes principales. Les mesures de précision y restent indéfinies.

Sur 2 059 dates éligibles avec le passé et la marge calendaire, 1 599 sont privées d'une partie du suivi. Les 460 restantes représentent 22,34 % des dates éligibles. Ces fenêtres sont concentrées sur 88 jours. Parmi les 13 blocs calendaires du contraste principal, seuls 10 contiennent des mesures. La concentration donne 5,70 blocs équivalents, en prenant le carré du nombre total de jours renseignés divisé par la somme des carrés des jours renseignés par bloc. Cette quantité décrit l'inégalité des poids. Elle n'établit pas l'indépendance des blocs. La puissance reste faible et la généralisation à un marché sans trous n'est pas démontrée.

## Lecture des fichiers

Les sorties se trouvent dans `reports/v4_motifs`. Le dossier `artifacts/v4_motifs/stats` contient les tirages reproductibles par graine et calendrier dans `summary.json`, les paramètres de régime de chaque périmètre dans `parts/{main,wide}/0/context.json`, les partitions de calcul, le journal, les empreintes et le contrôle indépendant.

| Fichier | Unité et champs |
|---|---|
| `validation.csv` | Une comparaison par `run, method, candidate, reference, target, minutes, side, year, block_days`. Le booléen `primary` identifie la seule hypothèse confirmatoire du protocole rétrospectif. `n` compte les heures H4 distinctes. `side=0` réunit les sens et `year=0` réunit les années. `rate` est une moyenne journalière, `hits` un compte brut des directions réussies. |
| `familles.csv` | Une ligne par périmètre, méthode, groupe et sens, 56 jours. `total` comprend toute attribution de test. `denom` restreint aux dates éligibles. `n` ajoute le suivi complet. `matched` et `unmatched` partitionnent ces `n`. `episodes` compte les périodes distinctes M1 des succès complets, réunies par chevauchement transitif des deux sens. Ne pas additionner les épisodes entre familles ou directions. |
| `stats_intervalles.csv` | Incertitude des taux et écarts appariés pour 28, 56 et 84 jours. Les bornes `lo, hi` concernent le taux d'ensemble et `lift_lo, lift_hi` l'écart sur les couples. |
| `occurrences.parquet` | 3 256 770 lignes, clé `run, method, side, t`. Les timestamps sont des secondes UTC. Valeurs de décision et préfixes hérités de `evaluation.parquet`. `ref_t` renvoie au représentant de découverte. Codes −2 pour indisponibilité et −1 pour bruit. Horodatage de rapprochement −1 si absent. Les données d'issue, liens de mouvement et les rapprochements sont rétrospectifs. |
| `stats_calibration.csv` | Courbes de fiabilité en dix classes de largeur 0,1, dernière borne incluse, effectif et moyenne prévue et observée par sens. |
| `stats_v3.csv` | Statistiques descriptives sur toutes les dates complètes et pour chaque statut directionnel. `absent` comprend le silence et la direction opposée. Les deux sont également séparés. `refused` et `accepted` gardent les veto et les entrées autorisées. |

`p` dans les tables de comparaison est la probabilité de test statistique. Dans la table des occurrences, `p` est la probabilité prédite par le modèle augmenté. Les candidats `p_ctx`, `p_freq` et `p_family` désignent le contexte, la fréquence et le taux lissé par groupe. `reference=fusion` compare chaque retrait ou branche unique au modèle de fusion complet de graine 42. Sur les 42 contrastes combinés principaux, l'écart à cette fusion varie de +0,000021 à +0,016959. Sur la quarantaine élargie il va de −0,010672 à +0,024823. Les colonnes de comptage des branches indisponibles sont essentielles, car le repli au contexte participe à l'évaluation de la procédure complète.

Les métriques `ap`, `precision`, `recall` et `ece` s'appuient sur les occurrences sans pondération par jour. Précision moyenne avec ex æquo traités conjointement, précision et rappel au seuil 0,50 et erreur absolue pondérée de calibration sur dix classes. Les alertes `alert_unique` sont espacées de 14 jours par méthode, famille et sens dès l'étape d'éligibilité, avant toute sélection sur le suivi. Le taux `false_per_week` compte les fausses alertes dédupliquées par semaine d'exposition équivalente à 42 clôtures H4 évaluables. `delay_minutes` mesure le temps d'atteinte de la cible depuis l'ouverture réalisable sur les succès. `detection_minutes` et `confirmation_minutes` mesurent la position de la décision relativement au pivot et à la confirmation sur les occurrences encore accessibles de la segmentation HL 8 000. `alert_detection_minutes` restreint cette mesure aux alertes espacées.

## Appariement et contre-exemples

Les tertiles de prix et de volatilité à sept jours proviennent des préfixes éligibles de découverte. Les quatre variables du contexte sont standardisées dans cette même population. Chaque occurrence de test complète cherche dans la même direction un témoin également complet, hors du groupe et du statut indisponible, dans les mêmes tertiles, et à au moins 14 jours. D'où l'absence de chevauchement des deux suivis. Le plus proche voisin euclidien sur ces quatre variables est retenu, puis la première date en cas d'égalité. Ces témoins peuvent être antérieurs ou ultérieurs à l'occurrence. Leur appariement n'utilise pas le succès. Ils ne participent ni à l'ajustement ni à la prédiction.

`match_t`, `match_distance` et `match_y` indiquent le témoin, la distance et sa suite. `controls` compte les témoins distincts, réemploi possible. `risk_t` effectue le même rapprochement avant toute condition de suivi. `lower` et `upper` donnent les bornes des taux parmi toutes les dates éligibles, succès atteints avant interruption inclus, en attribuant aux inconnues leurs deux valeurs extrêmes. `opposite_t` est un exemple pédagogique de la même famille dans la même direction avec issue opposée, à au moins 14 jours, choisi sur la distance de 20 chandeliers H4 centrés sur la première ouverture et rapportés à l'amplitude moyenne. Ce choix connaît volontairement l'issue pour l'illustration. Il n'intervient dans aucun score.

Dans `main`, les 213 méthodes fournissent 1 786 codes de groupes non négatifs. Certaines méthodes décrivent une même forme, les codes ne sont donc pas des découvertes indépendantes. 1 674 codes réapparaissent en test, 1 588 ont au moins un suivi complet éligible et 1 561 au moins un témoin. Les 27 autres groupes avec suivi n'ont aucun témoin. Les 198 restants n'ont aucun suivi complet sur cette grille. En quarantaine large, les effectifs correspondants sont 1 673, 1 585 et 1 558. Tous les groupes appariés principaux ont moins de dix blocs équivalents ou moins de dix blocs de témoins.

Exemple descriptif choisi pour illustrer la multiplicité, groupe `pilot` numéro 2 en numérotation interne commençant à zéro. Pour la hausse, on observe 54 succès et 24 échecs dans 78 fenêtres, concentrés sur huit périodes gagnantes distinctes. Les 78 témoins représentent seulement 61 dates et 44 succès comptés avec réemploi. L'écart est de +12,82 points de pourcentage, IC nominal de +1,24 à +20,55 points et p nominal de 0,015625. La correction de Holm porte ce dernier à 1. Sous quarantaine large, la différence atteint +9,86 points et p nominal 0,203125. Ces constats n'autorisent aucune sélection de cette famille après observation.

## Incertitude et multiplicité

Les calculs utilisent les deux sens sur les mêmes dates et retirent le suivi partiel ou une course ambiguë d'un des sens pour la cible concernée. Chaque écart quotidien de Brier provient de la moyenne des écarts directionnels à chaque heure H4 puis de la moyenne des heures du jour UTC. Le point estimé est la moyenne des jours renseignés. Les blocs sont disjoints, déterminés en calendrier UTC, redémarrent après la quarantaine et se terminent par un bloc éventuellement plus court. Les journées de bord d'une interdiction sont retirées du calendrier de tirage. Aucune date du contraste ne tombe sur ces journées. Les lacunes sans mesure elles-mêmes ne contribuent à aucun dénominateur et leur durée reste dans le calendrier.

Pour chaque calendrier et largeur, 2 000 tirages équiprobables de blocs avec remise sont partagés entre toutes les méthodes et toutes les directions. Graine 42, poids multinomiaux, intervalles percentiles à 95 %. Le calcul des taux de groupe rééchantillonne les occurrences et leurs témoins selon leurs propres dates, en conservant les réemplois et les appariements fixes. Un tirage sans mesure est ignoré. L'intervalle reste vide avec un seul bloc ou si la moitié au moins des tirages sont vides. Les appariements et ajustements ne sont pas réestimés par tirage. Les intervalles sont conditionnels à ce choix et ne couvrent pas l'incertitude de conception du système.

Le test bilatéral de différence de Brier dénombre les inversions de signes par bloc sur les sommes d'écarts journaliers. Le test d'égalité des taux appariés utilise la différence des sommes de résidus des cas et des témoins centrés au taux commun, chaque terme dans son bloc calendaire. Le dénombrement exact en demi-listes évite un plancher dû à 2 000 tirages. L'interprétation demande une symétrie indépendante des signes de blocs sous l'hypothèse nulle. Cette hypothèse n'est pas garantie aux bords des blocs avec suivis recouvrants. Pour les taux, l'estimation du taux commun et le réemploi des témoins en font un diagnostic exploratoire. Un p élevé ou un intervalle large ne prouve pas l'absence d'effet.

Les 46 637 tests exploratoires évaluables constituent une seule famille de correction de Holm, incluant les variantes, retraits, horizons, années, sens, deux quarantaines et largeurs de blocs ainsi que les écarts des groupes à leurs témoins. Aucun rejet à 5 %. Les résultats sans test sont descriptifs. Une disponibilité nulle avec repli sur le contexte peut générer une différence exactement nulle par construction. Les données restent du développement rétrospectif.

## Contrôles et reprise

Les modules `stats.py`, `stats_blocks.py`, `stats_methods.py`, `stats_pairs.py` dans `src/vol25/v4` ne réalisent aucun ajustement. Huit processus spawn traitent des sous-listes de méthodes. Le verrou de campagne et les empreintes contrôlent séparément les deux périmètres, l'assemblage et la reproduction indépendante. La répétition a retrouvé les quatre étapes en cache. Les six tables publiées ont aussi été régénérées intégralement avec empreintes identiques.

Depuis la racine, ces commandes ont été exécutées.

```bash
source scripts/v4/env.sh
python -m vol25.v4.stats
python -m vol25.v4.stats
python -m pytest -q tests/v4/test_stats.py --disable-warnings
python tests/v4/test_stats_audit.py
```

Les 16 tests vérifient notamment les signes par énumération exhaustive, les journées manquantes, la correction de Holm, les alertes, les témoins, les cas d'égalité et l'intégrité des sorties. La dernière commande est également appelée par la phase `independent`. Elle reconstruit les profils K8, les dates de suivi complet, les succès et les probabilités depuis les seules M1 admissibles, les centres et les coefficients gelés. La différence maximale de probabilité reste inférieure à 5 × 10⁻¹⁶. Le contraste et les intervalles et p des trois largeurs sont reproduits à 10⁻¹² près sur les deux périmètres. Il s'agit d'une vérification d'inférence et de calcul de risque, sans réestimation des coefficients. Le fichier `REVUE_3.md` traite la vérification séparée des motifs classiques.

