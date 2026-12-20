# Revue indépendante du lot 5 par le lot 2

## Verdict

Aucune divergence détectée dans les contrôles exécutés. La précision statistique est limitée. Le contraste principal de Brier est de +0,000222, avec un intervalle nominal à 95 % de −0,002156 à +0,002985. Une amélioration de la prévision n'est pas établie.

J'ai relu les quatre modules stats, stats_blocks, stats_pairs et stats_methods, le protocole gelé, la documentation de validation et le contrôle autonome déjà publié dans artifacts/v4_motifs/stats/reproduction.json. J'ai ajouté une seconde vérification indépendante dans tests/v4/review_stats.py. Elle lit les seules vues V4 admises, les prix des préfixes H4 autorisés et les rapports. Aucun import du code de production, aucune réestimation et aucune modification des tables.

## Contrôles reproduits

| Mesure | Principale | Élargie |
|---|---:|---:|
| Occurrences méthode × sens × date | 1 699 740 | 1 557 030 |
| Occurrences éligibles avec suivi complet | 195 960 | 178 068 |
| Avec témoin hors famille | 154 542 | 140 440 |
| Sans témoin, branches indisponibles comprises | 41 418 | 37 628 |
| Avec exemple de suite opposée dans la famille | 153 822 | 139 527 |
| Recherches K8 avant filtrage du suivi | 4 118 | 3 698 |
| Jours évalués à 14 jours | 88 | 80 |
| Blocs renseignés à 28, 56 et 84 jours | 13, 10, 7 | 12, 9, 6 |
| Blocs équivalents aux mêmes durées | 8,309, 5,703, 5,268 | 7,373, 4,946, 4,539 |

- Les 3 256 770 lignes ont une clé unique par périmètre, méthode, direction et date. Les comptes, succès, faux signaux dédupliqués et écarts appariés correspondent aux 8 016 lignes des familles directionnelles.
- Les tertiles de prix et de volatilité et les paramètres de standardisation viennent de la découverte éligible. Pour chaque occurrence complète des 213 méthodes, la recherche exhaustive des voisins retrouve le témoin hors famille, sa distance et son issue ou l'absence de témoin. Les rapprochements nécessitent la même direction, le même régime et un espacement minimal de 14 jours. L'exemple visuel de suite opposée est reproduit séparément sur les 20 H4 normalisées. L'appariement avant sélection par la complétude est aussi reproduit pour K8.
- Pour chaque méthode et périmètre, la moyenne journalière des deux sens à 14 jours est reconstruite sur les suivis complets, pour le contraste du modèle augmenté contre le contexte seul. Toutes les dates contribuent à un seul bloc par largeur. Les bornes respectent les coupures interdites. Les 2 000 tirages communs de graine 42 reproduisent les deux bornes des 1 278 intervalles vérifiés à 2 × 10⁻¹² près. Le contrôle préalable du lot 5 reproduit aussi le contraste K8 directement depuis les M1 et les coefficients gelés.
- Les probabilités statistiques de validation et des intervalles des familles sont réunies, sauf le contraste primaire unique. Le calcul séquentiel de Holm retrouve les 46 637 valeurs ajustées et zéro rejet à 5 %. Les 6 354 lignes exploratoires sans test ne sont pas remplacées par des succès.

## Limites

La multiplicité est vérifiée depuis les probabilités nominales publiées. Cette revue ne recalcule pas chaque test de symétrie de signes ni l'ensemble des horizons secondaires. Les témoins peuvent être réutilisés et sont choisis rétrospectivement, y compris à des dates ultérieures. Les taux et intervalles restent conditionnels aux appariements et modèles gelés. Les suivis peuvent se recouvrir entre blocs voisins. Les blocs équivalents quantifient la concentration des poids, sans garantir une indépendance statistique. Les effectifs d'occurrences répètent les mêmes dates entre méthodes.

## Réexécution

La commande suivante s'est terminée avec le code 0 à la racine du projet.

~~~sh
source scripts/v4/env.sh
python -u tests/v4/review_stats.py
~~~
