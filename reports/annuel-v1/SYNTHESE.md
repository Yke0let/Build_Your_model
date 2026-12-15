# Poids de janvier maintenus un an

Sur 156 combinaisons de scénario et de graine, aucune ne dégage un gain net positif en 2023 et en 2024 au coût de 0,1 ATR par transaction. Parmi les 312 bilans annuels, 9 sont positifs et 16 correspondent à une abstention complète.

Sur 1 052 292 décisions chronologiques par méthode et par graine, la prévision fondée sur les fréquences historiques donne une perte logarithmique moyenne de 0,63735. La régression logistique obtient 0,64909 et le consensus empilé 0,67357. Une perte faible est préférable. Aucune méthode ne réduit la perte quotidienne moyenne par rapport à cette référence.

11 bilans dépassent significativement la moyenne des calendriers aléatoires au seuil de 5 % après correction de Holm. Les 11 restent déficitaires. Huit correspondent aux deux règles déterministes de rejet et de retour à la moyenne, répétées avec deux graines de randomisation par année. Les résultats ne démontrent aucun avantage économique robuste.

Le consensus empilé émet 34 582 alertes de hausse contre 602 de baisse sur les deux années et les deux graines. Les alertes successives peuvent se rapporter au même épisode. Sur les décisions résolues, les estimations de risque ont une erreur quadratique moyenne supérieure à celle de la moyenne d’apprentissage dans les quarante comparaisons. La dispersion des arbres ne suffit pas à construire un intervalle de prévision fiable.

Un second contrôle déplace les signaux de journées entières et conserve les barrières de sortie. Parmi les 11 écarts significatifs du test initial, 5 changent alors de signe. Ces 768 simulations modifient aussi la fréquence et l’exposition. Le contrôle a été choisi après lecture des résultats.

Sur 90 jours, bert (graine 137) et siamese (graine 42) ont donné un gain net positif sur les deux périodes au coût de base. Ces résultats disparaissent au coût doublé et sur les années entières. Le retrait H4 de l’attention croisée, graine 42 en 2023, dépasse son témoin sur 90 jours avec p ajustée 0,0122 et une borne simultanée négative.

Avec une cible de dix ATR et un stop d’un ATR, le rapport entre gains et pertes moyens après coûts ne vaut que 1,13 sur les quatre simulations. Les sorties à échéance et les coûts font partie du résultat.

Le calendrier de janvier utilise 45 jours de construction et cinq jours de calibration, avec purge de 241 minutes. Les poids et seuils restent ensuite figés pour l’année. L’extension annuelle a été décidée après examen des blocs courts. Les deux études réutilisent les mêmes dates et restent exploratoires. Les périodes de 2025 et suivantes sont exclues.

Les 32 calendriers aléatoires conservent le nombre, le sens, la taille et la durée réalisée de chaque opération. Ils liquident à la clôture après cette durée. Leurs écarts mesurent conjointement les entrées et sorties. Le bootstrap circulaire utilise 50 000 tirages de blocs de sept jours, Holm sur 312 bilans économiques et séparément sur 244 différences de perte quotidienne. Les intervalles ordinaires sont marginaux. Les bornes simultanées utilisent Bonferroni.

Chaque groupe de succès est compté une fois par sens pour le rappel. Le minimum théorique de 385 épisodes par sens est atteint chaque année, sans garantie d’indépendance. La précision à budget fixé classe rétrospectivement sept scores par jour et par sens. Les égalités suivent l’ordre des heures. Une cible non résolue ne reçoit aucun remplacement. Le classement sur 90 jours retient 630 scores sur le bloc entier. Seuls les seuils établis avant le bloc déclenchent les ordres simulés.

Les prix sont des barres M1. Le remplissage utilise la première ouverture strictement postérieure à la décision. Le scénario de stress retranche 0,2 ATR par transaction sans changer les exécutions. Faute de contrat et de ticks vérifiés, ces sommes ne représentent aucune devise. Une moyenne de graines ne constitue pas un portefeuille.

| Année | Décisions | Résolues | Épisodes de baisse | Épisodes de hausse |
|---|---:|---:|---:|---:|
| 2023 | 525 389 | 517 987 | 2 257 | 2 404 |
| 2024 | 526 903 | 520 150 | 2 247 | 2 347 |

[Tableau interactif](index.html) · [Bilans annuels](results.csv) · [Comparaison sur 90 jours](90-jours.csv) · [Registre](../../docs/REGISTRE.md)
