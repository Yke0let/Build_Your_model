# Revue indépendante du lot 2 sur les lots 3 et 6

Le contrôle `python -m vol25.v3.stats_review` a été exécuté hors ligne après les livraisons des modèles et des premiers scanners. Les résultats et empreintes sont consignés dans [review.json](../../artifacts/v3_vol25/stats/review.json). Les vérifications n’ajustent aucun paramètre. La revue porte sur les fichiers présents au moment indiqué dans le [journal](../../artifacts/v3_vol25/stats/review/journal.jsonl).

## Modèles et voisinages

Le code de revue lit les exports et les références de marché sans importer les modules de prévision. Il vérifie les bornes des plis, les purges de 40 321 minutes entre les blocs de construction et la maturité des cibles. Le bloc de réglage précédent le test sert à calculer des seuils sur les scores. L’inspection de `forecast.py` et `forecast_net.py` confirme que les tenseurs d’apprentissage s’arrêtent à la validation et que l’arrêt utilise la perte de validation. Le lissage de `forecast_data.py` est exporté séparément de l’état filtré. Le code de `forecast_archives.py` contrôle les distances par recherche exhaustive dans les banques numériques gelées.

| Année | Graine | H4 | Lignes de prévision | Voisins | Références censurées | Écarts GPU par ligne |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 42 | 2 161 | 229 066 | 276 908 | 11 395 | 148 |
| 2023 | 137 | 2 161 | 229 066 | 276 908 | 11 362 | 76 |
| 2024 | 42 | 2 170 | 230 020 | 278 908 | 15 944 | 404 |
| 2024 | 137 | 2 170 | 230 020 | 278 908 | 16 055 | 126 |

Les 53 méthodes ont une clé unique par clôture et sens. Les 363 804 votes avec seuil disponible ont été recalculés en appliquant le seuil strict aux deux probabilités puis en prenant le signe de leur différence après filtrage. Aucun désaccord. Les règles sans seuil restent en dehors de ce contrôle. Les 121 268 statuts par horizon, sens, pli et graine concordent avec un calcul séparé à partir des premiers contacts et de la dernière minute admissible du pli.

Les 1 111 632 rangs de voisinage respectent le calendrier, la non-duplication du groupe dans chaque liste et le tri des distances. Une référence censurée a une date de fin d’observation connue, avec un statut −1. Les 54 756 lignes concernées dans les banques V2 de survie ne peuvent servir d’exemples de succès ou d’échec résolu. Les votes binaires V3 sur distances euclidiennes et DTW sont limités aux résolutions. La formule d’incidence des banques de survie utilise la durée de suivi disponible. La revue n’assimile pas les voisins à des observations indépendantes.

Le fichier de précision contient 69 296 lignes. Les 754 écarts de décision avec le GPU comprennent les deux directions du même signal et les deux précisions comparées. Chaque probabilité et chaque décision publiée pour ces lignes est identique à la référence CPU64. L’égalité numérique de toutes les inférences GPU est exclue. L’égalité de la publication avec la référence est vérifiée. Le nombre de classes observées dans certains plis de calibration est insuffisant pour une interprétation individuelle ferme.

## Contrôle du calcul

`review_market.py` reconstruit les contacts en centièmes, la priorité à l’ouverture en cas de double contact, la durée, la censure aux trous et les préfixes de bougies. Le test indépendant a introduit huit cas symétriques. À 15 999,99 et à 16 000 le seuil reste infranchi. À 16 000,01 il est franchi. Avec les deux contacts dans une même minute sans priorité à l’ouverture, le statut reste indéterminé. Une disponibilité à la borne et une information postérieure à la décision ont toutes deux été rejetées.

`review_ledger.py` vérifie l’ordre des remplissages, la conservation du solde, l’exposition cumulée et la position terminale. Le test indépendant a introduit trois jours artificiels, dont le dernier sans exposition après une perte. Le coût unique est de 25 pour 0,25 unité. Les valeurs liquidatives sont −25, −27,50 et −27,50 et le repli depuis le sommet initial vaut 25, 27,50 et 27,50. Le maintien du repli le dernier jour vérifie la correction du défaut signalé sur les journées à plat. Une seconde approche dans `stats_attribution.py` a réconcilié par ligne les variations quotidiennes, les coûts et les expositions des neuf portefeuilles.

Cet examen porte sur les deux modules de calcul dont les empreintes sont consignées. Il ne valide ni les ressources matérielles au-delà des mesures d’exécution ni les modules ultérieurs du lot 6. Aucun défaut bloquant résiduel n’a été relevé dans le périmètre vérifié.
