# Relecture indépendante du calcul et de l’audit par le lot 3

La relecture porte sur les sources [review.py](../../src/vol25/v3/review.py), [review_market.py](../../src/vol25/v3/review_market.py) et [review_ledger.py](../../src/vol25/v3/review_ledger.py), les reçus de la dernière session `9076b1c82a4d4a9a9b6ee3a97469f3a0` et les sorties locales de V3. Le [résumé de l’audit](../../artifacts/v3_vol25/review/results.json) correspond à la séquence révisée de 661 alertes. Aucune campagne, revue principale ou estimation n’a été relancée pour cette relecture.

## Contrôles exécutés

Les [quatre tests indépendants](../../tests/v3/test_peer_compute.py) utilisent uniquement les fichiers, pandas, NumPy et la bibliothèque standard. Le 17 décembre 2026, les quatre tests ont réussi en 1,60 s et Ruff n’a relevé aucune erreur. Reproduction depuis la racine locale avec les sorties finales présentes.

```bash
source scripts/v3/env.sh
python -m pytest -q -p no:cacheprovider tests/v3/test_peer_compute.py
ruff check tests/v3/test_peer_compute.py
```

1. **Reçus de vérification.** Les empreintes SHA-256 des sources déclarées et des sorties des étapes `clock`, `forecasts` et `cash` concordent avec les fichiers. La dernière ligne du journal clôture la session avec succès. Les 21 unités sont distinctes. Pour les 140 378 lignes de cible agrégées entre les sens et horizons, chaque total correspond à la somme des cinq statuts. La dernière observation est strictement antérieure à la réserve.
2. **Rapprochement financier.** Les clés scénario et politique sont uniques pour les 298 comptes. Les compteurs concordent avec 226 924 demandes et 2 631 284 décisions. L’accumulation indépendante des variations réalisées et latentes reproduit le solde de clôture de chaque jour et le net final des neuf comptes historiques à 0,000001 près. Le repli quotidien couvre au moins le recul mesuré aux seules clôtures quotidiennes. Les 3 910 différences avec la définition limitée aux minutes actives sont confirmées. Des jours sans transaction ni exposition restent effectivement en repli. Sur 1 598 jours complets, la différence des effets simples donne une interaction de −4,23027. Les deux effets marginaux sont +0,27834 pour F moins S et +43,97617 pour I moins M. Les trois valeurs concordent à 0,000000001 près.
3. **Précision.** La relecture reconstruit les décisions directement à partir des deux probabilités et des seuils, en appliquant le dépassement strict puis le départage des deux sens. Pour chaque couple année et graine, elle exige toutes les dates, les deux sens, les deux variantes et les deux précisions GPU. Les 69 296 lignes reproduisent les signaux et les décomptes du lot 6. Les 377 changements BF16 et les 0 changements FP32 sont comptés une seule fois par décision. Les résultats CPU64 restent la référence.
4. **Arrêt séquentiel.** Les 661 alertes proviennent de 165 paniers FM et 161 paniers NM. Chaque panier possède une unique fin enregistrée au dernier pas et une seule date de clôture, postérieure à ses alertes. Les dix ajustements ont exactement le nombre de lignes et la dernière date de clôture disponibles avant la marge de 43 jours. Les noms des variables de récompense et de clôture sont absents des entrées déclarées. Les 4 942 choix hors échantillon correspondent au calendrier, au pli, au sens, au panier et à l’action des trajectoires exécutées.

## Lecture du code et limites

- `review_market` reconstruit les bornes civiles et les observations partielles à partir des minutes observables. Le contrôle de complétude vérifie les deux extrémités du créneau et le nombre de lignes. Sa validité dépend du contrôle global de grille ordonnée sans doublons, bien effectué en amont. Le scanner de barrières compte en centièmes, s’arrête à la première lacune et applique la priorité du prix d’ouverture aux doubles contacts.
- `review_ledger` recalcule séparément les flux par position, les frais, les soldes et les excursions. Le second contrôle de décision utilise les scores archivés pour les 54 portefeuilles principaux et pilotes. Les 244 autres comptes vérifient la cohérence d’exécution et la comptabilité. Cette relecture n’a pas réimplémenté le moteur minute par minute et ne conclut pas à l’optimalité des stratégies.
- La procédure `forecasts` de la revue utilise les lignes de précision présentes. Le test indépendant renforce ce point en exigeant leur nombre et les dates attendues. La vérification des recherches exhaustives de voisinage et des cibles par pli est documentée dans [REVUE_2.md](REVUE_2.md). Une fin de suivi connue peut correspondre à une censure dans les banques de survie.
- Le résumé JSON est écrit à l’issue des étapes. Une interruption antérieure peut laisser une ancienne conclusion sur disque. Le premier test exige la réussite de la dernière session et contrôle les empreintes des sources déclarées et des rapports. Il ne recalcule pas la totalité des empreintes des entrées volumineuses. Le contrôle des effets dans `review.verify_results` dépend de la présence du tableau exporté. Le second test retrouve les trois effets depuis les variations quotidiennes indépendamment de cette condition.

Aucun écart bloquant n’a été trouvé sur les sorties contrôlées. Les contrôles d’intégrité portent sur l’exécution et les rapprochements. La portée scientifique des contrastes reste celle des intervalles et corrections publiés.

