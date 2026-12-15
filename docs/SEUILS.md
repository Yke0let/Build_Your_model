# Sensibilité du consensus au seuil d’alerte

**Les seize simulations affichent un résultat net négatif aux deux coûts étudiés.** La hausse du seuil réduit l’exposition et accentue la rareté des alertes de baisse. En 2024, pour la graine 137, ces alertes passent de seize à deux, puis à zéro aux deux seuils supérieurs. La précision des alertes de baisse devient alors non estimable. Aucun réglage supplémentaire n’a été choisi.

## Protocole exploratoire

Le déséquilibre directionnel était connu avant ce contrôle. Le [protocole](../artifacts/seuils/protocole.json) fixe quatre multiplicateurs du seuil numérique de janvier pour chaque année de développement et chaque graine. Aucun quantile ni modèle n’est réestimé. Les décisions M1 à la clôture couvrent 2023 et 2024, avec les graines 42 et 137. L’alerte exige un ATR valide et une probabilité directionnelle maximale strictement supérieure au seuil multiplié. Une égalité entre directions entraîne une abstention. Les alertes restent dénombrées pendant les positions ouvertes. Le simulateur accepte une seule position à la fois.

Chaque ligne du tableau additionne les quatre simulations, soit 2 104 584 décisions et 1 462 journées de simulation par multiplicateur. Les deux graines réutilisent les mêmes observations. Les totaux n’ont aucune interprétation en monnaie.

| Multiplicateur | Hausse | Baisse | Abstentions | Transactions | Exposition | Net par jour (ATR) | Net par transaction (ATR) | Net total (ATR) | Coût doublé, net total (ATR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,9 | 61 232 | 1 949 | 2 041 403 | 4 858 | 10,11 % | −0,3540 | −0,1065 | −517,57 | −1 003,37 |
| 1,0 | 34 582 | 602 | 2 069 400 | 2 898 | 6,03 % | −0,1841 | −0,0929 | −269,14 | −558,94 |
| 1,1 | 20 007 | 182 | 2 084 395 | 1 764 | 3,68 % | −0,0997 | −0,0826 | −145,79 | −322,19 |
| 1,2 | 11 494 | 38 | 2 093 052 | 1 105 | 2,29 % | −0,0951 | −0,1258 | −139,03 | −249,53 |

Au multiplicateur 1,2, les pertes nettes cumulées des deux graines atteignent 96,91 ATR en 2023 et 42,12 ATR en 2024. La réduction des pertes cumulées s’accompagne d’une baisse du nombre de transactions. La perte par transaction y est supérieure à celle du seuil initial.

Le coût de 0,1 ATR est doublé à transactions constantes. La comparaison du net journalier avec 32 calendriers appariés utilise 50 000 tirages de blocs circulaires de sept jours. Les seize valeurs p corrigées de Holm valent 1. Le [CSV](../artifacts/seuils/results.csv) distingue années, graines, coûts, risques, indicateurs de classification, intervalles et abstentions. Au multiplicateur 1, les quatre séries de signaux et les journaux de transactions reproduisent exactement les sorties annuelles. Les mesures communes concordent à la tolérance numérique de 10⁻¹⁰. La borne simultanée et la correction de Holm portent ici sur seize comparaisons, contre 312 dans l’étude annuelle.

## Reproduction

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 0-3 .venv-clean/bin/python -m pytest -q tests/test_seuils.py
taskset -c 0-3 .venv-clean/bin/python scripts/seuils.py
```

Le [résumé](../artifacts/seuils/summary.json) fournit les empreintes et les totaux. Chaque dossier année/graine contient les signaux, transactions et écarts journaliers. Les cinq tests couvrent les seuils stricts, les égalités, les abstentions, la monotonie, les probabilités invalides, les années réservées et la détection d’un écart de mesure.
