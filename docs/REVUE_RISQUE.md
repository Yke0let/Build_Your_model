# Revue indépendante des risques annuels

Sur les deux années de développement, **aucune des 40 erreurs quadratiques moyennes calculées sur les décisions résolues ne bat la moyenne d’apprentissage**. L’excès relatif varie de 0,555 % à 1,792 %. Les prévisions sont bien reproduites, mais les résultats n’établissent aucun avantage prédictif global face à cette référence.

## Vérifications

Le script `scripts/revue_risque.py` vérifie les empreintes des entrées utilisées, des modèles gelés, des sorties et du script de calcul. Il reconstitue les dix cibles d’apprentissage, puis vérifie les moyennes des 48 780 feuilles des quatre forêts ExtraTrees. Chaque forêt comprend 48 arbres ajustés sur les mêmes observations. Les cibles sont connues avant la calibration de décembre. Les 64 559 exemples du premier pli et les 63 480 du second précèdent la coupure de plus de 241 minutes. Le plus grand écart entre une moyenne de feuille publiée et celle reconstruite est inférieur à 2,76 × 10⁻¹⁴.

La revue vérifie les dates, les signaux du consensus, l’échelle et la disponibilité des 2 104 584 lignes des quatre fichiers annuels. Elle rejoue les attributs par lots chronologiques à partir des M1 avec le moteur commun, puis reconstruit les 30 entrées tabulaires. Un échantillon uniforme de 8 192 décisions par année est complété par les bords d’année et les deux côtés de chaque interruption. Les graines réutilisent les mêmes dates.

| Année | Graine | Lignes rejouées | Décisions résolues | Alertes baissières résolues | Alertes haussières résolues |
|---|---:|---:|---:|---:|---:|
| 2023 | 42 | 8 258 | 517 987 | 101 | 8 527 |
| 2023 | 137 | 8 258 | 517 987 | 176 | 12 600 |
| 2024 | 42 | 8 268 | 520 150 | 323 | 8 460 |
| 2024 | 137 | 8 268 | 520 150 | 2 | 4 909 |

Pour les 33 052 lignes rejouées, la revue lit directement les valeurs des feuilles atteintes et calcule les moyennes et variances de façon séquentielle. Les écarts maximaux sont inférieurs à 4,27 × 10⁻¹⁴ pour les moyennes et 7,11 × 10⁻¹⁵ pour les écarts types. La totalité des 80 bilans est recalculée à partir des prévisions persistées et des issues annuelles, avec un écart absolu maximal inférieur à 9,16 × 10⁻¹². La constante de chaque cible est recalculée sur les observations d’apprentissage, indépendamment des racines des arbres.

## Interprétation

Chaque sens donne lieu à cinq mesures. Les excursions favorable et défavorable ainsi que le recul depuis le sommet de l’excursion sont exprimés en ATR à la décision. La durée est exprimée en minutes. La correction désigne la fréquence prédite d’une fin classée `pullback`. Les extrema M1 et le recul dépendent des conventions intrabarres. L’évaluation retient les décisions dont la classe globale est résolue, ce qui exclut aussi certains résultats connus pour un seul sens. Les alertes sont filtrées selon le sens prévu. Plusieurs alertes peuvent se recouvrir.

Sur les 40 bilans restreints aux alertes, six erreurs quadratiques sont plus faibles que celles de la constante. Les six concernent 2024. Quatre proviennent des 323 alertes baissières de la graine 42, une du recul haussier de cette même graine et une de la correction baissière de la graine 137. Cette dernière baisse de 11,56 % ne repose que sur deux alertes résolues. Les différences sont descriptives, sans test de supériorité.

La dispersion inter-arbres mesure le désaccord des arbres. Sur les décisions résolues, la proportion de valeurs continues à moins d’un écart type de la prévision varie de 14,89 % à 41,78 %. Cette dispersion ne fournit pas une couverture prédictive étalonnée. Pour la correction binaire, la comparaison entre l’issue 0 ou 1 et une plage de probabilités a une interprétation limitée. L’erreur quadratique de cette cible correspond au score de Brier binaire.

## Reproduction

Le contrôle s’exécute depuis la racine du projet, sans écriture dans les campagnes. Les effectifs et les écarts par bloc sont affichés sur la sortie standard.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv-clean/bin/python scripts/revue_risque.py
```
