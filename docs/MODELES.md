# Prévision des impulsions à la clôture M1

## Construction de l’échantillon
La cadence est fixée à une clôture M1. Une ligne de prix horodatée en ouverture à 10 h 16 devient observable à 10 h 17 UTC. La décision porte cet instant comme identifiant pour le symbole et l’unité uniques. Une entrée stricte au prochain prix postérieur utilise l’ouverture de 10 h 18. La cible vit dans une autre table. L’ATR se calcule sur les 14 M15 achevées et se fige à la décision. Les scores de classification omettent les cibles non résolues. Les simulations sont lancées sur les signaux de toute la plage, avec vérification de la disponibilité du prix et du risque. Une interruption remet les états à zéro.

Le profil de recherche donne aux architectures deux blocs de cinq jours commençant respectivement les 1er janvier 2023 et 2024, en conservant toutes les minutes disponibles. Les graines 42 et 137 réutilisent ces deux blocs. Chaque modèle apprend sur les 45 jours avant les cinq jours de calibration. La marge de 241 minutes et les cibles inadmissibles sont exclues avant ajustement. Un jour supplémentaire initialise les variables. Le profil rapide fait la même chose sur 10 puis 3 et 3 jours pour le 1er juillet 2022, graine 42, avec 4 096 exemples régulièrement espacés pour l’apprentissage. Le budget de trois époques et 65 536 exemples par modèle de recherche sert à la comparaison de variantes compactes. La validation annuelle de la [référence logistique](LONG.md) est distincte.

## Registre

Les modèles reçoivent uniquement les données disponibles à la date considérée. La voie manuelle assemble, pour chacune des cinq unités, le corps rapporté à l’étendue, les deux mèches, le rendement logarithmique mis à l’échelle, le masque et l’âge relatif. La voie séquentielle encode 32 pas M1 × 5 unités × 7 canaux. Les quatre prix sont centrés sur la dernière clôture M1 et divisés par l’ATR disponible. Les rendements, le masque et l’âge complètent l’entrée. Aucun calendrier futur n’est fourni. La fenêtre est reconstruite sur les lignes demandées, sans imputer de prix futurs. La normalisation commune utilise l’ATR M15 même pour une suppression de branche. Cette ablation ne retire donc pas toute information d’échelle.

| Identifiant | Calcul exécuté |
|---|---|
| frequency | Proportions naturelles du pli d’apprentissage avec DummyClassifier. Une probabilité constante ne franchit pas strictement son propre seuil. |
| logit | Standardisation puis logistique multinomiale L2, quatre essais Optuna reproductibles, paramètre C entre 0,0001 et 2 sur échelle logarithmique, deux validations croissantes internes purgées, élagage médian. |
| forest | Forêt aléatoire de 80 arbres, profondeur maximale 9, minimum 24 lignes par feuille. |
| xgboost | 72 arbres histogrammes de profondeur 4, pas 0,05. Métrique interne désactivée car la distribution CUDA essayait d’initialiser une carte dans les processus CPU. Le calcul de scores commun reste actif. |
| lightgbm | 72 arbres à 15 feuilles, pas 0,05. Les comparaisons d’accélérateurs figurent dans [CALCUL.md](CALCUL.md). |
| cnn | Trois convolutions causales de largeurs 3, 7 et 15, maximum temporel et projection commune. |
| tcn | Blocs résiduels composés chacun de deux convolutions causales de largeur 3, dilatations 1, 2, 4 et 8. |
| lstm, gru | Deux expériences séparées, une couche récurrente de 32 états, lecture du dernier état observable. |
| transformer | Un bloc à quatre têtes, projection de 35 à 32 coordonnées, positions apprises et lecture du dernier pas de la fenêtre passée. |
| patchtst | Sept segments de huit pas, pas de quatre, encodeur partagé canal par canal et lecture de classification jointe. Adaptation réduite de [PatchTST](https://arxiv.org/abs/2211.14730). |
| tft | Sélection de variables par poids conditionnels, LSTM, portes résiduelles, enrichissement puis attention temporelle avec valeurs partagées. Adaptation de [TFT](https://arxiv.org/abs/1912.09363) sans décodeur de covariables futures ni variables statiques. |
| mamba | Bloc sélectif avec convolution par canal, dynamique diagonale négative et pas, entrée, lecture dépendants des observations. Calcul vectorisé du dernier état par produits cumulés en log, quatre états par canal. Variante compacte de [Mamba](https://arxiv.org/abs/2312.00752) sans noyau spécialisé. |
| concat, weighted, cross | Un GRU distinct par échelle, puis concaténation, attention scalaire tenant compte de l’âge ou requête commune à quatre têtes sur les branches disponibles. |
| branches | Cinq voies de convolutions causales de largeurs propres à chaque unité. Masquage des voies indisponibles et projection jointe. |
| variantes _no_ | Chaque fusion est réentraînée cinq fois en annulant intégralement une échelle à chaque essai. |
| découverte | Les 19 expériences et leurs différences avec les publications sont décrites dans [DECOUVERTE.md](DECOUVERTE.md). |

Les douze architectures temporelles et de fusion utilisent AdamW, pas initial 0,002, décroissance cosinus, perte d’entropie croisée sans rééquilibrage, norme du gradient plafonnée à 1. Les poids, l’état aléatoire, AdamW et l’ordonnanceur sont repris à la dernière époque entière. L’empreinte du pli contrôle la compatibilité du chargement. Les modèles de découverte se reprennent à l’échelle de l’essai. La série de 204 essais regroupe 12 architectures de base, 20 suppressions d’échelle et 19 méthodes de découverte, sur deux périodes et deux graines.

## Calibration, décision et risque

Le premier tiers de la période indépendante de calibration ajuste une logistique sur les logarithmes des probabilités de chaque méthode. Le deuxième tiers fournit les observations du méta-modèle et les pertes qui déterminent les poids par softmax de −100 fois la perte logarithmique. Chaque étape supervisée exclut les observations trop proches de sa limite et les cibles non résolues. Le dernier tiers fixe le centile 99 du maximum des probabilités directionnelles. Le signal vaut zéro si ce seuil n’est pas dépassé ou si l’ATR manque. Le seuil ne garantit pas un taux constant sur une autre période. Les combinaisons sont le vote des classes avec pseudo-effectif unitaire, la moyenne arithmétique, la moyenne pondérée et la logistique d’empilement. Les ablations et le témoin sans augmentation du GAN sont exclus du consensus.

Le détecteur publié utilise l’empilement. L’entropie est un indicateur d’incertitude de classe. Une régression multi-sorties de 48 arbres extrêmement aléatoires estime, par direction, les excursions maximale favorable et défavorable, le recul en ATR, le délai jusqu’à résolution et la fréquence du motif de sortie par correction. Le délai inclut les échecs et expirations. Les colonnes sd correspondent à la dispersion entre arbres et ne garantissent aucune couverture probabiliste. Les entrées anticipées doivent être évaluées selon les prix exécutables, indépendamment des pivots rétrospectifs.

Chaque dossier de période et de graine contient les prévisions, le détecteur, les cibles dans son dossier parent, les erreurs communes, le gain marginal de chaque retrait, les traces de réglage et les simulations. Les courbes et comparaisons ne justifient pas de choisir après coup un signal à négocier. Le [risque de surajustement de backtests](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) motive la conservation des essais négatifs et des témoins.
