# Découverte et expériences complémentaires

## Reproduire et interpréter les résultats

Le registre `vol25.discovery.METHODS` comprend 19 méthodes. La campagne utilise `configs/protocole.json` et les plis de `jobs.py`. Chaque dossier de méthode contient `weights.pt`, `discovery.json`, les probabilités `proba.npy` et la trace `task.json`. Les méthodes à seconde étape ajoutent `probe.joblib`. Seuls des artefacts locaux de confiance doivent être chargés. Chaque méthode contrôle numériquement ses probabilités avant et après rechargement. Les tests vérifient également l'invariance à une modification du futur.

```bash
python -m pytest tests/test_discovery.py
python -m vol25 run --profile smoke
python -m vol25 run --profile research --devices auto
```

Exemple de rechargement sur le pilote, avec les entrées du pli conservées en lecture seule.

```python
from pathlib import Path
import numpy as np
from vol25.discovery import predict

base = Path("artifacts/pilot-smoke/2022-07-01")
x, ix, times = [np.load(base / f"{k}.npy", mmap_mode="r") for k in ("x", "infer", "times")]
probabilities = predict(base / "42" / "ts2vec", x, ix[:32], times)
print(probabilities[:3])
```

Les probabilités suivent l'ordre baisse, neutre, hausse. Les entrées de taille 32 × 5 × 7 sont des fenêtres antérieures à la décision, à cadence M1, avec cinq unités et sept mesures par unité. Les OHLC sont centrés sur la dernière clôture, en ATR des M15 clôturées. Le rendement est ramené à cette échelle. Un masque et l'âge relatif renseignent la fraîcheur. Les résultats de l'inférence ne sont pas fournis aux modèles. La calibration et les ensembles sont ajustés ultérieurement sur des découpages chronologiques séparés. Les évaluations économiques ne reposent pas sur une sélection des seuls cas positifs.

## Représentations

Les encodeurs de `discovery_models.py` projettent chaque pas de 35 à 24 composantes. Trois blocs résiduels à convolutions dilatées de facteurs 1, 2 et 4 travaillent à l'intérieur de la fenêtre passée. Le maximum temporel fournit le vecteur de fenêtre. Les expériences de représentation apprennent d'abord cet encodeur. Une régression logistique sur les représentations standardisées, entraînée séparément sur le même bloc, donne les prévisions des cinq premières méthodes.

| Méthode | Critère d'apprentissage |
|---|---|
| `siamese` | Deux branches à poids partagés. Distance quadratique des paires de même résultat, charnière quadratique de marge 1 sur les autres. |
| `triplet` | Pour chaque ancre, positif le plus éloigné et négatif admissible le plus proche du lot, marge 0,3. |
| `ts2vec` | Deux contextes décalés de quatre minutes aux extrémités, intersection de 24 pas, masquage aléatoire de 35 %. InfoNCE symétrique par fenêtre et par instant à chaque niveau du regroupement temporel par maximum. |
| `ae` | Reconstruction des 1 120 valeurs par un décodeur dense, perte quadratique. |
| `vae` | Moyenne et log-variance diagonales, échantillonnage reparamétré et pénalité KL moyenne de poids 0,01. La prédiction exploite la moyenne déterministe. |

La version compacte de [TS2Vec](https://arxiv.org/abs/2106.10466) utilise des tailles de contexte fixes, des similarités cosinus à température 0,2 et un lot plafonné à 128. Les deux vues d'un même instant proviennent du même exemple masqué. Ni TS2Vec ni les deux autoencodeurs n'utilisent l'issue future dans leur objectif de représentation. Les paires siamoises et triplets sont supervisés sur les résultats mûrs d'entraînement uniquement. Les encodeurs ne réalisent aucun préentraînement externe.

## Voisins et familles

L'autoencodeur commun est réentraîné pour chaque expérience. Le 99ᵉ centile de l'erreur de reconstruction en apprentissage fixe le seuil d'atypicité de `anomalies.parquet`. Les paires supervisées d'exemples distincts, les références de voisinage et les exemples de regroupement sont séparés d'au moins 93 minutes, soit 32 minutes d'entrée, une minute avant exécution et 60 minutes de résolution maximale. La version intégrée exclut aussi deux fenêtres du même épisode positif, même plus éloignées. L'argument `episode_ids` du registre est renseigné par `jobs.work` uniquement sur l'apprentissage. Le mode sans identifiants est réservé aux exemples sans épisode connu.

* `knn` recherche les onze références antérieures les plus proches dans l'espace latent standardisé. Les probabilités proviennent des comptes par classe avec une pseudo-observation par classe. Le fichier `neighbors.parquet` distingue la distance des résultats observés et permet de retrouver les exemples.
* `kmeans` et `gmm` comparent trois et six composantes. Le mélange gaussien utilise une covariance diagonale et deux initialisations. K-means emploie cinq initialisations.
* `hdbscan` compare des tailles minimales de groupe de quatre et huit. Le rattachement d'une nouvelle fenêtre reprend l'étiquette du voisin d'apprentissage le plus proche, bruit compris. Cette extension explicite permet la prédiction sans recalculer les groupes sur la période future.

Pour les trois regroupements, un rayon égal au 99ᵉ centile des distances au centre de chaque famille en apprentissage borne le rattachement. L'étiquette −1 représente une situation inconnue et reçoit les fréquences globales lissées. La prévision moyenne les deux variantes de taille. Le fichier `families.parquet` conserve leurs résultats individuels. Les indices correspondent aux lignes de `times.npy` et `x.npy`, et `pos.npy` permet de retrouver la barre d'origine.

Les fiches `prototypes.json` conservent le représentant le plus proche du centre, quatre exemples proches au plus, des contre-exemples d'issue différente de la classe modale si disponibles, les comptes bruts et les fréquences lissées. La stabilité via l'indice de Rand ajusté compare sur les mêmes ancres les partitions du bloc entier et de chaque moitié, puis deux graines. Le calcul de stabilité intervient après extraction des représentations du bloc entier. Il ne constitue pas une prévision entre les deux moitiés. L'étape de score après gel produit `family_scores.json` sur les seuls cas résolus de la période observée. Elle estime les fréquences empiriques et un intervalle descriptif à 95 % par 500 rééchantillonnages des jours UTC présents. L'intervalle reste absent pour un seul jour. Ces diagnostics de quelques jours ne remplacent pas les contrôles inférentiels d'ensemble.

## Vision, jetons, graphe et génération

Les images sont calculées par PyTorch à partir des seules M1 passées. Il n'y a ni texte, ni axe, ni marqueur de date. Chaque image normalise localement sa plage de prix sur 32 pixels de haut. Trois canaux distinguent corps haussier, corps baissier et mèches. Les minutes masquées sont exclues des extrêmes et rendues vides. Le fichier `candles.npy` donne un aperçu de seize fenêtres au maximum.

| Méthode | Variante compacte exécutée |
|---|---|
| `resnet` | Deux blocs résiduels à deux convolutions 3 × 3 avec normalisation par groupes. |
| `efficientnet` | Deux blocs de type [EfficientNet](https://arxiv.org/abs/1905.11946) avec expansion ×3, convolution par canal, modulation squeeze-and-excitation et projection résiduelle. Profondeur et largeur fixes. |
| `vit` | 64 patchs de 4 × 4 pixels, positions apprises, deux blocs Transformer de largeur 32 à quatre têtes. |
| `convlstm` | Quatre images successives de huit chandeliers, portes et état caché convolutifs suivant le principe du [ConvLSTM](https://arxiv.org/abs/1506.04214). |
| `yolo` | Détection en une passe inspirée de [YOLO](https://arxiv.org/abs/1506.02640). Une boîte par case sur grille 4 × 4, présence, centre local, largeur, hauteur et sens. La tête temporelle séparée prédit l'impulsion. |
| `bert` | Encodeur bidirectionnel de deux blocs. 15 % des jetons remplacés par le jeton masque pour une perte lexicale auxiliaire. Classification par moyenne des représentations non masquées. |
| `gpt` | Décodeur de deux blocs à masque causal et positions apprises. Prédiction du jeton suivant et classification à partir du dernier état. |
| `llama` | Deux blocs causaux de type [LLaMA](https://arxiv.org/abs/2302.13971) avec RMSNorm, rotations positionnelles RoPE et SwiGLU, mêmes deux objectifs que GPT. |
| `gnn` | Nœuds temps-échelle, trois couches de messages. Les arêtes utilisent les unités adjacentes déjà disponibles, le pas précédent et la moyenne cumulée des ruptures antérieures de hauts ou de bas par la clôture. |
| `gan` | GAN conditionnel sur les rendements M1. Générateur GRU alimenté par bruit gaussien et classe, discriminateur GRU conditionnel. Perte logistique non saturante et pénalité sur la dispersion. |

Les annotations YOLO indiquent une clôture hors de l'étendue précédente avec un corps d'au moins 60 % de l'étendue courante. La plus grande étendue gagne en cas de collision. Les motifs traversant une lacune sont exclus. Le diagnostic de localisation sur le bloc d'inférence, calibration incluse, exige présence prédite à 0,5, bonne direction et recouvrement de boîte IoU d'au moins 0,5 dans la cellule. Les résultats sont consignés dans `localization.json`. La localisation de motifs passés et l'anticipation d'un mouvement futur sont évaluées séparément.

Le vocabulaire des trois méthodes à jetons discrétise les rendements M1 par 31 quantiles calculés sur l'entraînement seul. Le poids de la perte lexicale vaut 0,3. Aucune de ces variantes n'exige de poids téléchargés.

Deux classifieurs GRU initialement identiques comparent les mêmes séquences réelles et le même nombre de mises à jour, avec ou sans ajout d'un quart de lot synthétique conditionnel. Les probabilités du témoin sont dans `gan_real_only.npy`. Les 300 trajectoires générées dans `gan_scenarios.npy` et les dix plus fortes excursions de `gan_diagnostics.json` restent distinctes du test historique. Une recherche de voisin mesure leur distance au réel d'entraînement. L'absence de copie exacte ne suffit pas à exclure la mémorisation ou l'effondrement de la diversité.

## Bilan du pilote exploratoire

Les campagnes locales `artifacts/pilot-smoke` et `artifacts/pilot-research` ont produit respectivement 19 et 76 exécutions de ces méthodes, sans écart de probabilité sur le lot rechargé. Le pilote de recherche a pris 238,47 s pour les 76 tâches sur quatre cartes, avec deux dates de départ et deux graines. La médiane par méthode va de 1,68 s pour le mélange gaussien à 10,75 s pour TS2Vec. Les durées incluent le chargement, l'apprentissage, l'inférence, la sauvegarde et la vérification au sein de la fonction expérimentale. Elles ne constituent pas un facteur d'accélération.

Le pilote précède les corrections de revue sur l'espacement, les identifiants d'épisode et les masques de chandeliers. Ses mesures sont conservées pour traçabilité. L'interprétation scientifique doit utiliser le passage intégré corrigé. Les pertes logarithmiques moyennes calculées sur les quatre lignes de chaque méthode dans `artifacts/pilot-research/results.csv` ont donné 0,627704 pour les fréquences de classe, 0,630248 avec augmentation GAN et 0,630316 pour son témoin. Le signe de la différence entre ces deux derniers change dans un des quatre cas. Les 1 200 trajectoires synthétiques ne contiennent aucune copie exacte d'entraînement au seuil de distance de 0,00001. La précision de localisation a varié de 2,47 % à 8,59 % selon la période et la graine. Cette première comparaison indique une faible localisation et ne permet pas d'affirmer un avantage prédictif stable.

Le journal `artifacts/data/discovery-v2.log` confirme 25 tests réussis après correction. Le pilote exploratoire n'autorise aucune transaction.
