# Volatility 25 · V4 · Pilote de découverte

## Dans Codex

Place le dossier extrait `V4_VOL25` dans le projet déjà ouvert sur le cluster. Le fichier `PROMPT_CODEX_V4_16000.md` contient le protocole complet et le message de lancement. Indique son chemin relatif à Codex. Si tu as déjà déposé le Markdown seul à la racine, son contenu est identique. Ne lance qu’une seule campagne.

Ce kit ne demande ni connexion réseau ni accès courtier. Il ne modifie pas les anciennes versions. La page `ATLAS_V4_DEMO.html` s’ouvre directement dans un navigateur. Les séries de cette page sont entièrement artificielles. Aucun chiffre de la démonstration n’est une performance du Volatility 25.

## Pilote CPU reproductible

Dans le dossier extrait, utilise l’environnement Python existant du projet. Les versions vérifiées ici sont Python 3.12, NumPy 2.3.5, SciPy 1.17 et scikit-learn 1.8. Node est facultatif pour le test des commandes de l’interface. Aucune installation en ligne n’est prévue.

```bash
python3 -m unittest discover -v
python3 pilote.py --demo --workers 2 --out sortie_demo
node test_atelier.js sortie_demo/index.html
```

Choisir un dossier de sortie inexistant à chaque nouvel essai. Sur une seule CPU allouée, utiliser `--workers 1`. Le pilote génère ses séries artificielles avec une graine fixe. Il n’utilise aucun fichier de marché en mode démo.

## Format pour une exécution sur le cluster

Faire préparer par Codex un fichier NPZ depuis la vue M1 admissible du projet et son manifeste. Les Parquet bruts et les réserves interdites ne doivent jamais être fournis directement au pilote. Retirer en amont les dates vidéo, les groupes liés et les périodes verrouillées en laissant les trous visibles. Ne pas coller les morceaux bout à bout ni restaurer les prix manquants. Les temps, prix et unités doivent être vérifiés avant conversion.

| Tableau | Type et dimensions | Contrat |
|---|---|---|
| `close_minute` | int64 [n] | Minutes UTC depuis l’époque Unix à la clôture de la M1, strictement croissantes. Pour une ouverture à 12 h 00 la valeur désigne 12 h 01. |
| `ohlc_cents` | int64 [n,4] | Ouverture, haut, bas, clôture dans cet ordre, centièmes du prix affiché, conversion exacte sans arrondi silencieux |

Les clôtures au 1er janvier 2025 UTC ou après sont refusées. La plage de sécurité du 28 décembre 2023 à 00 h 00 UTC au 6 février 2024 à 00 h 00 UTC est exclue aux deux bornes pour les horodatages de clôture. Le code rejette un NPZ dont les dates violent cette règle avant de charger la matrice des prix. Il ne sait pas reconnaître tout seul les groupes d’un catalogue V3, les sources interdites renommées ou les dépendances des anciens modèles. La quarantaine complète relève de l’intégration demandée dans le protocole.

Exemple à adapter après contrôle de l’export, depuis le kit.

```bash
python3 pilote.py --npz ../export_m1_admissible.npz --workers 2 --out sortie_reference
```

## Ce qui fonctionne déjà

- `pilote.py` traite les clôtures H4 sur des historiques M1 réguliers. Il construit trois branches de 20 bougies M5, H1 et H4 avec une même date de fin. Il apprend huit prototypes par K-means sur la découverte, estime les fréquences lissées sur 2022 et décrit les périodes ultérieures admissibles.
- Le premier déplacement strictement supérieur à 16 000 et le résultat de la course entre cible et barrière adverse de 8 000 sont calculés séparément dans chaque sens sur 14 jours. Une même fenêtre peut satisfaire les deux cibles larges. La latence de référence est de 1 minute. Le jour civil et les prix du courtier ne sont pas certifiés par le kit.
- Le scanner traite les lots dans des processus lancés avec spawn, avec des cartes mémoire temporaires pour les séries. Le nombre de processus est explicite. Chaque série s’arrête à la première lacune. Une observation dont le suivi est incomplet reste visible dans le CSV. Les agrégats de calibration et d’évaluation utilisent seulement les fenêtres entièrement observées.
- `motifs.py` propose des fonctions autonomes testées pour un profil de distances chronologique de type Matrix Profile sur fenêtres déjà extraites, DTW avec bande, distance à un shapelet et HDBSCAN avec affectation de nouveaux cas par médoïde et rayon. Cette affectation est un substitut explicite. Les valeurs non attribuées ont le code −1. Ces composants sont à raccorder aux expériences séparées du projet. La démo les laisse hors du calcul des prototypes K-means.
- `atelier.html` est le gabarit. Ouvrir `index.html` de la sortie ou la démo autonome. Sélectionner hausse ou baisse, changer de famille, examiner plusieurs cas et révéler les quatorze jours suivants. Les exemples sont choisis après coup pour illustrer les deux issues. Leur suite est présente dans le fichier. Seul le tracé est masqué. Ce lecteur pédagogique ne collecte pas de démonstrations humaines en aveugle.

## Sorties

- `observations.csv` contient le temps, la phase, le sens, la famille, la complétude du suivi, l’estimation de calibration pour l’évaluation et les résultats. Dépassement 1 = oui, 0 = non sur l’horizon observé, −1 = censuré. Les délais en minutes commencent à 1 sur la première M1 exécutable. Une case vide désigne l’absence de contact observé ou une estimation sans objet.
- `mesures.json` présente les dénominateurs, fréquences, issues secondaires et le Brier du pilote moins celui de la fréquence de calibration. La fréquence de la page est celle de l’évaluation. Le Brier du pilote ne constitue pas le test principal ajusté du protocole V4.
- `parametres.npz` conserve les centres et les échelles. `empreintes.json` sert à vérifier les fichiers produits.
- `index.html` fonctionne sans chargement externe. Les estimations sont descriptives. Les fenêtres se recouvrent. Aucun jour, occurrence ou taux du pilote ne constitue une preuve de profit.

## Limites et passage à l’étude complète

Le pilote n’exécute ni les 21 unités, ni la grille exhaustive M1, ni les réseaux, ni le test statistique principal, ni les simulations de portefeuille. Le prompt décrit le travail restant sur le cluster, notamment le contrôle ajusté au niveau du prix et à la volatilité, le regroupement temporel, la correction multiple et l’audit indépendant.

Les tests JavaScript vérifient les interactions sur un DOM simulé sans rendu graphique. Le test visuel en navigateur reste à faire dans l’IDE. La campagne historique ne doit pas utiliser le moindre exemple synthétique. Les archives du projet gardent leurs propres répertoires.
