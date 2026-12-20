# Atlas des motifs V4

## Ouvrir et comprendre les vues

Ouvrir directement [l’Atlas](../../reports/v4_motifs/index.html) dans un Chromium local récent. Conserver `assets/` à côté des deux fichiers HTML. Aucun serveur ni appel réseau externe. Pour une première lecture sans avoir vu les résultats, ouvrir [le rejeu en aveugle](../../reports/v4_motifs/aveugle.html) dans une fenêtre neuve avant toute exploration des rapports.

1. **Visite** présente le contraste principal, son intervalle et un exemple de découverte. Le témoin d’intérêt est la régression de contexte avec le niveau, les deux volatilités et la tendance. Le signe négatif du différentiel de Brier favorise le modèle augmenté. L’incertitude se lit sur les blocs temporels et les journées comparables.
2. **Couverture** propose les huit segmentations rétrospectives et les deux directions. Un clic ou Entrée sur une ligne de mouvement ouvre les bougies précédant le pivot, la trajectoire, les liens parent et enfants, les délais de confirmation et les fenêtres H4. Les années de découverte et calibration n’ont aucune décision de test. La vue dénombre les fenêtres, les jambes et les périodes M1 disjointes séparément.
3. **Familles** affiche les identifiants disponibles pour une méthode et un sens, avec représentant de découverte, portrait, calendrier d’échecs, témoins, incertitude et horizons. Choisir un autre modèle pour explorer les branches isolées, les retraits d’unité et les graines, y compris les variantes défavorables. Les effectifs insuffisants, le bruit et l’indisponibilité sont visibles. Les identifiants sont locaux à la méthode. Le pilote utilise 0 à 7 dans l’Atlas et 1 à 8 dans le kit original.
4. **Occurrences** permet de rechercher une heure UTC ou l’identifiant de clôture en secondes. Isoler les succès après recul, les cas proches du seuil et les suivis interrompus. Chaque ligne ouvre les probabilités, les conditions structurelles V3, les bougies, le représentant et les compteurs. Les exemples choisis par issue ont un rôle pédagogique. Les deux vues comparées partagent une échelle en écarts au cours de décision. Les boutons A et B contrôlent séparément l’affichage des suites. Le témoin hors famille et le contre-exemple de même famille répondent à deux questions différentes. Leur absence est signalée.
5. **Filtre V3** isole les absences, refus, signaux opposés et acceptations. L’amplitude jusqu’au pic concerne la jambe indiquée. Une possibilité tardive correspond à une première entrée. Aucune stratégie de renforcement ne participe à ces calculs.
6. **Validation** compare les contrastes appariés sur blocs de 28, 56 ou 84 jours, par année et par direction. Les sept horizons du pilote sont détaillés. Les variantes de fusion, les précisions numériques et les indices de stabilité permettent d’identifier les branches fragiles. Le classement exploratoire des familles ne sert pas à choisir un modèle.
7. **Carnet** enregistre dans le navigateur les idées, le contexte, le pas, la révélation et la sélection. Export JSON ou CSV avec protection contre les formules. Les espaces de stockage peuvent être distincts entre fichiers locaux selon le navigateur. Exporter depuis la page où la note a été créée, surtout en navigation privée. Aucune note ne déclenche un apprentissage.
8. **Preuves** relie les tableaux, fonctions, paramètres et empreintes. Les fichiers tabulaires restent la référence pour la précision complète. Les valeurs SVG sont arrondies pour la lecture.

Les graphiques acceptent 5 à 200 bougies UTC disponibles, avec défilement et zoom. Toucher ou sélectionner une bougie avec Entrée pour afficher ses prix. Utiliser les flèches gauche et droite pour déplacer le focus le long d’un graphique. La barre adverse de 8 000 peut être superposée après révélation. La référence exécutable est l’ouverture une minute après la décision. Le calcul des contacts utilise la M1. La première H4 de la suite inclut la minute de latence et une dernière M1 isolée peut se situer hors des bougies H4 complètes affichées. En cas de lacune, seules les données du même segment sont présentées.

## Rejeu autonome

Le jeu de départ est tiré sans remise, avec la graine 42, parmi toutes les clôtures d’évaluation admissibles de chaque périmètre. La génération ne lit que les temps, l’admissibilité issue du passé et des bornes calendaires, les segments, les barres natives et les partielles horodatées. Elle n’utilise aucune cible, prédiction ni indication de suivi futur.

- 96 départs par périmètre. Un tirage local aléatoire présente en priorité les fenêtres non vues. Les fenêtres peuvent se recouvrir. L’état local indique quand tous les tirages ont été ouverts.
- De la première clôture à six pas H4 supplémentaires, chaque clic ou pas de lecture charge uniquement le paquet physique du pas atteint. Les 1 344 paquets ne contiennent que l’instant courant, les clôtures déjà connues et les bougies en cours explicitement séparées. Le premier trou interrompt le défilement. La touche espace commande la lecture et la pause, la flèche droite avance si le focus est hors des champs ou boutons.
- Les axes dépendent uniquement des bougies affichées. Après révélation explicite, les mesures à 14 jours, les sept horizons et les niveaux sont rattachés à la **décision initiale**. Les notes conservent le pas d’observation. Les sélections historiques de l’Atlas restent rétrospectives, même lorsque leur affichage est replié.
- Le masquage protège l’utilisation normale du lecteur. Il ne peut empêcher la consultation manuelle des fichiers locaux ni effacer la connaissance de périodes déjà vues. Chaque page est isolée et la politique de chargement bloque les connexions externes.

## Données et reproduction

Deux périmètres synthétisés indépendamment. La publication principale contient 1 699 740 lignes directionnelles, la sensibilité 1 557 030. Chacune comprend 213 méthodes, 4 008 fiches directionnelles avec les codes de masques et 14 472 lignes de contraste. Ces lignes ne sont pas des réalisations indépendantes. Les quelque 430 Mio de ressources locales sont découpés par type, périmètre et méthode. Les prix sont conservés en centièmes entiers. Le chargeur utilise `DecompressionStream`, les tableaux sont lus à la demande.

Les sources réutilisent `vol25.v3.studio.tab` et `records`, le chargement et le carnet de l’atelier V3 ainsi que la géométrie, l’accessibilité et l’export du lecteur V2.2. Les fichiers antérieurs sont inchangés.

Après disponibilité des deux jeux de résultats, des portraits et de la validation, les commandes exécutées depuis la racine sont les suivantes.

```bash
source scripts/v4/env.sh
python -m vol25.v4.atlas
python -m vol25.v4.atlas
python -m pytest tests/v4/test_atlas.py -q -p no:cacheprovider
.venv-qa/bin/python scripts/v4/atlas_browser.py
python scripts/v4/atlas_review.py
```

La deuxième invocation a repris les cinq étapes validées par empreinte. Les étapes `--stage data`, `--stage reports` et `--stage web` ont aussi été exécutées séparément. Le journal figure dans `artifacts/v4_motifs/atlas/state/journal.jsonl`. Les résultats et empreintes de publication sont dans `publication.json` du dossier Atlas.

Les huit tests Python contrôlent notamment les sélections sans issue, les trous, les paquets et l’alignement des prédictions. La recette Chromium 160 hors ligne comporte 111 contrôles, en 1 440 × 980 et en émulation tactile 390 × 834, avec les exports, les sélections vides, l’absence d’un bloc et le clavier. Journal `artifacts/v4_motifs/atlas/browser.json` et huit captures `desktop-*.png` et `mobile-*.png`. La revue indépendante a aussi couvert le chargement lent, les clics précipités, la cohérence des révélations et les paquets complets. Les essais mobiles restent une émulation Chromium, sans validation matérielle sur téléphone.
