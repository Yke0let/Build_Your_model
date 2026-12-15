# Validation progressive des références logistiques

## Résultat principal

Sur les minutes observables de 2023 et 2024, aucune des 41 configurations de cette étude, pour aucune des deux graines, n'a dégagé un gain net positif **les deux années** à un coût hypothétique de 0,1 ATR par transaction. Cet échec du critère économique prédéfini suffit à ne retenir aucune variante. Il n'établit pas que toute prévision soit impossible. Les observations de 2025 sont réservées.

Le calcul porte sur 525 389 décisions en 2023 et 526 903 en 2024 pour chacun des 82 essais. Une seule ligne annuelle sur 164 est positive, avec H2 isolée, la graine 137 et 174 transactions en 2023. Son gain de 1,48 ATR ne se maintient pas en 2024. Quatre bilans sont des abstentions complètes, ceux de l'unité mensuelle isolée avec les deux graines sur les deux années. La variation mensuelle du score et un seuil sur cinq jours peuvent ne produire aucune alerte. Un gain nul sans transaction ne constitue pas une performance comparable aux autres expositions.

Le tableau présente les moyennes des deux graines. Les montants sont des sommes annuelles d'unités d'ATR, avec une position maximale, une sortie à 60 minutes, un objectif à 2 ATR et un stop à 1 ATR. Les graines réutilisent les mêmes marchés et ne doublent pas la taille de l'échantillon.

| Fenêtre et actualisation | Net 2023 | Net 2024 | Perte log 2023 | Perte log 2024 |
|---|---:|---:|---:|---:|
| 10 jours glissants, prévision 3 jours | −185,68 | −157,33 | 0,6434 | 0,6426 |
| 30 jours glissants, prévision 5 jours | −91,46 | −105,02 | 0,6409 | 0,6411 |
| 45 jours glissants, prévision 5 jours | −96,65 | −119,79 | 0,6398 | 0,6396 |
| 45 jours glissants, prévision 30 jours | −82,61 | −63,34 | 0,6397 | 0,6394 |
| Historique croissant, nouvel ajustement tous les 30 jours | −98,66 | −32,75 | 0,6376 | 0,6372 |
| Historique croissant, mise à jour des poids tous les 30 jours | −82,29 | −15,80 | 0,6378 | 0,6373 |
| Historique croissant, nouvel ajustement annuel | −127,56 | −40,03 | 0,6376 | 0,6372 |
| Même référence annuelle avec bougies en formation | −151,38 | −14,51 | 0,6374 | 0,6374 |

Pour la référence annuelle à cinq unités clôturées, la moyenne des précisions moyennes par direction est de 0,0980 à la baisse et 0,1024 à la hausse en 2023, puis de 0,1016 et 0,1045 en 2024. Les prévalences correspondantes sont d'environ 0,10. Les alertes ne se traduisent pas par un bénéfice robuste après coûts. La comparaison avec calendriers aléatoires appariés est dans `artifacts/long/paired.csv`. Aucune ligne n'atteint le seuil de 5 % après correction de Holm. Les opérations appariées sont des témoins conditionnés par les durées observées. Elles ne constituent pas une stratégie prospective autonome.

## Construction des plis

Le fichier `configs/protocole.json` fixe le calendrier, les seuils, les graines 42 et 137, le coût et l'embargo. Le module `vol25.longstudy` énumère toutes les variantes dans `jobs`. Aucun indicateur de l'année en cours ne sert au choix du modèle au début de son bloc d'observation. Au total les 82 essais comprennent 1 372 ajustements ou mises à jour.

1. L'apprentissage long débute avec les M1 disponibles depuis le 4 juin 2020. Le fichier d'entrée s'arrête à l'ouverture strictement antérieure au 1er janvier 2025. Une clôture à cette dernière borne peut servir de liquidation, jamais de nouvelle prévision. Le calcul utilise l'heure UTC des décisions et conserve les lacunes.
2. Aux deux frontières annuelles, le portefeuille est remis à zéro. Les blocs intermédiaires sont contigus, y compris le dernier tronçon plus court de chaque année. Les positions ouvertes dans l'année peuvent se prolonger au bloc suivant. Le modèle n'apprend que sur les cibles supervisées, sans réutiliser le portefeuille. La purge de 241 minutes précède la calibration. Les décisions d'entraînement ont toutes une résolution strictement antérieure au début de celle-ci. Les épisodes connectés à un résultat déjà confirmé dans l'embargo en sont aussi écartés.
3. Chaque nouvelle fenêtre glissante comporte N jours avant cette calibration, avec la marge de sécurité prise à l'intérieur des N jours. La calibration utilise un jour pour le profil 10/3 et cinq jours pour les autres profils. Le 99ᵉ centile du maximum entre les deux probabilités directionnelles est mesuré sur les **scores** de calibration. Il faut le dépasser strictement pour émettre une alerte. Les probabilités elles-mêmes ne sont pas recalibrées dans cette étude de référence. Le taux d'alertes réellement observé peut différer de 1 % en cas de dérive ou de scores répétés.
4. Le modèle `SGDClassifier` emploie une régression logistique un contre tous, une passe mélangée, une pénalisation L2 de 0,0001, un pas constant de 0,001 et une moyenne des poids. Le mode `expanding` reprend l'ensemble de l'historique autorisé depuis zéro. Le mode `resume` conserve les poids et applique une passe aux nouveaux exemples admis depuis la frontière précédente. Les exemples éliminés par la purge de groupe à une ancienne frontière ne sont pas rejoués dans cette variante. Les moments où réentraîner sont fixés par calendrier.
5. Les scores s'appliquent à toutes les clôtures, y compris celles dont la cible sera absente, censurée ou ambiguë. Les métriques de classification utilisent les cibles résolues avant ou à la clôture de l'année. Les simulations utilisent tous les signaux. Les ordres sur unité de risque invalide sont contrôlés par le simulateur. Le premier prix d'entrée admissible est l'ouverture M1 strictement postérieure à la décision. Les effets de coûts sont exprimés en ATR. Le scénario de stress retire 0,2 ATR par transaction, dans la même convention additive que le coût principal.
6. Pour les différences économiques journalières, `vol25.economy` génère 32 calendriers à sens, durée, taille et nombre d'entrées identiques, puis calcule 20 000 réplications par blocs circulaires de sept jours. Le rééchantillonnage s'applique aux écarts appariés entre gain net et moyenne des témoins. Les 164 valeurs de p unilatérales font l'objet d'une correction de Holm. La borne simultanée utilise le quantile inférieur 0,05 divisé par 164. Les témoins conservent la durée réalisée et liquident à la clôture correspondante. Cette convention évalue l'ensemble entrée et sortie et ne permet pas d'attribuer un éventuel gain à la seule entrée.

## Attribution des écarts

L'entrée par unité est composée du corps signé et des deux mèches rapportés à l'étendue, du rendement logarithmique, de l'âge relatif et du masque de disponibilité. Le retour est divisé par 0,00035 fois la racine de la durée en minutes, avec 30 jours conventionnels pour le mois. Cette transformation fixe autorise les mises à jour de poids sans changement d'échelle à chaque pli. Les valeurs absentes deviennent nulles avec leur masque. L'écrêtage fixe va de −10 à 10.

Les variantes annuelles comparent les 21 unités isolées, leur réunion, les cinq unités principales, chacune des cinq suppressions unitaires, les sous-ensembles M1–M5–M15 et H1–H4, puis les cinq bougies en formation. Le calcul du risque reste l'ATR moyen des 14 M15 clôturées. Les deux sensibilités de cible multiplient l'unité de labellisation par 0,8 ou 1,2. La variante relative prend 0,2 % du prix de décision, valeur choisie d'après l'étendue des M15 du 4 juin au 3 août 2020. Le quantile 60 % de l'ATR est appris sur cette même tranche initiale exclusivement et vaut 885,72 unités de prix. Cette tranche est exclue des exemples du modèle à seuil quantile. Toutes les variantes utilisent la même unité d'exécution et les mêmes frais pour isoler la modification de la cible. Comparer directement les pertes logarithmiques de cibles à prévalences différentes pourrait induire en erreur.

## Exécution, preuves et reprise

```bash
python -m vol25 long
python -m pytest -q tests/test_longstudy.py
```

L'étude peut aussi être invoquée dans un point d'entrée Python protégé par `if __name__ == "__main__"` avec `vol25.longstudy.run(root="Data", out="artifacts/long")` puis `vol25.economy.compare_long("artifacts/long")`. La première exécution complète du module principal a duré 127,15 secondes avec six processus CPU, hors appariement et sans GPU. La répétition par la CLI a duré 120,94 secondes sur le même périmètre. Les prévisions du profil 45/5 ont été comparées ligne par ligne et reproduites à l’identique avec les deux graines. Le temps des relances varie avec le cache. Aucun besoin de connexion externe.

- `summary.json`, `results.csv` et `paired.csv` donnent la synthèse, les bilans annuels et les comparaisons. Pour joindre ces deux tables, utiliser `id` et la correspondance entre `period` et `year`.
- `m1.parquet` contient la barre ouverte à `time` et l'ATR connu à sa clôture. La jointure des prédictions se fait sur `decision_time = time + 60`.
- `inputs/<empreinte>/manifest.json` référence les tableaux mappés en lecture seule. Les variables sont écrites séparément des cibles et de leurs résolutions. Un verrou évite une construction concurrente. La vérification de l'empreinte précède la réutilisation.
- `models/<id>.json` contient les paramètres, les bornes et les effectifs par pli. La prévision peut être reproduite par `_proba` à partir des poids et du biais du pli. Un test interne compare les premières probabilités avec celles du classifieur. Ces poids permettent l'inférence. Ils n'enregistrent pas l'état complet de l'optimiseur SGD.
- `predictions/<id>.parquet` conserve les trois probabilités, le signal, la date de décision, la borne d'entraînement, le pli et la version du modèle. `trades/<id>.parquet` contient les deux années. Filtrer `period` avant tout calcul annuel.
- `jobs/<id>.json` est le point de reprise d'un essai complet. Il enregistre les empreintes des trois artefacts. Relancer la même commande après interruption. Les essais complets de version identique sont relus. Les essais partiels ou corrompus sont recalculés depuis leur premier pli. Les anciennes versions peuvent coexister. Choisir les identifiants de `results.csv` et de `summary.json` en cours, sans agréger tous les fichiers du répertoire.
