# Export V2.2 pour le lecteur d’origine

L’[index des lots](../../reports/v2_16000/audit_attribution/lots/index.html) recherche une position par identifiant, scénario ou date UTC. Les 322 fichiers JSON contiennent les **78 062 positions du livre de recherche et quatre exemples d’abstention**, sans position manquante. Les 13 222 373 bougies affichées comprennent les répétitions entre séquences. Les fichiers occupent 927 134 944 octets. Les maximums par fichier sont 250 séquences, 99 999 bougies et 6 711 825 octets.

Ouvrir [ATELIER_VOL25.html](../../ATELIER_VOL25.html) puis « Rejeu » et « Ouvrir les traces JSON ». Sélectionner le [lot 001](../../reports/v2_16000/audit_attribution/lots/lot-001.json) dans le répertoire du projet. Le sélecteur conserve d’abord les deux démonstrations fictives de la maquette. Le premier cas historique porte l’intitulé **Import 1**. L’index, les JSON et le rapport historique ne reprennent aucune donnée fictive.

## Périmètre et sélection

| Lot | Année | Graine | Positions | Communes | Divergentes | Net positif | Net négatif | Franchissement | Puis net < 16 000 | Net > 16 000 | Abstention illustrée |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 001 | 2024 | 42 | 88 | 17 | 71 | 23 | 65 | 14 | 4 | 10 | 1 |
| 001 | 2024 | 137 | 78 | 17 | 61 | 20 | 58 | 15 | 10 | 5 | 1 |
| 002 | 2023 | 42 | 87 | 28 | 59 | 19 | 68 | 13 | 8 | 5 | 1 |
| 002 | 2023 | 137 | 87 | 28 | 59 | 22 | 65 | 14 | 9 | 5 | 1 |

Les deux premiers lots reproduisent chronologiquement le consensus intégral de chaque année, graine 42 puis 137. Une même ouverture et un même sens définissent une entrée commune. Une telle entrée figure donc deux fois et ne constitue qu’une même observation de marché. Aucune catégorie demandée ne manque au premier lot. Les lots 003 à 322 reprennent les autres positions de recherche dans l’ordre physique de chaque livre, avec les scénarios de sorties à entrées imposées. Les variantes qui n’ouvrent aucune position n’ajoutent aucune transaction à cet export. Le pilote et les tirages de contrôle ont leurs propres populations et restent hors des lots historiques.

L’abstention est illustrée exactement à 01 h 00 UTC le 1ᵉʳ janvier de chaque année de test, rang local 60. Le générateur vérifie l’absence de position et les deux scores sous leurs seuils ou à égalité. Cette illustration ne prétend pas recenser toutes les minutes d’inaction. Les signaux nuls du consensus représentent 500 938 puis 508 682 minutes en 2024, 404 973 puis 412 066 en 2023. Un signal nul peut coïncider avec une position ouverte. Ces chiffres se retrouvent par `(q.signal == 0).sum()` sur chaque `decisions.parquet`. Le [rapport complet](../../reports/v2_16000/audit_attribution/index.html) permet d’examiner les autres minutes. Aucun résultat économique n’est calculé sur la sélection illustrée.

## Visite de cinq minutes

| Temps | Import du lot 001 | Lecture et preuve | Idée à noter avant comparaison |
|---|---|---|---|
| 0–1 min | 1 | `2024-42-0`. « Étape suivante » montre le score vendeur 0,597713594 au-dessus de 0,596495672 le 3 janvier à 12 h 36. Une minute plus tard, l’ouverture est encore masquée à la clôture qui la précède. | Comparer l’effet d’un délai d’une bougie sur toutes les alertes. |
| 1–2 min | 1 | Le prix d’entrée de 437 215,15 est visible avec la M1 clôturée à 12 h 38. « Fin » montre la perte nette de 8 100 après invalidation. L’origine est la ligne 0 du livre 2024 graine 42. | Examiner aussi les déclenchements différés refusés. |
| 2–3 min | 16 | `2024-42-15`. Vente à 550 721,21 le 4 février à 03 h 22. Franchissement le 5 à 21 h 23 puis sortie sur reprise après lacune le 18 à 01 h 42. Le livre crédite 59 483,66 nets. | À ouverture identique, mesurer l’effet d’une sortie au seuil sur tous les cas avec et sans lacune. |
| 3–4 min | 89 | `2024-42-D1880060`. Le score vendeur 0,516176513 et le score acheteur 0,224838640 restent sous les limites de décision. La ligne 60 de `scores/2024/42/decisions.parquet` ne déclenche aucun ordre. | Tester la stabilité de la transformation des scores selon les blocs temporels. |
| 4–5 min | 70 | `2024-42-69`. La cible brute a été franchie. La liquidation enregistre pourtant −8 100 nets. Rechercher le même identifiant dans le rapport principal. | Comparer maintien et suivi sur les mêmes ouvertures. |

Les suggestions de visite n’ont aucun statut de validation indépendante. La fonction « Noter une idée » de la maquette d’origine mémorise dans la session et exporte en Markdown. Pour un carnet persistant avec le contexte complet, utiliser le rapport V2.2.

## Horloges et limites du lecteur simplifié

- Les prix sont dans l’unité d’affichage provisoire. Le sens acheteur vaut +1 et le sens vendeur −1. Le prix de référence commun et la déduction unique de 100 par aller-retour reproduisent le livre. Le seuil favorable exige strictement plus de 16 000. La limite adverse est de 8 000 inclus. Le dessin fixe de la maquette ne calcule aucun stop suiveur.
- Chaque séquence raconte une position ou une fenêtre sans position. Le premier déclenchement, la confirmation éventuelle et la décision de liquidation sont séparés. Un franchissement indique le premier dépassement strict crédité à la position. Le net n’apparaît qu’à la sortie. Il reste possible de sortir avec une perte après ce franchissement. Aucun double contact indéterminé n’a été constaté sur ces 78 062 positions. Le générateur échoue explicitement si un tel cas apparaît.
- La source M1 fournit l’ouverture UTC. Le fichier livre la clôture, 60 secondes plus tard. À égalité d’horodatage, un événement d’ouverture est visible avec la bougie qui commence. Les événements de clôture sont visibles dès cette clôture. L’ordre est stable à égalité d’indice et d’horodatage. La chronologie reste à la résolution M1 sans prétendre connaître un instant intraminute.
- Les fenêtres commencent jusqu’à 16 bougies avant l’alerte. Les séquences de quatre heures au plus depuis le déclenchement et la première position de chaque pli sont en M1. Les autres sont en M15, avec repli M1 si la première clôture disponible dépasserait le pli. Les M15 ont été rapprochées de 15 M1 entières et contiguës. Les créneaux incomplets sont omis. En cas de lacune, l’événement reste daté à l’heure M1 et devient visible à la première vraie clôture disponible. Les derniers horodatages sont strictement antérieurs à 2025.
- **Limite du mode aveugle de la maquette**. L’unité et la longueur totale de la fenêtre sont descriptives. Elles peuvent renseigner sur la durée. Plusieurs événements peuvent apparaître à la même clôture M15. Le rejeu V2.2 permet d’étudier la décision à sa résolution d’origine. Aucun de ces lecteurs ne certifie une collecte IRL.

## Vérification et reprise

L’[index CSV des 322 lots](../../reports/v2_16000/audit_attribution/lots/lots.csv) contient les empreintes. La [correspondance](../../reports/v2_16000/audit_attribution/lots/correspondance.csv) fournit le numéro d’import en base 1 et la ligne Parquet en base 0. Les [tests](../../tests/audit/test_exports.py) rapprochent les événements des quatre livres originaux. Le [générateur](../../src/vol25/audit/exports.py) vérifie les identifiants, les colonnes originales, les horloges, les prix M1, les scores du consensus et le solde en centièmes. Le [journal de reprise](../../artifacts/v2_16000/audit_attribution/exports/journal.jsonl) enregistre aussi les essais de construction, dont une erreur de sérialisation NumPy corrigée, la publication et la réutilisation après contrôle des empreintes.

La [recette navigateur](../../scripts/audit/exports_browser.py) a importé le lot 001 avec le sélecteur original en bureau 1 440 × 960 et mobile 390 × 844. Les 322 lots ont aussi passé le validateur JavaScript original en Chromium hors ligne. Les contrôles couvrent les filtres, la pagination, le clavier, la lecture et l’arrêt, l’ordre de révélation de l’entrée, le refus d’un lot vide, les notes et leur export. Après remplacement en mémoire des prix et explications futurs, le SVG, les légendes, le titre, les horodatages et les textes visibles à la décision de l’import 1 sont inchangés. Aucune erreur de console ni requête externe pendant la recette finale. Les [résultats](../../artifacts/v2_16000/audit_attribution/exports/browser/resultats.json), [captures et traces](../../artifacts/v2_16000/audit_attribution/exports/browser/) sont locaux. Le lecteur original conserve l’empreinte SHA-256 `eadb69c3184d958c62ad7a58e2dbf260cf640a6dbbf0ad995a86ed08d4717a6c`.

Depuis la racine du projet, après la vérification des comptes V2.2, reprendre avec les mêmes commandes.

```bash
source scripts/audit/env.sh
python -m vol25.audit.exports
python -m pytest -q -p no:cacheprovider tests/audit/test_exports.py
.venv-qa/bin/python scripts/audit/exports_browser.py
```

