# Sources, calendrier et observabilité

## Ce que contiennent les fichiers

Le répertoire `Data/deriv_mt5_parquet` contient 21 exports. Le symbole exact « Volatility 25 (1s) Index » est identifié par le nom des fichiers. Les données locales ne contiennent pas de colonne de symbole ni de fiche de contrat. L'identité du produit est donc déclarative. Le lecteur refuse une colonne de symbole contradictoire, consigne les fichiers écartés et exclut la variante standard. L'unité la plus fine disponible est la minute.

Le champ entier `time` donne l'ouverture Unix en secondes. Le champ `datetime` contient le fuseau UTC. Les deux correspondent sur toutes les barres locales. La [documentation des barres MT5](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrom_py) et l'identité des OHLC reconstruits confirment cette lecture. Les minutes ouvertes à partir du 1ᵉʳ janvier 2025 ne participent qu'à l'inventaire de qualité.

| Contrôle | Mesure |
|---|---|
| Ouvertures M1 extrêmes UTC | 4 juin 2020 à 00 h 00 et 31 décembre 2025 à 23 h 59 |
| M1 observées | 2 932 421 sur 2 933 280 minutes |
| Lacunes M1 | 119 interruptions, 859 minutes manquantes, maximum 73 minutes |
| Doublons M1, désordre, OHLC incohérents | 0, 0, 0 |
| Volume de ticks | minimum 1, médiane 60, maximum 259 |
| Volume réel | zéro sur tout le fichier M1 |
| Spread M1 brut | minimum 1 500, médiane 2 774, maximum 5 458 |
| Barres supérieures complètes vérifiées | 5 350 211, aucun écart d'OHLC, de volumes ou de spread minimal |
| Barres natives non reconstructibles | 2 386, dont les semaines et mois de bord incomplets |
| Durée du premier audit et pic RSS Linux | 38,62 s et 1 060 316 Kio |

Le nom de fichier suggère mai 2020. Le fichier hebdomadaire débute le dimanche 31 mai et le mensuel le 1ᵉʳ juin, en périodes incomplètes. Les premières minutes observées datent du 4 juin. Aucun export de 2026, même partiel, n'a été trouvé. La convention hebdomadaire retenue est le dimanche UTC et les mois suivent le calendrier civil.

Le nombre de décimales observé ne permet pas de certifier le point, le pas minimal négociable, la valeur monétaire, le côté des OHLC ou la disponibilité intraminute des prix Bid et Ask. Le spread natif d'une barre supérieure correspond au minimum des spreads M1 sur les périodes vérifiables. Il ne constitue donc pas une observation certaine du coût à l'instant d'exécution. Un volume de ticks inférieur à 60 ne prouve pas à lui seul que la minute est incomplète.

## Reproduire les contrôles

Après activation de l'environnement, exécuter `python -m vol25 audit`. Le journal du premier passage se trouve dans `artifacts/data/audit.log`. Le manifeste `artifacts/audit/manifest.json` donne chemins relatifs, empreintes SHA-256, types, bornes, résumés des contrôles, colonnes disponibles et différences par unité. Les emplacements des anomalies et des écarts sont dans `anomalies.parquet` et `differences.parquet`. Les copies dérivées excluent tous les membres d'un doublon, les prix invalides, les M1 mal alignées et les dates contradictoires. Le tri est chronologique. Les alertes robustes à dix fois la médiane sont descriptives et ne modifient aucun prix. Aucun trou n'est imputé. Les fichiers sources restent intacts.

L'exemple local lit les paramètres de `configs/data.json` et permet de substituer un répertoire ou un fichier nommé selon la convention du projet.

```python
from pathlib import Path
import json
from vol25.data import audit, load_m1, features

cfg = json.loads(Path("configs/data.json").read_text())
manifest = audit(cfg["root"], cfg["out"])
m1 = load_m1(cfg["root"], cfg["start"], cfg["end"])
x = features(m1, cfg["scales"], partial=cfg["partial"])
print(x[["M15_atr14", "H1_close", "H1_age", "H1_mask"]].tail())
```

Les bornes de lecture portent sur les ouvertures, début compris et fin exclue. PyArrow projette les colonnes et filtre les groupes de lignes. La comparaison native repose sur des réductions NumPy par groupe complet. Le moteur Numba de `FeatureStream.update` reçoit chaque minute une fois, garde 28 nombres par échelle et restitue les mêmes calculs dans `features` et en rejeu. L'ouverture M1 à 10 h 16 devient disponible à 10 h 17. L'état H1 en formation contient alors 17 minutes, et la dernière H1 clôturée a 1 020 secondes d'âge. Une interruption réinitialise tous les états et interdit la publication d'une période commencée avant cette interruption.

Chaque échelle fournit OHLC, corps signé et mèches divisés par l'étendue, rendement logarithmique depuis la clôture précédente, âge en secondes et masque de disponibilité. Les étendues nulles donnent des corps et mèches nuls. L'ATR14 reste toujours la moyenne mobile des 14 dernières étendues vraies clôturées, même en mode partiel. La première étendue vraie vaut haut moins bas faute de clôture antérieure. Les valeurs indisponibles sont NaN, avec masque nul lorsque la bougie elle-même manque. La cible impose une échelle positive et finie. Une décision historique est datée à la clôture, le remplissage simulé au prochain prix d'ouverture strictement postérieur et la résolution des cibles est séparée.

Sur 89 268 minutes entre le 1ᵉʳ décembre 2022 et le 1ᵉʳ février 2023, l'égalité exacte avec 45 partitions de 2 003 lignes au plus est établie sur les 21 échelles. Le calcul incrémental à chaud a pris 0,182 s en clôturé et 0,260 s en formation. Les traces se trouvent dans `artifacts/data/causality.log`. Les tests `python -m pytest tests/test_data.py tests/test_review_data.py` modifient et tronquent le futur, vérifient les frontières de minute, heure, jour, mois et partition, puis les prévisions de réseaux figés.

## Adaptateurs et mesure locale

La commande `python -m vol25.feeds --minutes 1000` utilise un flux synthétique déterministe à une cotation par seconde. La première cotation de la minute suivante sert à constater la clôture et reste exclue du prix de la minute précédente. Le chronomètre part de la réception de cette cotation. Il comprend l'agrégation, les variables et la décision d'une règle simple d'accord des signes M1 et M5. Le fichier `artifacts/data/latency.json` consigne une première décision en 879,23 ms, puis 1 000 décisions à chaud avec p50 de 1,028 ms, p95 de 1,092 ms et p99 de 1,114 ms. Les 1 001 décisions sont identiques au calcul historique. Ces durées excluent le réseau, le délai de marché et les modèles lourds.

Deux commandes de suivi de dix minutes sont disponibles uniquement sur action explicite. Aucune n'a été exécutée contre un serveur.

```bash
python -m vol25.feeds --source deriv --external --minutes 10
python -m vol25.feeds --source mt5 --external --minutes 10
```

Le premier connecteur utilise le [WebSocket public Deriv](https://developers.deriv.com/docs/options/ws-public//). Il résout le symbole via les [champs actuels du catalogue](https://developers.deriv.com/comparison/active-symbols/), s'abonne aux [ticks](https://developers.deriv.com/docs/data/ticks/), puis limite le [rattrapage](https://developers.deriv.com/docs/data/ticks-history/) aux interruptions de suivi de 600 secondes au plus. Les requêtes n'envoient ni historiques locaux ni données de compte. Le prix `quote` est conservé séparément du Bid MT5.

Le second connecteur repose sur un terminal [initialisé localement](https://www.mql5.com/en/docs/python_metatrader5/mt5initialize_py) et [copy_ticks_range en UTC](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py). Les [roues publiées de MetaTrader5](https://pypi.org/project/MetaTrader5/) visent Windows x86-64. Le connecteur doit donc tourner sur ce poste séparé et ne fait pas partie des dépendances obligatoires Linux. La variante contrôlée est MetaTrader5 5.0.6231 pour CPython 3.13 Windows. La disponibilité en terminal et la concordance entre les deux fournisseurs restent à vérifier.

Les deux voies rejettent les symboles inattendus, les horodatages invalides, les prix non positifs et les prix Ask incohérents lorsqu'ils sont fournis. Elles dédupliquent les reprises inclusives et limitent les reconnexions à trois, avec attente croissante. Les événements vieux de plus de cinq secondes ne déclenchent aucune décision. Les minutes sans couverture de chaque seconde sont écartées par précaution pour le flux prospectif. Les tests `python -m pytest tests/test_feeds.py` simulent indépendamment les deux interfaces, la reprise et les données périmées. La commande de suivi ne transmet aucun ordre.
