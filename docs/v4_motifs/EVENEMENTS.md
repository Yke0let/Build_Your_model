# V4, lot 2 — Mouvements, fenêtres et censure

## Résultat descriptif

Les dates sont issues des vues M1 du lot 1 après quarantaine, purge des groupes aux frontières et coupure à chaque minute absente. Les chiffres cumulent découverte, calibration et évaluation sauf mention contraire. Les deux sens et les huit définitions utilisent les mêmes dates. Les catalogues se recouvrent et leurs effectifs ne peuvent pas s'additionner pour compter les mouvements distincts.

| Segmentation | Baisse principale | Hausse principale | Baisse élargie | Hausse élargie |
|---|---:|---:|---:|---:|
| Extrêmes 4 000 |69|76|68|72|
| Extrêmes 8 000 |134|136|127|128|
| Extrêmes 16 000 |110|105|104|98|
| Extrêmes 3 ATR |128|125|122|116|
| Clôtures 4 000 |70|74|70|69|
| Clôtures 8 000 |132|133|125|125|
| Clôtures 16 000 |106|102|101|96|
| Clôtures 3 ATR |126|121|120|113|

L'automate V2 de changement de direction garde le premier extrême égal. Le retournement est reconnu dès le seuil atteint, mais une amplitude de 16 000 exactement reste hors des grandes jambes. Un extrême prolongé et un retournement possibles sur la même minute marquent une ambiguïté, l'extension garde la priorité. Le seuil adaptatif est trois fois la moyenne des 14 dernières amplitudes vraies H4 closes, arrondi au centième, avec repli à 8 000 en amorçage comme en V3. Il est pris au dernier extrême. L'historique de calcul s'arrête aux frontières de chaque segment. Les jambes non terminées à la coupure sont identifiées. Les temps de pivots sont les ouvertures des minutes contenant les extrêmes, les confirmations sont les clôtures des minutes constatant le retournement. Les replis ont une borne inférieure certaine et une borne supérieure prenant en compte l'ordre intraminute inconnu. Les sous-mouvements des trois seuils fixes sont liés par inclusion au niveau immédiatement supérieur, avec distinction impulsion, correction et reprise.

Sur les 270 jambes de référence à retournement de 8 000 selon les extrêmes, 258 conservent plus de 16 000 à l'ouverture une minute après la clôture du pivot. Ce pivot est connu a posteriori. Une minute après la confirmation observable, ce chiffre tombe à 97 sur 270 (35,9 %), dont 49 baisses et 48 hausses. À quatre et douze heures après confirmation il reste 90 et 69 jambes. En quarantaine élargie, il reste 245 sur 255 depuis le pivot, puis 95, 88 et 68 après confirmation. La comparaison de contrôle V3 sur la première partition commune retrouve les 3 103 jambes sur les huit clés mode, seuil, début, fin, confirmation, sens, grandeur et amplitude. Les 308 jambes et 112 accessibles V2 utilisaient un autre périmètre.

## Périodes disjointes

Pour une décision T, la référence est l'ouverture T + 60 s, ligne i + 2 des clôtures M1. La minute de latence ne contribue pas. Les succès dans chaque sens sont groupés par recouvrement transitif des intervalles allant de l'ouverture à la clôture de la première minute de dépassement, borne droite exclue. Deux intervalles adjacents restent distincts. Une seconde union relie les deux directions. Les périodes peuvent contenir plusieurs jambes et ne garantissent aucune indépendance statistique. En particulier, l'égalité des nombres de périodes des deux mesures ne signifie pas l'égalité des fenêtres. Chaque ligne ci-dessous a son propre regroupement.

| Quarantaine et suivi | Fenêtres M1 larges | Fenêtres au premier passage | Périodes de chaque mesure | Avec entrée depuis le pivot | Avec entrée depuis confirmation | Avec succès H4 éligible |
|---|---:|---:|---:|---:|---:|---:|
| Principale, succès connus |1 410 396|1 055 172|63|61|40|38|
| Principale, suivis complets |918 228|638 795|32|30|20|24|
| Élargie, succès connus |1 361 581|1 018 867|59|58|39|36|
| Élargie, suivis complets |887 187|618 542|30|28|20|23|

Un succès connu comprend les contacts déjà constatés avant interruption. Un suivi complet exige 20 160 minutes depuis le remplissage, même en cas de succès précoce. Les deux colonnes du pivot et de la confirmation exigent au moins une jambe de référence avec ouverture à +1 minute, contact constaté avant la fin de la jambe dans les 14 jours et appartenance à cette période. Une H4 éligible peut réussir indépendamment des pivots. L'ancienne référence V2 de 69 périodes porte sur les premiers passages connus avant les exclusions V4.

L'anticipation secondaire compare chaque M1 intérieure à la prochaine H4 du même segment, même sens et suivis complets. Sur 1 032 648 paires par sens en étude principale, 18 847 baisses et 16 394 hausses dépassent le seuil depuis la M1 seule. Inversement 19 589 baisses et 17 284 hausses le dépassent depuis la H4 seule. Ce diagnostic rétrospectif ne choisit aucun instant favorable pour une prédiction.

## Sensibilité de la sélection

L'issue large y vaut 1 dès que le déplacement dépasse strictement 1 600 000 centièmes. La course race compare ce contact à 800 000 centièmes adverses inclusifs. Une ouverture déjà au-delà du seuil tranche un double contact, sinon l'état reste ambigu. Les deux sens peuvent réussir. Les codes de la course sont 1 pour cible, 2 pour adverse, 3 pour ambiguïté et 0 pour expiration observée. Le code −1 des deux mesures désigne une censure. Les dates non remplies restent censurées.

En évaluation 2023–2024, la grille éligible principale conserve 460 des 2 059 H4 pour le contraste à 14 jours. Le taux d'exclusion de 77,7 % empêche une généralisation directe aux périodes de données discontinues. Parmi les 1 599 suivis incomplets, 248 baisses et 590 hausses ont déjà franchi le seuil large. Les 1 351 et 1 009 autres issues restent indéterminées. En comptant toutes les indéterminations comme échecs puis comme succès, le taux large est borné entre 18,6 et 84,2 % en baisse et entre 43,4 et 92,4 % en hausse. Les suivis complets donnent 135/460 et 304/460. Avec barrière, les suivis complets donnent 81/460 et 254/460 et les bornes globales passent à 14,7–34,4 % et 33,8–57,6 %. En quarantaine élargie il reste 418/1 849 H4 complètes, avec 96 baisses et 296 hausses larges et 65 et 246 au premier passage. Ces bornes sont des analyses de censure et ne sont pas des intervalles de confiance.

## Preuves et exécution

Les sorties se trouvent sous artifacts/v4_motifs/main/events et artifacts/v4_motifs/wide/events. Les colonnes des issues et les rattachements rétrospectifs restent réservés à l'évaluation.

- events_labels.scan utilise un arbre de maxima et minima V2 sur les centièmes. labels.parquet contient t, side, i, fill_t, entry, entry_cents, les minutes observées et premiers contacts hit et bad numérotés à partir de 1 jusqu'à 28 jours (0 si absent), complete, mfe et mae à 14 jours, y, race et leurs déclinaisons aux sept horizons. fill_t absent vaut −1, entry est manquant et entry_cents vaut 0. observed_to borne le chemin à 28 jours, follow_to le borne à 14 jours. y_end et race_end sont les dates de disponibilité des issues à 14 jours. Le contact initial est inclus. censor.csv détaille les bornes par grille, année, sens, horizon et mesure. La comparaison indépendante à pilote.outcome sur les 8 624 et 8 289 H4 donne 236 782 contrôles sans divergence, archivés dans parity.json.
- events_catalogue.catalogue produit catalogue.parquet, catalogue_checks.json, movements.csv, delays.csv, delays.parquet et coverage.csv. Les délais de 1, 5, 15, 30, 60, 240, 480 et 720 minutes courent après la clôture du pivot ou après confirmation. Le potentiel de chaque jambe s'étend à son extrême sans limite de 14 jours. windows.parquet relie les H4 aux jambes, y compris avant confirmation. Le créneau de confirmation dure quatre heures puis vient la phase tardive. timely exige un dépassement selon les extrêmes M1 au plus tard à la clôture du pic et sous 14 jours, même pour les jambes définies par clôtures. Les passés aux 21 unités sont étudiés séparément par scales_events.
- events_minute.minute lance deux tâches CPU par spawn sous contrôle du budget V2. Les deux Parquet m1_up et m1_down couvrent chaque décision M1. minute_checks.csv vérifie chaque H4 et un point M1 sur 617 avec l'oracle du kit, zéro divergence. anticipation.csv groupe les avances de 1 à 15, 16 à 60, 61 à 120 et 121 à 239 minutes. episodes.parquet et periods.csv donnent les épisodes directionnels et périodes communes. h4_periods.parquet relie chaque H4 aux épisodes et périodes de succès. events_access.access produit cluster_access.csv pour les rattachements aux jambes, par mesure, suivi et délai.
- Le petit lot de 120 000 minutes principales a pris 1,49 s pour 500 H4 dans un sens avec 3 500 comparaisons séquentielles, puis 0,066 s pour les M1, hors lecture. Pic du processus 710 208 Kio dans main/events/benchmark.json. La production M1 a duré environ 12 s par vue. Chaque étape est verrouillée, un marqueur de réussite est écrit après contrôle des empreintes. Le journal conserve le premier essai interrompu sur une vue pandas en lecture seule, la correction et les reprises. Une seconde exécution complète a réutilisé les quatre étapes des deux vues.

Commandes exécutées à la racine. Les 18 tests incluent 15 999,99, 16 000 et 16 000,01 dans les deux directions, doubles contacts, latence, coupures, périodes adjacentes et bornes de censure.

~~~sh
source scripts/v4/env.sh
python -m pytest -p no:cacheprovider -q tests/v4/test_events*.py
python -m vol25.v4.events --task labels
python -m vol25.v4.events --task catalogue
python -m vol25.v4.events --task minute
python -m vol25.v4.events
python -m vol25.v4.events
~~~
