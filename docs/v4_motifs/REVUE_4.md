# Revue indépendante du lot 4 par le lot 3

## Périmètre

Relecture des modules deep_data.py, deep_net.py, deep_families.py et deep.py. Les séquences, poids et centres sont ceux des campagnes main et wide. Le contrôleur tests/v4/review_deep_independent.py relit directement les artefacts et reconstruit les affectations en double précision. Il emploie la classe de réseau livrée pour interpréter les poids. Il ne réexécute aucun ajustement. Les distances aux centres et les sept plus proches analogues sont recalculés indépendamment par norme euclidienne.

```bash
source scripts/v4/env.sh
python tests/v4/review_deep_independent.py
```

Commande exécutée avec succès. Trace sous artifacts/v4_motifs/logs/classic_review4_bis.log et résultats signés par l'empreinte du contrôleur sous artifacts/v4_motifs/main/classic/review_deep.json.

## Contrôles

| Contrôle | Principal | Élargi |
|---|---:|---:|
| Préfixes de découverte | 2 825 | 2 825 |
| Préfixes avec étiquettes complètes | 2 003 | 2 003 |
| Poids vérifiés, douze époques chacun | 12 | mêmes 12 |
| Variantes contrôlées | 54 | 54 |
| Affectations CPU64 reproduites sur 13 dates par variante | 692 | 694 |
| Masques restants sur cet échantillon | 10 | 8 |
| Recherches de sept analogues reproduites | 156 | 156 |
| Affectations calculables sur grille entière | 387 246 | 373 693 |
| Écarts FP32 du rapport de parité | 0 | 0 |
| Écarts BF16 du rapport de parité | 1 633 | 1 565 |

Les quatre L40S figurent dans la trace d'allocation. Les douze empreintes de poids concordent. Les affectations CPU64 et les distances aux centres concordent à 10⁻¹² sur l'échantillon calculable. Le dernier rang d'une séquence est le seul instant de décision. La mutation des rangs 11 à 19 laisse exactement intacts les onze premiers rangs de la convolution causale. Cette propriété concerne les indices relatifs des branches, sans supposer une correspondance civile des rangs entre M1 et D1.

Les 2 003 ancres, leurs partenaires positifs et leurs partenaires négatifs sont contrôlés dans la partition de découverte. Aucune paire avec l'ancre ne partage un intervalle de dépendance ou de suivi avec elle. Dans 255 triplets les intervalles du positif et du négatif se recouvrent entre eux. Les objectifs comparent séparément chacun des deux à l'ancre. Cette dépendance réduit la diversité des exemples. Il serait excessif de présenter ces 2 003 triplets comme des observations statistiquement indépendantes.

## Limites et conclusion

Aucune divergence de calendrier, fuite de cible ultérieure ou affectation CPU64 incorrecte n'a été constatée dans ces contrôles. L'audit échantillonne les sorties et ne reproduit pas l'entraînement GPU complet ni la parité GPU. Les niveaux de précision réduite sont rapportés d'après les fichiers parity.csv, les décisions restent en double précision. La stabilité des codes entre graines est faible en test principal, avec des indices de Rand ajustés de 0,045 à 0,216. Les branches de vingt semaines et vingt mois n'ont aucun historique clos complet. Leur éventuelle contribution en fusion vient des préfixes partiels. Pour les variantes à une unité et par retrait, les encodeurs restent figés. L'effet mesure une perturbation du réseau commun. La disparition d'une branche peut produire une représentation éloignée du régime d'apprentissage.
