# ResponsibleML Gate — Analyse des résultats ML
**Chaibi Douae et Amiri Abdelhadi | ENSA Fès — ISDIA3**

Source : `artifacts/results.json`, exécution du 2026-12-15T00:36:04.712750+00:00 (UTC), mode `demonstration`. Le pipeline indique `success: true`, aucune erreur d’exécution et une correspondance avec le scénario attendu pour chaque candidat. Les valeurs ci-dessous sont celles de cette exécution et non des estimations.

## 1. Comparaison des candidats

| Candidat | Accuracy | Precision | Recall | F1 | PSI max | Écart TPR | Écart de parité | Contrôles | Décision | Version MLflow | Promu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| model_a | 84.65% | 69.91% | 62.97% | 66.26% | 0.0072 | 0.0024 | 0.1555 | 4/4 | APPROVED | 4 | Oui |
| model_b | 84.12% | 72.77% | 53.77% | 61.84% | 0.0072 | 0.4732 | 0.2414 | 3/4 | BLOCKED | 5 | Non |
| model_c | 84.65% | 69.91% | 62.97% | 66.26% | 1.9123 | 0.0024 | 0.1555 | 3/4 | BLOCKED | 6 | Non |

## 2. Performance
Les trois candidats dépassent le seuil de 80 %. A et C obtiennent les mêmes résultats sur le jeu d’évaluation (9 758 observations). B a une précision légèrement supérieure, mais un rappel et un F1 inférieurs : il identifie moins de personnes appartenant réellement à la classe de revenu > 50K. La précision globale ne suffit donc pas à choisir un modèle.

| Candidat | Vrais négatifs | Faux positifs | Faux négatifs | Vrais positifs |
|---|---:|---:|---:|---:|
| model_a | 6789 | 633 | 865 | 1471 |
| model_b | 6952 | 470 | 1080 | 1256 |
| model_c | 6789 | 633 | 865 | 1471 |

## 3. Data Drift
Le contrôle utilise le PSI maximal sur les variables surveillées et bloque le candidat si une variable dépasse 0,25. A et B présentent un PSI maximal de 0,0072. C présente un PSI moyen de 0,2453, inférieur à 0,25, mais trois variables dépassent le seuil individuel :

| Variable | PSI modèle C |
|---|---:|
| age | 1.9123 |
| marital-status | 0.3486 |
| relationship | 0.2580 |

Le PSI de age est environ 7,65 fois le seuil. Le modèle C doit être bloqué malgré sa bonne accuracy sur le jeu d’évaluation. Le PSI signale un changement des entrées ; les résultats ne démontrent pas une baisse de performance sur la fenêtre récente, pour laquelle aucun score étiqueté n’est fourni.

## 4. Équité
L’indicateur de gouvernance est la différence absolue de taux de vrais positifs (TPR) entre les groupes Female et Male. Le seuil est fixé à 0,10 (10 points de pourcentage).

| Candidat | Groupe | Effectif | TPR | FPR | Taux de sélection | Accuracy groupe |
|---|---|---:|---:|---:|---:|---:|
| model_a | Female | 3234 | 63.17% | 4.79% | 11.16% | 91.71% |
| model_a | Male | 6524 | 62.93% | 10.90% | 26.72% | 81.15% |
| model_b | Female | 3234 | 13.60% | 0.07% | 1.55% | 90.51% |
| model_b | Male | 6524 | 60.92% | 10.31% | 25.69% | 80.95% |
| model_c | Female | 3234 | 63.17% | 4.79% | 11.16% | 91.71% |
| model_c | Male | 6524 | 62.93% | 10.90% | 26.72% | 81.15% |

A et C : TPR de 63,17 % pour Female contre 62,93 % pour Male, soit un écart d’environ 0,24 point. B : 13,60 % contre 60,92 %, soit 47,32 points, très au-dessus du seuil de 10 points. B est donc bloqué pour manque d’égalité des chances. Le taux de sélection reste différent même pour A et C (écart de parité de 15,55 points). Le contrôle validé n’implique pas que le modèle est exempt de biais. Les FPR et les performances par groupe restent également différents.

## 5. Documentation, traçabilité et décision
Les trois Model Cards ont 10 champs requis sur 10 valides, d’après le contrôle de documentation. A est enregistré comme version 4 de `AdultIncomeClassifier` et indiqué comme promu. B (version 5) et C (version 6) sont enregistrés, mais non promus. Enregistrement et promotion sont deux actions distinctes. Ces informations sont celles du JSON, sans vérification indépendante du serveur MLflow.

## 6. Limites et recommandations
- Les seuils sont expérimentaux : 80 % d’accuracy, 0,25 de PSI et 0,10 d’écart TPR. Ils ne sont pas des normes universelles.
- Adult Income est un dataset historique ; les données et les catégories sensibles qu’il contient ne représentent pas nécessairement les populations actuelles.
- L’audit d’équité est limité au sexe tel que représenté dans les données et à deux groupes. Des audits intersectionnels, des effectifs par sous-groupe et des intervalles d’incertitude seraient utiles.
- Un drift n’est pas automatiquement un concept drift. Vérifier les performances sur des données récentes étiquetées avant de décider d’un réentraînement.
- Le détail de l’algorithme, du split et de la mitigation doit être repris du code actuel du dépôt : ces éléments ne sont pas identifiables à partir du JSON seul.
- Cette démonstration académique n’est pas un système validé pour une décision professionnelle sur des personnes.

## Conclusion
Le pipeline remplit les trois scénarios de démonstration : promotion d’A, blocage de B pour l’équité et blocage de C pour le drift. Cette expérience illustre pourquoi la gouvernance doit compléter les métriques classiques de classification avant toute promotion.
