# ResponsibleML Gate — Analyse ML

## Dataset et protocole
Adult Income (OpenML 1590) : classification binaire du revenu annuel, données historiques américaines. Les attributs `sex` et `race` sont exclus des prédicteurs; `sex` est conservé pour l'audit. Les doublons exacts sont retirés et la séparation est stratifiée par cible et sexe (60 % entraînement, 10 % validation, 20 % test, 10 % fenêtre récente simulée). Les transformations sont ajustées sur le train uniquement.

## Modèles et contrôles
Régression logistique avec pondération d'exemples choisie sur validation. A vise les seuils d'équité et de performance; B illustre un biais expérimental contrôlé; C réutilise le modèle A avec une fenêtre récente rééchantillonnée vers des âges élevés. Le PSI est calculé sur les variables brutes et l'équité sur le test commun. Les seuils sont lus dans `config/thresholds.yaml`.

## Résultats expérimentaux — à compléter après exécution
Exécuter `python -m pytest tests/test_scenarios.py -q -s` pour afficher les mesures. Reporter les valeurs réelles, sans substituer les décisions attendues aux résultats observés.

| Candidat | Accuracy | F1 | PSI max | Écart égalité des chances | Contrôles ML |
|---|---|---|---|---|---|
| A | À mesurer | À mesurer | À mesurer | À mesurer | À vérifier |
| B | À mesurer | À mesurer | À mesurer | À mesurer | À vérifier |
| C | À mesurer | À mesurer | À mesurer | À mesurer | À vérifier |

## Limites
Les seuils ne sont pas universels. L'égalité des chances seule ne garantit pas l'absence de discrimination. Les groupes et le revenu du dataset historique sont des représentations limitées de la réalité. La fenêtre récente est simulée, et un drift ne prouve pas à lui seul une dégradation de performance. Les modèles sont destinés exclusivement à une démonstration académique.
