# PhishGuard AI — Module de détection des URL V3

## 1. Objectif

Le module URL détecte les URL potentiellement malveillantes à partir de leurs caractéristiques lexicales, en utilisant un réseau de neurones artificiels (ANN).

L'analyse est entièrement locale. Aucune requête HTTP ou DNS n'est effectuée vers les URL analysées.

## 2. Jeux de données

Trois jeux de données ont été utilisés :

- PhiUSIIL
- LegitPhish
- URL-Phish V2

Après nettoyage, déduplication et suppression des conflits de labels, le corpus contient 411 722 URL.

| Ensemble | Nombre d'URL |
|---|---:|
| Entraînement | 287 567 |
| Validation | 64 349 |
| Test | 59 806 |
| Total | 411 722 |

La séparation est réalisée par groupes de domaines afin de limiter les fuites de données entre les ensembles.

Convention des labels :

- 0 : URL légitime
- 1 : URL de phishing

## 3. Extraction des caractéristiques

Le modèle utilise 30 caractéristiques lexicales, notamment :

- Longueur de l'URL et de ses composants.
- Nombre de caractères spéciaux.
- Nombre de sous-domaines.
- Présence d'une adresse IP.
- Utilisation de HTTPS.
- Entropie de l'URL.
- Présence de mots-clés suspects.
- Encodage des caractères.

La normalisation est réalisée avec StandardScaler, ajusté uniquement sur les données d'entraînement.

## 4. Architecture retenue

Le modèle sélectionné est ANN 1 Full V3.

| Couche | Neurones | Activation |
|---|---:|---|
| Entrée | 30 | — |
| Cachée 1 | 64 | ReLU |
| Cachée 2 | 32 | ReLU |
| Sortie | 1 | Sigmoid |

Configuration :

- Nombre de paramètres : 4 097
- Optimiseur : Adam
- Learning rate : 0,001
- Fonction de perte : Binary Crossentropy
- Batch size : 512
- Seed : 42
- Nombre d'époques : 30
- Seuil de classification : 0,86

## 5. Comparaison des modèles

Les modèles sont sélectionnés selon le Macro-F1 moyen par source sur l'ensemble de validation.

| Modèle | Macro-F1 moyen | Balanced Accuracy moyenne |
|---|---:|---:|
| ANN 1 Full | 95,25 % | 95,69 % |
| ANN 2 Full | 95,17 % | 95,83 % |
| ANN 1 Reduced | 94,69 % | 95,38 % |
| ANN 2 Reduced | 94,85 % | 95,64 % |

ANN 1 Full est retenu selon le critère principal de sélection.

## 6. Résultats sur le test interne

| Métrique | Résultat |
|---|---:|
| Accuracy | 94,91 % |
| Macro-F1 | 94,72 % |
| F1 phishing | 93,74 % |
| Balanced Accuracy | 94,32 % |
| Precision phishing | 97,07 % |
| Recall phishing | 90,63 % |
| Specificity | 98,01 % |
| ROC-AUC | 98,98 % |

### Matrice de confusion

| | Prédit légitime | Prédit phishing |
|---|---:|---:|
| Réel légitime | 33 964 | 689 |
| Réel phishing | 2 358 | 22 795 |

Les rapports détaillés et les figures sont disponibles dans `reports/url/v3/`.

## 7. Installation des artefacts

Les fichiers binaires ne sont pas versionnés sur GitHub.

Extraire l'archive de livraison à la racine du projet afin d'obtenir :

- `models/url/v3/ann1_full.keras`
- `models/url/v3/scaler_full.joblib`
- `models/url/v3/selection.json`

Les empreintes SHA-256 sont vérifiées avant le chargement des artefacts.

## 8. Utilisation

```python
from phishguard.url_model.predict_url import predict_url

result = predict_url("https://www.google.com/")

print(result.score)
print(result.threshold)
print(result.label)
print(result.model)
print(result.is_stub)
```

Le résultat respecte le contrat commun `ModalityResult`.

Le modèle est identifié par `ann1_v3_full_uncalibrated`.

## 9. Reproduction des expérimentations

Depuis la racine du projet, avec les dépendances et les datasets nécessaires :

```bash
python -m phishguard.url_model.prepare_v3
python -m phishguard.url_model.train_v3
python -m phishguard.url_model.evaluate_v3
```

Les artefacts régénérés peuvent avoir des empreintes différentes. Leur intégration nécessite une nouvelle vérification et une mise à jour contrôlée des empreintes.

## 10. Tests

```bash
python -m pytest tests/test_url_predict_v3.py -v
python -m pytest -q
```

Résultats obtenus dans l'environnement de développement :

- Tests URL V3 : 15/15 réussis.
- Suite complète : 80/80 réussis.

## 11. Limites

Le modèle V3 est destiné à un prototype académique.

Les trois sources ont participé au développement du modèle. Le test interne ne constitue donc pas une validation externe indépendante.

Le score sigmoid est non calibré et ne doit pas être interprété comme une probabilité réelle de phishing.

La sélection repose sur une seule seed. La stabilité entre plusieurs entraînements reste à évaluer.

La détection repose uniquement sur les caractéristiques lexicales des URL. Des faux positifs et des faux négatifs restent possibles.

La fusion avec le modèle Email nécessite une validation spécifique avant toute utilisation opérationnelle.

## 12. Auteur

Salah Eddine Boudans

Membre 2 — Détection des URL par intelligence artificielle

PhishGuard AI — ENSET Mohammedia