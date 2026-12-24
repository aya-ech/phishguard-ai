# Livraison du module URL — membres 3 (fusion) et 4 (interface)

## Décision d'intégration

La phase 12 a suivi le protocole figé, mais l'ANN 2 v2 a échoué sur URL-Phish v2 : Macro-F1 **0,205071**, Balanced Accuracy **0,532269**, spécificité **0,079015** et **90 845** faux positifs. Le modèle est **expérimental**. Son score sigmoid est **non calibré** et ne représente pas une probabilité fiable de phishing. Ne l'utilisez pas pour `fuse_scores`, les seuils de risque, les alertes ou les conseils automatiques.

## API et comportement par défaut

```python
from phishguard.url_model.predict_url import predict_url, URLModelDisabledError

# Appel automatique actuel : refuse de produire un score.
try:
    predict_url("https://demo.example/path")
except URLModelDisabledError:
    pass

# Démonstration explicitement isolée de la décision de risque :
result = predict_url("https://demo.example/path", demo=True)
```

Avec `demo=True`, la sortie respecte `ModalityResult(score, threshold, model, indices, is_stub)` : `threshold=0.53`, `model="ann2_v2_seed42_experimental_uncalibrated"`, `indices=[]` et `is_stub=False` car le vrai checkpoint a calculé le score. Le label est dérivé du seuil. `indices=[]` indique qu'aucun indice explicatif n'est inféré. Une URL invalide lève `ValueError` ou `TypeError`; un fichier absent ou modifié lève `URLArtifactError`. Aucune requête HTTP/DNS n'est lancée vers l'URL analysée.

Le point d'entrée est **désactivé par défaut** : `predict_url(url)` lève `URLModelDisabledError` sans charger le modèle. L'interface Streamlit actuelle appelle cette forme et affiche une erreur pour une URL; elle ne doit pas contourner ce blocage en passant `demo=True` dans la chaîne de fusion. Le membre 4 peut présenter une démonstration distincte, étiquetée « expérimental, score non calibré », séparée du risque global. Le membre 3 ne doit pas traiter le résultat de démonstration comme une probabilité ou ajuster la fusion à partir du holdout consommé. Aucun fichier de leurs modules n'a été modifié.

## Fichiers à installer

Placer ces fichiers aux chemins exacts indiqués, depuis la racine du dépôt. Les modèles et données sont ignorés par Git et doivent être transférés séparément depuis une source interne de confiance.

| Fichier | SHA-256 |
|---|---|
| `models/url/v2/ann2_seed42.keras` | `0d32faa8679aba486b1ebe2a43f1405c2babe099193d4d490625c8e2035f2d3d` |
| `models/url/v2/scaler.joblib` | `bd3ceef23fcfb9d723ed29cab1b216966e159683c8eed5cd20b009c53d2d9ffd` |
| `reports/url/v2/11_selection.json` | `d8fdecbbcd3d59dd61cbb96cf04dcc666f8e15e26336d3450cdf3096b5ac8f67` |
| `reports/url/v2/10_preparation.json` | `1eb8c028d55d05391840009dde58c0a13cbd0fe772ce9ebc1638be3e38b9983d` |
| `phishguard/url_model/resources/public_suffix_list.dat` | `b16474c7928c9cfba39539a6b40d546266e4b1f5576b4d8d5fe849ec5b2a0272` |
| `phishguard/url_model/feature_extraction.py` | `51b63ef15faccdeb06197c477bbd0bffba2746755f08d99fad488988eb5d5e5f` |

`predict_url.py` contrôle les empreintes à chaque appel de démonstration et refuse un artefact différent. `joblib` doit provenir d'une source de confiance : son format peut exécuter du code lors du chargement, d'où la vérification SHA-256 **avant** le chargement. Le CSV de holdout, les partitions et les anciens checkpoints ne sont pas nécessaires à cette démonstration.

## Installation et vérification manuelle

Depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r phishguard/url_model/requirements.txt
sha256sum models/url/v2/ann2_seed42.keras models/url/v2/scaler.joblib reports/url/v2/11_selection.json reports/url/v2/10_preparation.json phishguard/url_model/resources/public_suffix_list.dat phishguard/url_model/feature_extraction.py
.venv/bin/python -m pytest -q tests/test_url_predict_v2.py
```

Pour voir une démonstration locale sur une URL fictive réservée, après les vérifications :

```bash
CUDA_VISIBLE_DEVICES=-1 .venv/bin/python - <<'PY'
from phishguard.url_model.predict_url import predict_url
result = predict_url("https://demo.example/path", demo=True)
print({"model": result.model, "score_sigmoid_non_calibre": result.score,
       "threshold": result.threshold, "label_demo": result.label})
PY
```

Cette commande montre la mécanique d'inférence; elle ne constitue pas une mesure de généralisation. Consulter [le rapport de phase 12](12_external_generalization.md) et `reports/url/v2/12_external_results.json` pour les résultats mesurés. Aucune installation de dataset ni nouvel entraînement n'est nécessaire.

**Vérification manuelle reçue :** les six SHA-256 ci-dessus correspondent, les trois fichiers de tests ciblés totalisent **22 tests réussis** et l'appel de démonstration sur l'URL fictive a renvoyé le modèle attendu avec le seuil 0,53. Le score de cet exemple ne doit pas être interprété comme une validation du modèle.
