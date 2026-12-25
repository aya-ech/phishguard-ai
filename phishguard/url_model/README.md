> **Mise à jour — URL V3**
>
> Le modèle actuellement utilisé est ANN1 V3 Full.
> Le point d'entrée `predict_url.py` utilise désormais V3.
> L'ancienne version V2 est conservée dans `predict_url_v2.py`.
> Ce document décrit principalement les phases historiques V1 et V2.
> Voir [README_V3.md](README_V3.md) pour la documentation actuelle.

# Module de détection des URL

Ce module appartient au membre 2. L'architecture commune du projet est conservée :

- `phishguard/url_model/` : code du module URL ;
- `data/raw/urls/` : données brutes ;
- `data/processed/urls/` : données préparées ;
- `notebooks/` : analyses exploratoires ;
- `models/url/` : modèles et prétraitements exportés ;
- `reports/url/` : métriques et analyse des erreurs.

Les données et les modèles sont exclus de Git. Les URL du dataset doivent être traitées comme du texte, sans requête réseau. Le contrat d'intégration est `predict_url(url) -> ModalityResult`, avec le label `1` pour le phishing.

## Environnement local

Sous Ubuntu, depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r phishguard/url_model/requirements.txt
```

Le fichier de dépendances du module URL est séparé des dépendances d'entraînement des autres modules. La phase 01 a préparé l'environnement local.

## Phase 02 — dataset et EDA

```bash
.venv/bin/python -m phishguard.url_model.download_phiusiil
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_url_eda.ipynb
```

Le premier script télécharge exclusivement l'archive officielle UCI 967, vérifie le CSV et refuse d'écraser un fichier local différent. Le notebook traite les URL comme des chaînes locales et écrit les figures ainsi que le résumé statistique dans `reports/url/`. Le CSV brut demeure inchangé dans `data/raw/urls/` et ignoré par Git. Voir `reports/url/01_dataset_analysis.md` pour les résultats et limites.

## Phase 03 — caractéristiques statiques

`feature_extraction.py` est l'API commune pour l'extraction individuelle et par lot :

```python
from phishguard.url_model.feature_extraction import FEATURE_NAMES, extract_features, extract_features_batch

values = extract_features("https://example.com/path")
matrix = extract_features_batch(["https://example.com/path"])
```

`FEATURE_NAMES` fixe l'ordre des 30 colonnes ; la matrice du lot est en `float32`. Une URL doit être absolue et utiliser HTTP(S). Une entrée invalide lève une erreur ; le traitement par lot indique son indice. La Public Suffix List est chargée depuis `resources/public_suffix_list.dat` avec les suffixes privés inclus, sans accès réseau à l'exécution. Les URL restent inchangées. `features.py` réexporte la même API pour les imports historiques du module.

Exécuter l'expérience et les tests :

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_url_feature_engineering.ipynb
.venv/bin/python -m pytest -q
```

Le notebook écrit la matrice intermédiaire dans `data/processed/urls/`, exclu de Git. Voir `reports/url/02_feature_engineering.md` pour les définitions et résultats. À la fin de cette phase historique, `predict_url` était encore un stub; son état final est décrit ci-dessous.

## Phase 04 — nettoyage et partitionnement

Depuis la racine du dépôt, après les phases 02 et 03 :

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/03_url_preprocessing.ipynb
.venv/bin/python -m pytest -q
```

Le notebook vérifie le SHA-256 du CSV et l'alignement de la matrice intermédiaire, retire les répétitions exactes URL/label et exclut toute URL à labels contradictoires. Il forme des groupes par domaine enregistrable avec la PSL locale, puis produit trois archives `train.npz`, `val.npz`, `test.npz` dans `data/processed/urls/`. Chacune contient `X` (`float32`, 30 colonnes dans l'ordre de `FEATURE_NAMES`), `y` (`int8`, 0 légitime et 1 phishing) et `row_index` (indice original dans le CSV). Le manifeste local `split_manifest.csv.gz` garde l'affectation des groupes et des lignes. Ces fichiers sont ignorés par Git.

`preprocessing.py` fournit `registrable_domain_group`, `assign_group_splits`, `run_pipeline` et `transform_url`. Le scaler Train est enregistré dans `models/url/url_standard_scaler.joblib`, avec `feature_metadata.json` pour l'ordre des variables et les empreintes de source. Pour l'inférence ultérieure :

```python
import joblib
from phishguard.url_model.preprocessing import transform_url

scaler = joblib.load("models/url/url_standard_scaler.joblib")
row = transform_url("https://example.com/path", scaler)
```

Le rapport [de phase 04](../../reports/url/03_preprocessing.md) donne les effectifs, contrôles et limites. La partition Test est figée pour la future évaluation finale.

## Phase 05 — ANN 1 baseline

Le notebook entraîne le réseau `30 → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, Sigmoid)` sur CPU, avec Train et Validation seulement :

```bash
OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_url_ann_baseline.ipynb
.venv/bin/python -m pytest -q
```

Le module [ann_baseline.py](ann_baseline.py) vérifie les empreintes des partitions et du scaler avant et après l'entraînement, sauvegarde le meilleur checkpoint dans `models/url/ann_baseline.keras` et écrit l'historique, les métriques et les figures dans `reports/url/`. Le Test n'est pas chargé. Voir le [rapport de phase 05](../../reports/url/04_ann_baseline.md) pour les résultats réels et les limites. Le score Sigmoid ne doit pas être présenté comme une probabilité calibrée.

## Phases 06 et 07 — ANN 2, comparaison et Test final

ANN 2 reprend la compilation et les contrôles d'ANN 1, avec deux couches Dropout à 0,3. Après son entraînement, le notebook comparatif sélectionne un modèle et un seuil sur Validation, écrit `reports/url/06_selection.json` et `models/url/selected_model_metadata.json`, puis seulement ouvre le Test :

```bash
OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/05_url_ann_improved.ipynb
OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/06_url_model_comparison.ipynb
.venv/bin/python -m pytest -q
```

`ann_improved.py` produit `models/url/ann_improved.keras`, son historique et les courbes d'entraînement. `model_comparison.py` fournit deux fonctions distinctes : `select_on_validation` applique l'ordre F1, Recall, Precision, coût, puis balaie les seuils de 0,01 à 0,99 sur Validation ; `evaluate_frozen_test` exige cette sélection enregistrée et en vérifie l'empreinte avant de lire les valeurs Test. Le [rapport ANN 2](../../reports/url/05_ann_improved.md) et le [rapport comparatif](../../reports/url/06_model_comparison.md) donnent les métriques et limites. Les checkpoints et métadonnées locales dans `models/url/` restent exclus de Git ; le fichier de sélection suivi dans `reports/url/` conserve la décision reproductible. Aucun code Streamlit n'est modifié à cette étape.

## Phase 08 — audit des erreurs et généralisation externe

Le notebook `notebooks/07_url_error_analysis.ipynb` contrôle les empreintes figées, analyse les erreurs sur Test, calcule l'importance par permutation sur Validation et évalue le CSV officiel LegitPhish v2 après exclusion des URL et domaines de PhiUSIIL. Le CSV et l'archive d'origine sont dans `data/raw/urls/`, ignorés par Git. Le notebook vérifie leurs empreintes SHA-256 ; il ne consulte aucun hôte contenu dans les données.

```bash
MPLCONFIGDIR=/tmp/mpl_phishguard JUPYTER_RUNTIME_DIR=/tmp/jupyter_phishguard \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/07_url_error_analysis.ipynb
.venv/bin/python -m pytest -q
```

`error_analysis.py` fournit l'audit local et les cas synthétiques réservés. `external_evaluation.py` applique l'extracteur et le scaler existants au CSV externe, sans réentraînement. Les résultats détaillés sont dans `reports/url/07_error_analysis_summary.json` et `reports/url/07_external_results.json` ; voir le [rapport de phase 08](../../reports/url/07_error_analysis.md). Les scores sur les cas fictifs ne constituent pas une évaluation de généralisation.

## Diagnostic de biais — phase 08-bis

`bias_diagnostics.py` compare les distributions par classe et source, contrôle les colonnes préexistantes sans les utiliser, recalcule les métriques équilibrées sur le jeu externe filtré et distingue les collisions de vecteurs des URL réellement répétées :

```bash
MPLCONFIGDIR=/tmp/mpl_phishguard .venv/bin/python -m phishguard.url_model.bias_diagnostics
```

Le script lit les partitions, le scaler et les modèles figés sans les réécrire. Les mesures vont dans `reports/url/08bis_bias_diagnostics.json` ; l'interprétation et le protocole proposé sont dans le [rapport de diagnostic](../../reports/url/08bis_bias_diagnostics.md).

## Phases 10 et 11 — nouvelle expérience de généralisation

Le protocole révisé est dans [09_generalization_protocol.md](../../reports/url/09_generalization_protocol.md). Pendant ces deux phases, `URL-Phish v2` était réservé à la phase 12; son CSV local est dans `data/raw/urls/holdout/Dataset.csv`. La préparation ne chargeait que la colonne `url` de ce fichier pour retirer du développement les URL et domaines communs. Le partage de PhishTank avec LegitPhish est une limite de provenance déclarée. Les répétitions et éventuels conflits de labels du holdout ont ensuite été traités en phase 12 selon la règle fixée avant l'évaluation.

Pour reproduire les phases 10 et 11 avec les fichiers bruts autorisés :

```bash
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_prepare
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_train
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_uncertainty
.venv/bin/python -m pytest -q tests/test_url_generalization_v2.py
```

`generalization_prepare.py` écrit `data/processed/urls/v2/` et `models/url/v2/scaler.joblib`; `generalization_train.py` écrit les checkpoints des seeds 42 à 46, la sélection figée, les métriques et les figures dans `models/url/v2/` et `reports/url/v2/`. `generalization_uncertainty.py` calcule ensuite des intervalles bootstrap par domaine sur les métriques principales du modèle déjà figé. Les notebooks `08_url_generalization_preparation.ipynb` et `09_url_generalization_training.ipynb` vérifient les artefacts et affichent les résultats sans relancer les entraînements. Les rapports sont [phase 10](../../reports/url/10_generalization_preparation.md) et [phase 11](../../reports/url/11_generalization_training.md). Les anciens chemins `data/processed/urls/` et `models/url/` ne sont pas écrasés.

## Phase 12 — test externe consommé et livraison expérimentale

Le protocole figé a été exécuté une fois sur URL-Phish v2. Le nettoyage prédéfini a conservé **115 216** URL sur 116 600; la séparation avec le développement compte **0 URL canonique et 0 domaine** commun. Le protocole est **PASS**, mais la généralisation est **FAIL** : Macro-F1 **0,205071**, Balanced Accuracy **0,532269**, spécificité **0,079015**, avec **90 845 faux positifs**. Le [rapport de phase 12](../../reports/url/12_external_generalization.md) et le JSON `reports/url/v2/12_external_results.json` contiennent tous les résultats, les intervalles bootstrap et les limites. Le holdout est désormais consommé; aucune sélection ou optimisation ne doit utiliser ses résultats.

`predict_url.py` intègre le checkpoint **ANN 2 v2 seed 42**, le scaler v2, les **30 features** dans leur ordre figé et le seuil **0,53**. Les empreintes SHA-256 du modèle, du scaler, de la sélection, de la préparation, de l'extracteur et de la PSL locale sont vérifiées avant le chargement. Le score est un **score sigmoid non calibré**, pas une probabilité de phishing. Le modèle est **expérimental** et ne doit pas participer à une décision de risque automatique.

Par défaut, `predict_url(url)` lève `URLModelDisabledError` **sans produire de score**. Cette barrière évite que la fusion provisoire interprète le modèle comme fiable. Un appel explicite `predict_url(url, demo=True)` renvoie un `ModalityResult` réel pour une démonstration isolée; il ne faut pas transmettre ce résultat à `fuse_scores`. Les URL invalides sont rejetées, les artefacts manquants ou modifiés produisent `URLArtifactError`, et aucun hôte n'est résolu ni visité. Le mode de démonstration exige les dépendances de `phishguard/url_model/requirements.txt`; l'import du point d'entrée et le refus par défaut restent légers.

```python
from phishguard.url_model.predict_url import predict_url

result = predict_url("https://demo.example/path", demo=True)
print(result.model, result.score, result.threshold, result.label)
```

Les deux fichiers binaires nécessaires sont `models/url/v2/ann2_seed42.keras` et `models/url/v2/scaler.joblib`. Leurs métadonnées nécessaires sont `reports/url/v2/11_selection.json` et `reports/url/v2/10_preparation.json`; la PSL et l'extracteur restent dans le module. Tous les chemins, SHA-256 et commandes de transfert, installation et vérification sont dans la [livraison aux membres 3 et 4](../../reports/url/12_delivery_members_3_4.md). Les binaires restent exclus de Git et doivent être fournis séparément. Les modèles historiques demeurent inchangés.

La vérification manuelle finale a confirmé les six empreintes, **22 tests ciblés réussis** et le fonctionnement de `demo=True` sur une URL fictive. Aucun nouveau score du holdout n'a été calculé.
