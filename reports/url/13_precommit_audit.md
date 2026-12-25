# Audit de livraison URL avant commit

Audit statique sur `feature/url-detection`. Aucun entraînement, test, notebook, ajout à l'index, commit, push ou merge n'a été exécuté. Aucun fichier local n'a été supprimé ni déplacé. Les modules email, fusion, communs et interface n'ont pas été modifiés.

## Inventaire et décision

Au contrôle précédant la création de ce rapport, Git comptait **33 fichiers suivis** et **118 fichiers non suivis visibles**, sur l'ensemble du dépôt. Les modifications suivies existantes sont `.gitignore`, `requirements.txt`, `features.py` et `predict_url.py`; elles appartiennent à la préparation et à l'intégration URL. Les fichiers historiques non suivis constituent l'essentiel de la livraison : leur statut ne signifie pas qu'ils sont temporaires.

| Ensemble | Décision | Justification |
|---|---|---|
| `phishguard/url_model/*.py`, `requirements.txt` du module, ressources PSL | Versionner | Extraction, inférence, acquisition, expériences et audits reproductibles; `features.py` assure les imports historiques. |
| `tests/test_url_*.py` | Versionner | Vérification de l'extraction, de la préparation, des métriques et de l'inférence. |
| `notebooks/01_url_eda.ipynb` à `10_url_external_generalization.ipynb` | Versionner | Étapes distinctes du protocole; environ 1,49 Mo au total, sorties existantes conservées. |
| `reports/url/*.md`, `*.json`, historiques CSV et scan de seuil | Versionner | Rapports finaux, provenance, sélection et preuves agrégées; certains fichiers sont des entrées des scripts d'audit. |
| `reports/url/v2/10_preparation.json`, `11_selection.json` | **Versionner impérativement, sans modification** | Dépendances directes de `predict_url.py`, avec SHA-256 figés. |
| Autres JSON v2, `*_history.csv`, `validation_threshold_scan.csv` | Versionner | Résultats multi-seeds, Test interne, bootstrap et évaluation externe; historiques petits et cités par les rapports. |
| `reports/url/figures/*.png`, `reports/url/v2/figures/*.png` | Versionner | Figures distinctes et référencées par les rapports ou notebooks; environ 2,3 Mo au total. |
| `PROJECT_HANDOVER.md`, README URL, `.gitignore`, changement URL de `requirements.txt` | Versionner après revue | Installation, livraison et continuité du projet. |
| `reports/url/v2/validation_scores.npz` | **Local uniquement** | Environ 756 Kio de scores individuels intermédiaires; nécessaire au recalcul de `generalization_uncertainty.py`, pas à l'inférence ni à la lecture du résultat bootstrap livré. |
| `data/raw/**`, `data/processed/**` | Local uniquement | Datasets, matrices, manifestes et partitions; empreintes et résultats agrégés conservés dans les JSON versionnables. |
| `models/**` | Local uniquement, transfert séparé | Checkpoints historiques/v2, scaler et métadonnées dupliquées; les fichiers indispensables à la démonstration sont listés avec leurs SHA-256 dans la livraison. |
| Environnements virtuels, `__pycache__`, caches pytest/Jupyter/outils, secrets | Local uniquement | Fichiers générés ou privés, déjà exclus. |
| Futurs binaires, journaux et fichiers temporaires sous `reports/url/` | Local uniquement | Exclusion préventive limitée au périmètre URL. |

## Changements de `.gitignore`

Les exclusions existantes des datasets, modèles, environnements, caches et secrets sont conservées. Les ajouts portent sur :

- les matrices et sérialisations binaires sous `reports/url/` : `*.npz`, `*.npy`, `*.pkl`, `*.pickle`, `*.joblib`, `*.keras`, `*.h5`;
- les sous-dossiers URL `logs/`, `tensorboard/`, `tmp/`, `temp/` et les fichiers `*.log`, `*.tmp`, `*.bak`, `*~`;
- les fichiers Python compilés à la racine du module URL et le cache Jupyter `notebooks/.virtual_documents/`;
- les exceptions explicites pour `reports/url/v2/10_preparation.json` et `11_selection.json`.

Pas de règle globale sur les CSV, JSON, notebooks ou PNG : une telle règle masquerait les historiques, les métadonnées d'inférence ou les preuves de l'expérience. Les anciens modèles ne sont pas supprimés. Les `.gitkeep` suivis restent disponibles.

## Références et contrôles statiques

Les cibles des liens Markdown des rapports URL et du README du module existent localement. Les historiques CSV et toutes les figures référencées sont maintenus versionnables. Le rapport de phase 11 précise désormais que `validation_scores.npz` est local : le recalcul du bootstrap Validation nécessite ce fichier, alors que `11_group_bootstrap.json` suffit pour consulter les résultats mesurés. Une reproduction complète nécessite aussi les données et modèles transférés séparément; ce dépôt ne prétend pas les fournir.

`git check-ignore` confirme l'exclusion du modèle, du scaler et de la matrice de scores, ainsi que l'autorisation des deux JSON indispensables. L'extracteur et la PSL ne sont pas ignorés. Aucun fichier déjà suivi n'est couvert par les règles d'exclusion actuelles : aucune opération `git rm --cached` n'est nécessaire. Les empreintes d'inférence ne sont pas changées par cet audit.

**Verdict : PASS pour la préparation statique du périmètre de livraison.** Validation humaine attendue avant toute mise à l'index. Les tests déjà mesurés restent documentés dans les rapports; cet audit n'en a exécuté aucun.
