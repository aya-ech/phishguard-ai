# PhishGuard AI

Détection de phishing à partir d'un message, d'une URL, ou des deux.

## Installation (Windows, cmd)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python -m streamlit run app/streamlit_app.py
```

Python 3.10 ou plus récent. Pour l'entraînement : `pip install -r requirements-train.txt`.

## Qui travaille où

| Membre | Dossier | Fonction à livrer |
|---|---|---|
| 1, e-mails | `phishguard/email_model/` | `predict_email(text)` |
| 2, URL | `phishguard/url_model/` | `predict_url(url)` |
| 3, fusion et LLM | `phishguard/fusion/` | `fuse_scores(email, urls)` et `explain(result)` |
| 4, application et tests | `app/`, `tests/`, `reports/cas_annotes/` | `streamlit_app.py` |

`phishguard/common/` est partagé : format d'échange, métriques et chemins. Prévenir l'équipe avant de le modifier.

## Règles

- Ne jamais ouvrir une URL suspecte : elle est traitée comme du texte.
- Label 1 = phishing, label 0 = légitime.
- Choisir les seuils sur la validation, jamais sur le test.
- Les données et les modèles ne vont pas sur Git : les partager par Drive.
- Un score factice porte `is_stub=True`. L'enlever une fois le vrai modèle branché.

## Données e-mails

Placer les CSV Kaggle dans `data/raw/emails/`, puis lancer :

```
python -m phishguard.email_model.prepare_data
```
