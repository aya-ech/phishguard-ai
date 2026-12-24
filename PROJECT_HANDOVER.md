# PhishGuard AI — project handover

**Snapshot:** 24 December 2026, branch `feature/url-detection`, updated after phase 12. This document describes the local workspace. It is not a claim that the current work has been committed or deployed.

## 1. Goal and requirements

PhishGuard AI is an academic phishing detector intended to accept an email message, a URL, or both, then return modality scores, a combined risk level, and explanations grounded in observed indicators. The planned work is split across email modeling, URL modeling, fusion/explanation, and the Streamlit app.

Project-wide rules from `README.md` and the URL protocol:

- Treat suspicious URLs strictly as text. Never browse, resolve, or fetch the hosts in a dataset or user input.
- Use the internal target convention **0 = legitimate, 1 = phishing**. Source CSV conventions differ and must be converted explicitly.
- Choose models, features, and thresholds using training/validation only. Keep the external holdout closed until the selected pipeline is frozen.
- Mark placeholder predictions with `is_stub=True`; do not present them as a working detector.
- Keep raw data, processed data, and model binaries out of Git. Do not publish raw URLs from datasets in reports or logs; some may contain sensitive query values.
- Treat sigmoid outputs as uncalibrated scores, despite the `ModalityResult` contract's legacy "probability" comment.

## 2. Technology and architecture

- **Language/runtime:** Python 3.10+; the local `.venv` is Python 3.12.
- **Application:** Streamlit (`app/streamlit_app.py`).
- **Data/ML:** pandas, NumPy, scikit-learn, TensorFlow/Keras, `tldextract`, `joblib`; matplotlib and JupyterLab for experiments; pytest for checks. `requirements.txt` is the small app/base set, `requirements-train.txt` adds broad training dependencies, and `phishguard/url_model/requirements.txt` is the URL experiment environment. Versions are currently unpinned.
- **Shared API:** `phishguard/common/contracts.py` defines `ModalityResult(score, threshold, model, indices, is_stub)` and `GlobalResult(score, level, indices)`. `label` is derived by comparing score with threshold. `phishguard/common/config.py` defines project paths.
- **Flow:** Streamlit reads optional message and URL, extracts URLs from message text, calls `predict_email` and `predict_url`, passes scores to `fuse_scores`, and renders `explain`. The app displays URL input as inert code text.
- **URL experiment:** static HTTP(S) lexical features → ordered 30-column `float32` matrix → Train-fitted `StandardScaler` → Keras ANN score → frozen validation threshold. The extractor uses a bundled Public Suffix List with private suffixes and does not need network access at inference time.
- **Fusion:** current implementation takes the highest URL score, averages it 50/50 with an email score when both exist, and maps combined score to `faible`/`moyen`/`eleve` at 0.4/0.7. These weights and cutoffs are provisional.

## 3. Repository map

```text
app/                         Streamlit UI
phishguard/common/            shared contracts, paths, metrics
phishguard/email_model/       email loading/cleaning and stub prediction
phishguard/url_model/         feature extraction, experiments, audits, gated demo prediction
phishguard/url_model/resources/public_suffix_list.dat  bundled PSL
phishguard/fusion/            provisional score fusion and explanation
data/raw/{emails,urls}/      local input CSVs; Git ignored
data/raw/urls/holdout/        consumed URL-Phish v2 CSV; Git ignored
data/processed/{emails,urls}/ derived splits/manifests; Git ignored
models/{email,url}/           local checkpoints/scalers; Git ignored
notebooks/                    URL phases 01–12 experiment notebooks
reports/{email,url,fusion,cas_annotes}/ experiment reports and figures
reports/url/v2/               new multi-source URL experiment results
tests/                        shared pipeline and URL tests
```

The key detailed guide is `phishguard/url_model/README.md`. The authoritative **revised** v2 protocol is the final section of `reports/url/09_generalization_protocol.md`; `reports/url/10_11_training_gate.md` records an earlier, superseded stop decision. Read both before changing the holdout protocol.

## 4. Implemented work

### Shared app, email, and fusion

- Email preprocessing removes HTML/script/style, masks URLs and email addresses, and extracts text URLs without fetching them. `prepare_data.py` can split local email CSVs when supplied.
- The Streamlit form, result display, stub warning, and baseline pipeline tests exist.
- `predict_email` remains a stub. `predict_url` now refuses automatic scoring by default; `demo=True` loads the experimental ANN 2 v2 after SHA-256 checks. The UI is still a prototype and does not expose this demo mode.
- Fusion has an executable placeholder rule. `explain` currently lists supplied indicators; no LLM or prompt comparison is integrated.

### Historical URL experiment (PhiUSIIL only; phases 01–08-bis)

- Download/EDA, 30 static lexical features, explicit label conversion, duplicate/conflict cleaning, domain-group Train/Validation/Test split, Train-only scaler, two ANN architectures, validation-only selection, error audit, and external LegitPhish evaluation are implemented and documented under `reports/url/`.
- The historical selected model is ANN 2 at threshold **0.52**. On its 35,305-row PhiUSIIL Test, phishing F1 was **0.995406**. This is an internal result, not evidence of broad deployment performance.
- The historical model failed a meaningful external generalization check: after URL/domain exclusions, LegitPhish contained 61,798 phishing and only 275 legitimate examples; ANN 2 classified **all 275 legitimate examples as phishing** (specificity 0). The apparent high accuracy/F1 was dominated by class prevalence. `reports/url/07_error_analysis.md` and `08bis_bias_diagnostics.md` explain the source shift and representation collisions.

### Revised URL v2 experiment (phases 09–12)

- The team accepted URL-Phish v2 as a **reserved external holdout despite partially shared PhishTank collection provenance** with LegitPhish. URL and registrable-domain overlap with development must be eliminated; collection independence is explicitly *not* claimed. This revision supersedes the earlier rejection in `10_11_training_gate.md`.
- `generalization_prepare.py` uses PhiUSIIL and LegitPhish for development, reading only the holdout's `url` column to exclude overlapping URL/domain groups. It preserves source strings, computes separate canonical keys for de-duplication, converts both development labels with `1 - source_label`, removes invalid/conflicting/duplicate rows, and makes a new 70/15/15 domain-disjoint split. It recalculates the same 30 features and fits a new scaler on Train only.
- Development has **276,117** retained URLs: Train **193,282**, Validation **41,418**, internal Test **41,417**. The new artifacts are isolated in `data/processed/urls/v2/`, `models/url/v2/`, and `reports/url/v2/`; historical artifacts were kept separate.
- `generalization_train.py` trains ANN 1 and ANN 2 with seeds 42–46, source/class weights derived from Train, Adam/BinaryCrossentropy, batch 256, and early stopping. A validation threshold scan (0.01–0.99) selected **ANN 2 seed 42, threshold 0.53**. The criterion was mean per-source, per-seed validation Macro-F1, with documented tie breakers. `reports/url/v2/11_selection.json` and `models/url/v2/selection.json` record selection and fingerprints.
- At the frozen threshold, the **internal** Test Macro-F1 is **0.995573**, balanced accuracy **0.995768**, and confusion counts TN/FP/FN/TP **18,849 / 45 / 137 / 22,386**. `generalization_uncertainty.py` produced 500 domain bootstrap samples. These are development-source results, not the external holdout result.
- Phase 12 evaluated URL-Phish v2 **once** after applying the pre-registered cleaning rule. Of 116,600 raw rows, one invalid URL and 1,383 same-label duplicates were excluded; there were no conflicting labels. The 115,216 retained URLs yielded Macro-F1 **0.205071**, balanced accuracy **0.532269**, specificity **0.079015**, and **90,845 false positives**. The protocol completed, but external generalization failed. `reports/url/12_external_generalization.md` contains the result and limitations. This holdout is now consumed; its SHA-256 remains `d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1`.

## 5. Current state and known issues

1. **External generalization failed.** The 115,216-row URL-Phish v2 holdout is consumed. Its 0.079015 specificity and 90,845 false positives preclude automatic risk scoring with ANN 2 v2. Do not tune the existing experiment on this result.
2. **URL scoring is gated.** `predict_url.py` checks hashes, feature order, scaler and threshold, then returns a real `ModalityResult` only with explicit `demo=True`. Its default call raises `URLModelDisabledError`, so the current Streamlit app displays an analysis error when an URL is present. Member 4 may add a separate, clearly labeled demo display; member 3 should keep this score out of `fuse_scores`. See `reports/url/12_delivery_members_3_4.md`.
3. **Email prediction, fusion tuning, and LLM explanation remain incomplete.** Email data/model files are not present in the current local workspace. Fusion constants are provisional and have no validation study here.
4. **Dataset/source bias remains a major risk.** Both external checks failed. Shared PhishTank provenance, source/class confounding, possible campaign overlap across domains, and URL feature collisions remain limitations; the phase 12 evaluation does not isolate a single cause.
5. **Reproducibility is local and fragile.** Raw CSVs, derived splits, and `.keras`/scaler files are Git ignored and must be transferred separately with integrity checks. The local URL sources are mostly untracked in Git; `features.py`, `.gitignore`, and `requirements.txt` are modified. There is one existing commit (`948e767`, initial architecture), and no work from this handover should be assumed committed. Do not overwrite existing artifacts by casually rerunning training.
6. **Dependency specifications are unpinned.** A fresh environment can resolve newer libraries and may not reproduce prior model binaries or metrics exactly. Preserve the working environment or record package versions before a reproducibility run.

## 6. Next tasks, in priority order

1. **Keep URL risk scoring disabled.** The evaluated ANN 2 v2 is available only for isolated demonstration with `demo=True`; do not forward its uncalibrated score to fusion or alerts. The selected checkpoint, scaler and metadata are transferred separately with the hashes in `reports/url/12_delivery_members_3_4.md`.
2. **Verify the integration manually after review.** Run the targeted URL inference tests and the full test suite; confirm the default API refuses scoring and the demo works on reserved fictional URLs. No model or holdout evaluation should be repeated.
3. **Complete the other modalities:** train and connect the email model; validate fusion weights/risk levels on appropriate validation data; implement grounded explanations and assess the planned LLM prompt variants without inventing indicators.
4. **Improve experiment portability:** pin/record dependency versions, define secure artifact transfer and checksum verification, and review/commit the many currently untracked source/report/test files. Keep data and models outside Git as specified.
5. **Further research after phase 12:** only with a new untouched external source, study source/class bias, ablations such as HTTPS/IP features, simple lexical baselines, calibration, and time/campaign robustness. Do not retrofit the consumed holdout.

## 7. Setup and execution

Run from the repository root. For a fresh Linux URL experiment environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r phishguard/url_model/requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app/streamlit_app.py
```

The base app instructions in `README.md` use `requirements.txt`; `requirements-train.txt` adds email/LLM training libraries. On Windows, use `.venv\Scripts\python` instead. The app cannot automatically score URLs and should not be presented as a trained end-to-end detector.

Local files needed to reproduce URL v2: `data/raw/urls/PhiUSIIL_Phishing_URL_Dataset.csv`, `data/raw/urls/legitphish_v2_url_features_extracted1.csv`, and `data/raw/urls/holdout/Dataset.csv`. The scripts require the recorded SHA-256 fingerprints and fail if sources differ. The original PhiUSIIL downloader is `python -m phishguard.url_model.download_phiusiil`; other raw sources must be supplied under the expected names. Never place URLs from these files in a browser.

To **rebuild** v2 artifacts intentionally (this rewrites local outputs and takes substantial CPU time):

```bash
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_prepare
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_train
MPLCONFIGDIR=/tmp/mpl_phishguard OMP_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2 \
  .venv/bin/python -m phishguard.url_model.generalization_uncertainty
```

The v2 notebooks `08_url_generalization_preparation.ipynb` and `09_url_generalization_training.ipynb` display/check existing outputs without rerunning the fits. The phase 12 notebook displays recorded external results. The phase reports contain exact artifact locations and measured conditions. An earlier full local test run completed with **48 passed**; subsequent manual verification of the URL inference, external evaluation helpers, and pipeline tests completed with **22 passed**, and the six delivery SHA-256 values matched. The fictional demo URL smoke check returned a `ModalityResult`; it is not a generalization result.

## 8. Conversation and continuity notes

- The immediate request was to create this handover so another assistant can continue. The user's IDE showed `reports/url/10_11_training_gate.md`, `data/raw/urls/holdout/Dataset.csv`, `data/raw/urls/Dataset.csv`, `pytest.ini`, and `reports/url/09_generalization_protocol.md` as open tabs. Only the holdout `Dataset.csv` was found at the stated path in this workspace; the development inputs used by the v2 code are the PhiUSIIL and LegitPhish CSVs named above. The two reports distinguish the **historical gate rejection** from the **later accepted revision**.
- Earlier project decisions are recorded in repository reports rather than in this chat: the v2 holdout may share PhishTank provenance, but its URLs/domains were disjoint from development; phase 12 applied the pre-registered cleaning rule after freeze and found poor external generalization.
- The user asked for a detailed handover and explicitly prohibited passwords, API keys, and secrets. This file contains none. Continue to avoid copying raw URL examples or local credential files into future handovers.
