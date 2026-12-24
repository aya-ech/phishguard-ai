"""Inférence URL expérimentale, réservée à une démonstration explicite.

Le modèle v2 échoue sur URL-Phish v2 (spécificité 0,079). Le point d'entrée
refuse donc par défaut tout score susceptible d'alimenter la fusion automatique.
Les URL sont analysées localement comme des chaînes; aucun HTTP/DNS n'est utilisé.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from phishguard.common.contracts import ModalityResult


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/url/v2/ann2_seed42.keras"
SCALER_PATH = ROOT / "models/url/v2/scaler.joblib"
SELECTION_PATH = ROOT / "reports/url/v2/11_selection.json"
PREPARATION_PATH = ROOT / "reports/url/v2/10_preparation.json"
PSL_PATH = Path(__file__).resolve().parent / "resources/public_suffix_list.dat"
EXTRACTOR_PATH = Path(__file__).resolve().parent / "feature_extraction.py"

EXPECTED_SELECTION_SHA256 = "d8fdecbbcd3d59dd61cbb96cf04dcc666f8e15e26336d3450cdf3096b5ac8f67"
EXPECTED_EXTRACTOR_SHA256 = "51b63ef15faccdeb06197c477bbd0bffba2746755f08d99fad488988eb5d5e5f"
THRESHOLD = 0.53
MODEL_NAME = "ann2_v2_seed42_experimental_uncalibrated"


class URLModelDisabledError(RuntimeError):
    """La voie de démonstration doit être activée explicitement."""


class URLArtifactError(RuntimeError):
    """Un artefact nécessaire manque ou diffère de la version figée."""


def _sha256(path: Path) -> str:
    if not path.is_file():
        raise URLArtifactError(f"Artefact URL manquant : {path}")
    digest = sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise URLArtifactError(f"Artefact URL illisible : {path}") from exc
    return digest.hexdigest()


def _require_hash(path: Path, expected: str) -> None:
    if _sha256(path) != expected:
        raise URLArtifactError(f"Empreinte SHA-256 incorrecte : {path}")


def _verify_artifacts() -> dict:
    """Vérifie les sources et artefacts figés avant tout chargement pickle/Keras."""
    _require_hash(SELECTION_PATH, EXPECTED_SELECTION_SHA256)
    try:
        selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise URLArtifactError("Sélection URL v2 illisible") from exc
    if (selection.get("selected_architecture") != "ann2" or
            selection.get("selected_seed") != 42 or
            selection.get("model_file") != MODEL_PATH.name or
            selection.get("threshold") != THRESHOLD):
        raise URLArtifactError("Modèle ou seuil différents de la sélection Validation")
    try:
        expected_preparation = selection["preparation_sha256"]
        expected_model = selection["model_sha256"]
        expected_scaler = selection["scaler_sha256"]
    except KeyError as exc:
        raise URLArtifactError("Sélection URL v2 incomplète") from exc
    _require_hash(PREPARATION_PATH, expected_preparation)
    try:
        preparation = json.loads(PREPARATION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise URLArtifactError("Métadonnées de préparation v2 illisibles") from exc
    _require_hash(EXTRACTOR_PATH, EXPECTED_EXTRACTOR_SHA256)
    from phishguard.url_model.feature_extraction import FEATURE_NAMES

    if (preparation.get("feature_count") != 30 or
            tuple(preparation.get("feature_names", ())) != FEATURE_NAMES or
            preparation.get("label_convention") != {"0": "legitimate", "1": "phishing"}):
        raise URLArtifactError("Ordre des 30 features ou labels incompatible")
    try:
        expected_psl = preparation["source_fingerprints"]["psl"]
    except KeyError as exc:
        raise URLArtifactError("Empreinte PSL absente de la préparation") from exc
    for path, expected in (
        (MODEL_PATH, expected_model),
        (SCALER_PATH, expected_scaler),
        (PSL_PATH, expected_psl),
    ):
        _require_hash(path, expected)
    return preparation


@lru_cache(maxsize=1)
def _load_cached():
    """Charge une fois les artefacts vérifiés; le SHA est recontrôlé par appel."""
    import joblib
    import numpy as np
    import tensorflow as tf

    scaler = joblib.load(SCALER_PATH)
    if getattr(scaler, "n_features_in_", None) != 30:
        raise URLArtifactError("Scaler URL v2 incompatible avec 30 features")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    if (model.count_params() != 14_337 or model.input_shape != (None, 30) or
            model.output_shape != (None, 1)):
        raise URLArtifactError("Architecture ANN 2 v2 incompatible")
    if not (np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all()):
        raise URLArtifactError("Scaler URL v2 non fini")
    return scaler, model


def predict_url(url: str, *, demo: bool = False) -> ModalityResult:
    """Retourne un ``ModalityResult`` uniquement en mode démonstration explicite.

    ``score`` est un score sigmoid **non calibré**, pas une probabilité de
    phishing. Ce modèle est expérimental et ne doit pas alimenter une décision
    automatique de risque. Sans ``demo=True``, aucune inférence n'a lieu.

    Lève ``URLModelDisabledError`` par défaut, ``ValueError``/``TypeError``
    pour une URL invalide, et ``URLArtifactError`` si un fichier manque ou
    diffère de son empreinte figée.
    """
    if not demo:
        raise URLModelDisabledError(
            "Modèle URL expérimental désactivé pour les décisions automatiques ; "
            "utiliser demo=True pour une démonstration isolée."
        )
    import numpy as np

    _require_hash(EXTRACTOR_PATH, EXPECTED_EXTRACTOR_SHA256)
    from phishguard.url_model.feature_extraction import FEATURE_NAMES, extract_features, validate_url

    validate_url(url)
    preparation = _verify_artifacts()
    scaler, model = _load_cached()
    if (int(scaler.n_samples_seen_) != preparation["scaler_fit_rows"] or
            not np.array_equal(scaler.mean_, preparation["scaler_mean"]) or
            not np.array_equal(scaler.scale_, preparation["scaler_scale"])):
        raise URLArtifactError("Scaler différent du Train v2")
    features = extract_features(url)
    if tuple(features) != FEATURE_NAMES:
        raise URLArtifactError("Ordre des features extrait incorrect")
    row = np.asarray([tuple(features.values())], dtype=np.float32)
    if not np.isfinite(row).all():
        raise URLArtifactError("Features URL non finies")
    transformed = scaler.transform(row).astype(np.float32)
    if transformed.shape != (1, 30) or not np.isfinite(transformed).all():
        raise URLArtifactError("Prétraitement URL non fini ou mal dimensionné")
    output = np.asarray(model(transformed, training=False).numpy())
    if output.shape != (1, 1) or not np.isfinite(output).all():
        raise URLArtifactError("Sortie ANN 2 v2 non finie ou mal dimensionnée")
    score = float(output[0, 0])
    if not 0.0 <= score <= 1.0:
        raise URLArtifactError("Score ANN 2 v2 hors de [0, 1]")
    return ModalityResult(score=score, threshold=THRESHOLD, model=MODEL_NAME,
                          indices=[], is_stub=False)
