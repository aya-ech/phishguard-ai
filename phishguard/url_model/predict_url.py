"""Inference URL - ANN 1 V3.

Prototype academique valide sur un test interne.
Le score sigmoid n'est pas une probabilite calibree.
Aucune requete HTTP ou DNS n'est effectuee.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from phishguard.common.contracts import ModalityResult


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/url/v3/ann1_full.keras"
SCALER_PATH = ROOT / "models/url/v3/scaler_full.joblib"
SELECTION_PATH = ROOT / "models/url/v3/selection.json"

PSL_PATH = (
    Path(__file__).resolve().parent
    / "resources/public_suffix_list.dat"
)

EXTRACTOR_PATH = (
    Path(__file__).resolve().parent
    / "feature_extraction.py"
)

THRESHOLD = 0.86
MODEL_NAME = "ann1_v3_full_uncalibrated"
FEATURE_COUNT = 30
TRAIN_ROWS = 287567

EXPECTED_HASHES = {
    MODEL_PATH: "a4214a2a733c0e1ab335b447338d820869136d4f1d154d0aacecda20c3395a27",
    SCALER_PATH: "f38252c2c8d80db1c19d7ac644a2a1b8c69a7adff61a581371fcea7d21f804ca",
    SELECTION_PATH: "2d21d1ca1bdec33a76e25146655ecbcc54fc26602c44621ff47cc0a0a2eb0946",
    EXTRACTOR_PATH: "51b63ef15faccdeb06197c477bbd0bffba2746755f08d99fad488988eb5d5e5f",
    PSL_PATH: "b16474c7928c9cfba39539a6b40d546266e4b1f5576b4d8d5fe849ec5b2a0272",
}


class URLModelDisabledError(RuntimeError):
    """Exception conservee pour compatibilite avec V2."""


class URLArtifactError(RuntimeError):
    """Artefact absent, invalide ou incompatible."""


def _sha256(path: Path) -> str:
    if not path.is_file():
        raise URLArtifactError(
            f"Artefact URL manquant : {path}"
        )

    digest = sha256()

    try:
        with path.open("rb") as stream:
            for block in iter(
                lambda: stream.read(1024 * 1024), b""
            ):
                digest.update(block)

    except OSError as exc:
        raise URLArtifactError(
            f"Artefact URL illisible : {path}"
        ) from exc

    return digest.hexdigest()


def _verify_artifacts():
    for path, expected in EXPECTED_HASHES.items():
        if _sha256(path) != expected:
            raise URLArtifactError(
                f"Empreinte SHA-256 incorrecte : {path}"
            )

    try:
        selection = json.loads(
            SELECTION_PATH.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise URLArtifactError(
            "Selection V3 illisible"
        ) from exc

    from phishguard.url_model.feature_extraction import (
        FEATURE_NAMES,
    )

    if (
        selection.get("name") != "ann1_full"
        or selection.get("model_file") != MODEL_PATH.name
        or selection.get("scaler_file") != SCALER_PATH.name
        or selection.get("threshold") != THRESHOLD
        or selection.get("parameters") != 4097
        or tuple(selection.get("features", []))
        != tuple(FEATURE_NAMES)
    ):
        raise URLArtifactError(
            "Selection V3 incompatible"
        )

    return selection


@lru_cache(maxsize=1)
def _load_cached():
    import joblib
    import numpy as np
    import tensorflow as tf

    try:
        scaler = joblib.load(SCALER_PATH)

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False,
            safe_mode=True,
        )
    except Exception as exc:
        raise URLArtifactError(
            "Impossible de charger les artefacts V3"
        ) from exc

    if scaler.n_features_in_ != FEATURE_COUNT:
        raise URLArtifactError(
            "Scaler incompatible avec les 30 features"
        )

    if not np.all(
        np.asarray(scaler.n_samples_seen_) == TRAIN_ROWS
    ):
        raise URLArtifactError(
            "Scaler incompatible avec Train V3"
        )

    if (
        not np.isfinite(scaler.mean_).all()
        or not np.isfinite(scaler.scale_).all()
        or not (scaler.scale_ > 0).all()
    ):
        raise URLArtifactError("Scaler invalide")

    if (
        model.count_params() != 4097
        or model.input_shape != (None, FEATURE_COUNT)
        or model.output_shape != (None, 1)
    ):
        raise URLArtifactError(
            "Architecture ANN 1 V3 incompatible"
        )

    return scaler, model


def predict_url(
    url: str,
    *,
    demo: bool = False,
) -> ModalityResult:
    """Analyse une URL localement avec ANN 1 V3.

    Le score retourne est non calibre.
    Le modele est destine au prototype academique.

    Le parametre demo est conserve pour compatibilite.
    """

    import numpy as np

    selection = _verify_artifacts()

    from phishguard.url_model.feature_extraction import (
        extract_features,
        validate_url,
    )

    validate_url(url)

    features = extract_features(url)

    expected_features = selection["features"]

    if tuple(features) != tuple(expected_features):
        raise URLArtifactError(
            "Ordre des features incorrect"
        )

    row = np.asarray(
        [[features[name] for name in expected_features]],
        dtype=np.float64,
    )

    if not np.isfinite(row).all():
        raise URLArtifactError(
            "Features URL non finies"
        )

    scaler, model = _load_cached()

    transformed = scaler.transform(row).astype(np.float32)

    if (
        transformed.shape != (1, FEATURE_COUNT)
        or not np.isfinite(transformed).all()
    ):
        raise URLArtifactError(
            "Pretraitement URL invalide"
        )

    output = np.asarray(
        model(transformed, training=False).numpy()
    )

    if (
        output.shape != (1, 1)
        or not np.isfinite(output).all()
    ):
        raise URLArtifactError(
            "Sortie ANN 1 V3 invalide"
        )

    score = float(output[0, 0])

    if not 0.0 <= score <= 1.0:
        raise URLArtifactError(
            "Score hors de [0, 1]"
        )

    return ModalityResult(
        score=score,
        threshold=THRESHOLD,
        model=MODEL_NAME,
        indices=[],
        is_stub=False,
    )