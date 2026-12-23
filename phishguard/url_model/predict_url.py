"""MEMBRE 2 - Point d'entree du modele URL."""
from phishguard.common.contracts import ModalityResult


def predict_url(url: str) -> ModalityResult:
    if not url.strip():
        raise ValueError("L'URL est vide.")
    # TODO membre 2 : extract_features puis meilleur ANN (models/url)
    return ModalityResult(score=0.5, threshold=0.5, model="stub", is_stub=True)
