"""MEMBRE 1 - Point d'entree du modele e-mails."""
from phishguard.common.contracts import ModalityResult
from phishguard.email_model.preprocessing import clean_text


def predict_email(text: str) -> ModalityResult:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Le message est vide.")
    # TODO membre 1 : charger le meilleur modele (models/email) et calculer le score sur `cleaned`
    return ModalityResult(score=0.5, threshold=0.5, model="stub", is_stub=True)
