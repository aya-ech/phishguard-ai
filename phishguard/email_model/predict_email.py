"""MEMBRE 1 - Point d'entree du modele e-mails (DistilBERT v2 fine-tune)."""
import re
from functools import lru_cache

from phishguard.common.config import MODELS
from phishguard.common.contracts import ModalityResult
from phishguard.email_model.preprocessing import clean_text

MODEL_DIR = MODELS / "email" / "distilbert_v2"
RAW_THRESHOLD = 0.15   # seuil du modele, choisi sur la validation v2 (pas sur le test)
THRESHOLD = 0.5        # seuil apres mise a l'echelle, voir to_risk
MAX_LENGTH = 256   # identique a l'entrainement

# Indices lisibles, transmis au LLM. Ils n'influencent pas le score du modele.
INDICES = {
    "Ton urgent": r"\b(urgent(?:ly)?|immediately|within \d+ hours?|as soon as possible|act now|"
                  r"urgence|immédiatement|sous \d+ ?h(?:eures)?)\b",
    "Demande d'identifiants": r"\b(password|passcode|log ?in|sign in|credentials|"
                              r"mot de passe|identifiants?|connectez-vous)\b",
    "Demande de verification de compte": r"\b((?:verify|confirm|update) your (?:\w+ ){0,2}(?:account|identity|information)|"
                                         r"(?:vérifiez|confirmez) (?:votre|vos) (?:compte|identité|informations))\b",
    "Menace de blocage": r"\b(suspended|suspension|deactivated|blocked|locked|"
                         r"suspendu|bloqué|désactivé)\b",
    "Promesse d'argent ou de gain": r"\b(lottery|winner|prize|million (?:dollars|usd)|inheritance|"
                                    r"loterie|gagnant|héritage)\b",
    "Presence d'un lien": r"\burltoken\b",
}


def find_indices(cleaned: str) -> list[str]:
    """Indices reellement observes, avec l'extrait qui les a declenches."""
    found = []
    for name, pattern in INDICES.items():
        match = re.search(pattern, cleaned, re.I)
        if match:
            extract = "" if name == "Presence d'un lien" else f' : "{match.group(0)}"'
            found.append(name + extract)
    return found


def to_risk(raw: float) -> float:
    """Ramene le seuil du modele a 0.5 pour un affichage coherent.

    L'ordre des messages et la decision phishing / legitime ne changent pas.
    Le resultat est un score de risque, pas une probabilite calibree.
    """
    if raw < RAW_THRESHOLD:
        return 0.5 * raw / RAW_THRESHOLD
    return 0.5 + 0.5 * (raw - RAW_THRESHOLD) / (1 - RAW_THRESHOLD)


@lru_cache(maxsize=1)
def _load():
    """Charge le modele une seule fois."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    return tokenizer, model.eval()


def predict_email(text: str) -> ModalityResult:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Le message est vide.")
    indices = find_indices(cleaned)
    if not (MODEL_DIR / "config.json").exists():
        # Modele pas encore recupere sur Drive : score factice, signale dans l'application
        return ModalityResult(0.5, THRESHOLD, "stub", indices, is_stub=True)

    import torch
    tokenizer, model = _load()
    inputs = tokenizer(cleaned, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        raw = torch.softmax(model(**inputs).logits.float(), dim=-1)[0, 1].item()
    return ModalityResult(to_risk(raw), THRESHOLD, "distilbert_v2", indices)


if __name__ == "__main__":
    for message in [
        "Your account has been suspended. Verify your account immediately: http://exemple.test/login",
        "Hi team, please find attached the notes from Monday's meeting. See you next week, Sarah",
    ]:
        r = predict_email(message)
        print(f"{r.score:.3f} -> {r.label} ({r.model}) | indices : {r.indices}\n   {message}\n")
