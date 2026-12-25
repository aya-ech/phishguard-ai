"""Format d'echange entre les modules. Ne pas changer sans prevenir l'equipe."""
from dataclasses import dataclass, field


@dataclass
class ModalityResult:
    """Sortie de predict_email et de predict_url."""
    score: float  # score de phishing entre 0 et 1, pas necessairement calibre
    threshold: float             # seuil choisi sur la validation
    model: str                   # ex. "distilbert", "ann_v2"
    indices: list[str] = field(default_factory=list)  # indices reellement observes
    is_stub: bool = False        # True tant que le vrai modele n'est pas branche

    def __post_init__(self):
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score hors de [0, 1] : {self.score}")

    @property
    def label(self) -> str:
        return "phishing" if self.score >= self.threshold else "legitime"


@dataclass
class GlobalResult:
    """Sortie de fuse_scores."""
    score: float
    level: str                   # "faible", "moyen" ou "eleve"
    indices: list[str] = field(default_factory=list)
