"""Faux résultats URL, pour développer la fusion. Aucune vraie analyse."""
from phishguard.common.contracts import ModalityResult
from phishguard.fusion.fusion import fuse_scores


def mock_url(score: float) -> ModalityResult:
    return ModalityResult(score=score, threshold=0.52, model="mock")


def mock_email(score: float) -> ModalityResult:
    return ModalityResult(score=score, threshold=0.5, model="mock")


CAS = {
    "A. les deux suspects": (mock_email(0.95), [mock_url(0.85)]),
    "B. e-mail suspect seul": (mock_email(0.95), [mock_url(0.10)]),
    "C. URL suspecte seule": (mock_email(0.05), [mock_url(0.85)]),
    "D. URL sans message": (None, [mock_url(0.85)]),
}

if __name__ == "__main__":
    for nom, (email, urls) in CAS.items():
        r = fuse_scores(email, urls)
        print(f"{nom:28} -> {r.score:.3f} {r.level}")