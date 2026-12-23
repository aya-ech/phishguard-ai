"""MEMBRE 3 - Combinaison des scores disponibles."""
from phishguard.common.contracts import GlobalResult, ModalityResult

# Valeurs provisoires. TODO membre 3 : les choisir et les justifier sur la validation
WEIGHT_EMAIL = 0.5
LOW, HIGH = 0.4, 0.7


def fuse_scores(email: ModalityResult | None = None,
                urls: list[ModalityResult] | None = None) -> GlobalResult:
    urls = urls or []
    if email is None and not urls:
        raise ValueError("Aucune modalite a combiner.")
    # Un seul lien dangereux suffit : on garde l'URL la plus risquee
    worst = max((u.score for u in urls), default=None)
    if email is None:
        score = worst
    elif worst is None:
        score = email.score
    else:
        score = WEIGHT_EMAIL * email.score + (1 - WEIGHT_EMAIL) * worst
    level = "eleve" if score >= HIGH else "moyen" if score >= LOW else "faible"
    indices = [i for r in ([email] if email else []) + urls for i in r.indices]
    return GlobalResult(score=score, level=level, indices=indices)
