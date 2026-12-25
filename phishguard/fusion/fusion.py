"""MEMBRE 3 - Combinaison des scores disponibles."""
from phishguard.common.contracts import GlobalResult, ModalityResult

LOW, HIGH = 0.4, 0.7      # seuils provisoires des niveaux de risque
URL_PROVISOIRE = True     # passer a False quand le modele URL sera valide


def fuse_scores(email: ModalityResult | None = None,
                urls: list[ModalityResult] | None = None) -> GlobalResult:
    # Les faux scores (is_stub) sont ignores
    if email is not None and email.is_stub:
        email = None
    urls = [u for u in (urls or []) if not u.is_stub]
    if email is None and not urls:
        raise ValueError("Aucun modele disponible pour analyser cette saisie.")

    # Plusieurs liens : on garde le plus suspect
    worst = max((u.score for u in urls), default=None)
    if email is None:
        score = worst
    elif worst is None or worst <= email.score:
        score = email.score                  # l'URL ne fait pas baisser le risque
    else:
        score = (email.score + worst) / 2    # l'URL peut l'augmenter

    level = "eleve" if score >= HIGH else "moyen" if score >= LOW else "faible"
    # Un modele URL provisoire ne suffit pas, seul, a conclure "eleve"
    if URL_PROVISOIRE and email is None and level == "eleve":
        level = "moyen"

    indices = [i for r in ([email] if email else []) + urls for i in r.indices]
    return GlobalResult(score=score, level=level, indices=indices)