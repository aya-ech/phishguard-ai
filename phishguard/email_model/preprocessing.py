"""MEMBRE 1 - Nettoyage du texte, identique a l'entrainement et a la prediction."""
import html
import re

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.I)
LINK_TAG_RE = re.compile(r"<a\b[^>]*\bhref\s*=[^>]*>", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
STYLE_RE = re.compile(r"<(script|style)\b.*?</\1\s*>", re.I | re.S)
TAG_RE = re.compile(r"</?[a-zA-Z!][^>]*>")


def extract_urls(text: str) -> list[str]:
    """Liste les URL du message brut, sans jamais les ouvrir."""
    found = (u.rstrip(".,;:!?)]") for u in URL_RE.findall(html.unescape(str(text))))
    return list(dict.fromkeys(found))


def clean_text(text: str) -> str:
    """Remplace liens et adresses par des jetons neutres et retire le HTML."""
    t = html.unescape(str(text))
    t = STYLE_RE.sub(" ", t)
    t = LINK_TAG_RE.sub(" urltoken ", t)
    t = URL_RE.sub(" urltoken ", t)
    t = EMAIL_RE.sub(" emailtoken ", t)
    t = TAG_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()
