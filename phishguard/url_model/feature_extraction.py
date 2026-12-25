"""Caractéristiques lexicales déterministes d'URL, sans DNS ni HTTP.

La même fonction ``extract_features`` sert à l'extraction par lot et à la future
inférence. Les résultats numériques n'impliquent jamais qu'une URL est malveillante.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sized
from ipaddress import ip_address
from math import log2
from pathlib import Path
import re
from urllib.parse import SplitResult, parse_qsl, urlsplit

import numpy as np
import tldextract


FEATURE_NAMES: tuple[str, ...] = (
    "url_length", "hostname_length", "path_length", "query_length",
    "fragment_length", "dot_count", "hyphen_count", "digit_count",
    "at_count", "percent_count", "slash_count", "question_count",
    "equal_count", "underscore_count", "ampersand_count",
    "subdomain_count", "path_depth", "query_param_count", "has_ip",
    "has_explicit_port", "is_https", "url_entropy", "digit_ratio",
    "special_char_ratio", "letter_ratio", "has_punycode",
    "has_percent_encoding", "suspicious_keyword_count", "has_userinfo",
    "has_double_slash_in_path",
)

PSL_PATH = Path(__file__).resolve().parent / "resources" / "public_suffix_list.dat"
_PSL = tldextract.TLDExtract(
    suffix_list_urls=(PSL_PATH.as_uri(),),
    cache_dir=None,
    fallback_to_snapshot=False,
    include_psl_private_domains=True,
)
_PERCENT_ENCODING = re.compile(r"%[0-9a-fA-F]{2}")
_KEYWORDS = (
    "account", "bank", "confirm", "login", "password", "pay",
    "secure", "signin", "update", "verify", "wallet",
)
_SUSPICIOUS_KEYWORD = re.compile(
    r"(?<![a-z])(?:" + "|".join(_KEYWORDS) + r")(?![a-z])", re.IGNORECASE
)


def _parse(url: str) -> tuple[SplitResult, str, bool]:
    """Valide la syntaxe retenue ; aucune vérification de disponibilité réseau."""
    if not isinstance(url, str):
        raise TypeError("L'URL doit être une chaîne de caractères")
    if not url:
        raise ValueError("L'URL est vide")
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("L'URL contient un espace ou un caractère de contrôle")
    try:
        parts = urlsplit(url)
        if parts.scheme.lower() not in {"http", "https"}:
            raise ValueError("Seuls les schémas HTTP et HTTPS explicites sont acceptés")
        if not parts.netloc or not parts.hostname:
            raise ValueError("L'URL doit avoir un hôte")
        port = parts.port  # Déclenche ValueError si le port est mal formé ou hors plage.
        if parts.netloc.endswith(":") and port is None:
            raise ValueError("Le port explicite est vide")
        host = parts.hostname.lower().rstrip(".")
        if not host:
            raise ValueError("L'hôte est vide")
        try:
            ip_address(host)
            is_ip = True
        except ValueError:
            is_ip = False
        return parts, host, is_ip
    except ValueError as error:
        raise ValueError(f"URL invalide : {error}") from error


def validate_url(url: str) -> None:
    """Lève TypeError/ValueError selon la même politique que l'extracteur."""
    _parse(url)


def extract_features(url: str) -> dict[str, int | float]:
    """Extrait 30 valeurs dans l'ordre de ``FEATURE_NAMES``.

    Tous les comptages portent sur la chaîne originale, sauf les longueurs des
    composants, la structure, les flags de l'hôte et la profondeur du chemin.
    Les ratios sont divisés par ``len(url)`` et l'entropie est en bits/caractère.
    ``ValueError``/``TypeError`` signalent les entrées invalides.
    """
    parts, host, is_ip = _parse(url)
    length = len(url)
    counts = Counter(url)
    digit_count = sum(char.isdigit() for char in url)
    letter_count = sum(char.isalpha() for char in url)
    special_count = sum(not char.isalnum() for char in url)
    entropy = -sum((n / length) * log2(n / length) for n in counts.values())

    if is_ip:
        subdomain_count = 0
    else:
        # Seul le fichier PSL du dépôt est lu. Les suffixes privés sont inclus.
        extracted = _PSL(host)
        subdomain_count = len(extracted.subdomain.split(".")) if extracted.suffix and extracted.domain and extracted.subdomain else 0

    values: tuple[int | float, ...] = (
        length, len(host), len(parts.path), len(parts.query), len(parts.fragment),
        url.count("."), url.count("-"), digit_count, url.count("@"),
        url.count("%"), url.count("/"), url.count("?"), url.count("="),
        url.count("_"), url.count("&"), subdomain_count,
        sum(bool(segment) for segment in parts.path.split("/")),
        len(parse_qsl(parts.query, keep_blank_values=True)),
        int(is_ip), int(parts.port is not None), int(parts.scheme.lower() == "https"),
        entropy, digit_count / length, special_count / length,
        letter_count / length,
        int(any(label.lower().startswith("xn--") for label in host.split("."))),
        int(bool(_PERCENT_ENCODING.search(url))),
        len(_SUSPICIOUS_KEYWORD.findall(url)),
        int(parts.username is not None), int("//" in parts.path),
    )
    return dict(zip(FEATURE_NAMES, values, strict=True))


def extract_features_batch(urls: Iterable[str]) -> np.ndarray:
    """Retourne une matrice float32 (n, 30), prête pour sklearn/Keras.

    La première URL invalide interrompt le lot et son indice est indiqué, sans
    recopier sa chaîne dans l'erreur. Une entrée vide donne une matrice (0, 30).
    """
    if isinstance(urls, (str, bytes)):
        raise TypeError("Un lot doit être un itérable d'URL, pas une chaîne unique")
    if isinstance(urls, Sized):
        matrix = np.empty((len(urls), len(FEATURE_NAMES)), dtype=np.float32)
        for index, url in enumerate(urls):
            try:
                matrix[index] = tuple(extract_features(url).values())
            except (TypeError, ValueError) as error:
                raise ValueError(f"URL invalide à l'indice {index} : {error}") from error
        return matrix

    rows = []
    for index, url in enumerate(urls):
        try:
            rows.append(tuple(extract_features(url).values()))
        except (TypeError, ValueError) as error:
            raise ValueError(f"URL invalide à l'indice {index} : {error}") from error
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))
