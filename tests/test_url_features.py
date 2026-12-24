"""Tests de l'extracteur URL avec des chaînes fictives, sans accès réseau."""

import math
import socket

import numpy as np
import pytest
import tldextract

from phishguard.url_model.feature_extraction import (
    FEATURE_NAMES,
    PSL_PATH,
    extract_features,
    extract_features_batch,
    validate_url,
)
from phishguard.url_model.features import extract_features as legacy_extract_features


def test_feature_names_are_stable_and_unique():
    assert len(FEATURE_NAMES) == 30
    assert len(set(FEATURE_NAMES)) == 30
    assert list(extract_features("https://example.com")) == list(FEATURE_NAMES)


def test_http_https_and_lengths():
    http = extract_features("http://example.com/a")
    https = extract_features("https://example.com/a")
    assert (http["is_https"], https["is_https"]) == (0, 1)
    assert http["url_length"] == len("http://example.com/a")
    assert http["hostname_length"] == len("example.com")
    assert http["path_length"] == 2


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8080/a", "https://[2001:db8::1]/x",
])
def test_ipv4_and_ipv6(url):
    features = extract_features(url)
    assert features["has_ip"] == 1
    assert features["subdomain_count"] == 0


def test_compound_suffix_and_multiple_subdomains():
    assert extract_features("https://a.b.example.co.uk")["subdomain_count"] == 2
    assert extract_features("https://a.b.example.com")["subdomain_count"] == 2


def test_private_and_unknown_suffix_policy():
    assert extract_features("https://site.github.io")["subdomain_count"] == 0
    assert extract_features("https://a.b.unknownsuffix")["subdomain_count"] == 0


def test_query_fragment_port_and_path_structure():
    f = extract_features("https://example.com:8443/a//b/?x=1&x=&flag#part")
    assert f["has_explicit_port"] == 1
    assert f["path_depth"] == 2
    assert f["query_param_count"] == 3
    assert f["fragment_length"] == 4
    assert f["has_double_slash_in_path"] == 1
    assert f["query_length"] == len("x=1&x=&flag")


def test_percent_encoding_punycode_and_userinfo():
    f = extract_features("https://user:pass@xn--bcher-kva.example.com/a%2Fb")
    assert f["has_percent_encoding"] == 1
    assert f["percent_count"] == 1
    assert f["has_punycode"] == 1
    assert f["has_userinfo"] == 1
    assert f["at_count"] == 1


def test_keyword_is_lexical_only():
    assert extract_features("https://example.com/login/verify")["suspicious_keyword_count"] == 2
    assert extract_features("https://example.com/blogin")["suspicious_keyword_count"] == 0


def test_entropy_and_ratios_are_finite():
    url = "https://example.com/a1"
    f = extract_features(url)
    assert all(math.isfinite(value) for value in f.values())
    assert f["digit_count"] == 1
    assert f["digit_ratio"] == pytest.approx(1 / len(url))
    assert 0 <= f["letter_ratio"] <= 1
    assert 0 <= f["special_char_ratio"] <= 1
    assert f["url_entropy"] > 0


@pytest.mark.parametrize("url,exception", [
    ("", ValueError), ("example.com", ValueError), ("ftp://example.com", ValueError),
    ("https:///path", ValueError), ("https://example.com:99999", ValueError),
    ("https://example.com:", ValueError), ("https://bad host.example", ValueError),
    (None, TypeError),
])
def test_invalid_inputs_are_explicit(url, exception):
    with pytest.raises(exception):
        validate_url(url)
    with pytest.raises(exception):
        extract_features(url)


def test_batch_shape_order_determinism_and_legacy_import():
    urls = ["https://example.com/a", "http://a.b.example.co.uk:80/x?y=1"]
    matrix = extract_features_batch(urls)
    assert matrix.shape == (2, 30)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    expected = np.array([list(extract_features(url).values()) for url in urls], dtype=np.float32)
    np.testing.assert_array_equal(matrix, expected)
    np.testing.assert_array_equal(matrix, extract_features_batch(iter(urls)))
    np.testing.assert_array_equal(matrix, extract_features_batch(urls))
    assert extract_features_batch([]).shape == (0, 30)
    assert legacy_extract_features(urls[0]) == extract_features(urls[0])


def test_batch_error_does_not_echo_url():
    with pytest.raises(ValueError, match="indice 1") as error:
        extract_features_batch(["https://example.com", "ftp://private.example.com"])
    assert "private.example.com" not in str(error.value)
    with pytest.raises(TypeError, match="Un lot"):
        extract_features_batch("https://example.com")


def test_psl_snapshot_works_without_socket(monkeypatch):
    def deny_socket(*args, **kwargs):
        raise AssertionError("socket réseau inattendu")

    monkeypatch.setattr(socket, "socket", deny_socket)
    extractor = tldextract.TLDExtract(
        suffix_list_urls=(PSL_PATH.as_uri(),), cache_dir=None,
        fallback_to_snapshot=False, include_psl_private_domains=True,
    )
    result = extractor("a.b.example.co.uk")
    assert (result.subdomain, result.domain, result.suffix) == ("a.b", "example", "co.uk")
