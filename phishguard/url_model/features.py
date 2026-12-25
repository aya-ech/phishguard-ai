"""Compatibilité pour les imports existants du module URL."""

from .feature_extraction import FEATURE_NAMES, extract_features, extract_features_batch

__all__ = ["FEATURE_NAMES", "extract_features", "extract_features_batch"]
