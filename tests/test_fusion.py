import pytest

from phishguard.common.contracts import ModalityResult
from phishguard.fusion.fusion import fuse_scores


def R(score, stub=False):
    return ModalityResult(score=score, threshold=0.5, model="test", is_stub=stub)


def test_url_faible_ne_baisse_pas_le_risque():
    assert fuse_scores(R(0.95), [R(0.10)]).level == "eleve"


def test_url_seule_provisoire_limitee_a_moyen():
    assert fuse_scores(urls=[R(0.85)]).level == "moyen"


def test_faux_score_ignore():
    assert fuse_scores(R(0.95), [R(0.5, stub=True)]).score == 0.95


def test_uniquement_des_faux_scores():
    with pytest.raises(ValueError):
        fuse_scores(urls=[R(0.5, stub=True)])