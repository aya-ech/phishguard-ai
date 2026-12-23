import pytest

from phishguard.common.contracts import ModalityResult
from phishguard.email_model.predict_email import predict_email
from phishguard.email_model.preprocessing import clean_text, extract_urls
from phishguard.fusion.fusion import fuse_scores


def R(score):
    return ModalityResult(score=score, threshold=0.5, model="test")


def test_nettoyage_garde_le_texte_du_lien():
    out = clean_text('<p>Bonjour</p><a href="http://faux.test/x">Cliquez ici</a> pour payer')
    assert out == "Bonjour urltoken Cliquez ici pour payer"


def test_nettoyage_url_et_adresse():
    assert clean_text("Voir <http://faux.test> ou a.b@faux.test") == "Voir < urltoken > ou emailtoken"


def test_extraction_url():
    assert extract_urls("Va sur http://faux.test/a. Puis http://faux.test/a") == ["http://faux.test/a"]


def test_message_vide():
    with pytest.raises(ValueError):
        predict_email("  ")


def test_fusion():
    assert fuse_scores(email=R(0.8)).score == 0.8
    assert fuse_scores(urls=[R(0.1), R(0.9)]).score == 0.9
    assert fuse_scores(R(0.8), [R(0.4)]).score == pytest.approx(0.6)
    with pytest.raises(ValueError):
        fuse_scores()
