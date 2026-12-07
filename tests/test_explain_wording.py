"""The wording of every Stage 4 output: "associated with higher predicted risk"."""

import pytest

from lungrisk.explain import wording
from lungrisk.explain.wording import HIGHER, LOWER, check_wording, forbidden_words


def test_phrases():
    assert HIGHER == "associated with higher predicted risk"
    assert LOWER == "associated with lower predicted risk"
    assert HIGHER in wording.SHAP_INTERPRETATION and LOWER in wording.SHAP_INTERPRETATION
    assert HIGHER in wording.GRAD_CAM_INTERPRETATION
    assert "not for clinical use" in wording.DISCLAIMER


@pytest.mark.parametrize(
    "text",
    [wording.SHAP_INTERPRETATION, wording.GRAD_CAM_INTERPRETATION, wording.DISCLAIMER, HIGHER],
)
def test_shared_texts_pass_the_check(text):
    assert check_wording(text) == text


@pytest.mark.parametrize(
    "text", ["Smoking causes the risk", "a CAUSAL effect", "the cause of cancer", "Causing it"]
)
def test_check_wording_rejects(text):
    with pytest.raises(ValueError, match=HIGHER):
        check_wording(text)


def test_forbidden_words_are_whole_words():
    assert forbidden_words("x causes y; a causal link") == ["causes", "causal"]
    assert forbidden_words("flagged because the map did not change") == []
