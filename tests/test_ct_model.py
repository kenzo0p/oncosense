import pytest
import torch

from lungrisk.ct.model import build_ct_model, check_input_shape


@pytest.mark.parametrize(
    ("arch", "side"), [("resnet10", 16), ("resnet18", 16), ("densenet121", 32)]
)
def test_architectures_output_one_logit(arch, side):
    model = build_ct_model({"architecture": arch})
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 1, side, side, side))
    assert out.shape == (2, 1)
    check_input_shape(model, (side, side, side))


def test_check_input_shape_explains_too_small_input():
    model = build_ct_model({"architecture": "densenet121"})
    model.train()
    with pytest.raises(ValueError, match="output_shape"):
        check_input_shape(model, (16, 16, 16))
    assert model.training  # mode restored even on failure


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"architecture": None}, "must be one of"),
        ({"architecture": "vit"}, "must be one of"),
        ({"architecture": "resnet10", "params": {"num_classes": 2}}, "must not set"),
    ],
)
def test_bad_model_config(cfg, match):
    with pytest.raises(ValueError, match=match):
        build_ct_model(cfg)
