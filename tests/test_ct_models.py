import pytest
import torch

from lungrisk.ct.models import (
    PATCH_ARCHITECTURES,
    ImageNetResNet2D,
    build_ct_model,
    build_patch_model,
    check_input_shape,
    check_patch_input,
    patch_dims,
)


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


# --- nodule patch models -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cfg", "shape"),
    [
        ({"architecture": "resnet18_3d"}, (1, 16, 16, 16)),
        ({"architecture": "resnet18_2d_imagenet", "pretrained": False}, (3, 16, 16)),
        (
            {"architecture": "resnet18_2d_imagenet", "pretrained": False, "input_size": 32},
            (3, 12, 12),
        ),
    ],
)
def test_patch_models_output_one_logit(cfg, shape):
    model = build_patch_model(cfg)
    assert patch_dims(cfg) == len(shape) - 1 == PATCH_ARCHITECTURES[cfg["architecture"]]
    check_patch_input(model, shape)
    model.eval()
    with torch.no_grad():
        assert model(torch.rand(4, *shape)).shape == (4, 1)


def test_2d_model_uses_the_normalisation_of_its_imagenet_weights():
    from torchvision.models import ResNet18_Weights

    preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
    model = ImageNetResNet2D(pretrained=False)
    assert model.mean.flatten().tolist() == pytest.approx(list(preset.mean))
    assert model.std.flatten().tolist() == pytest.approx(list(preset.std))
    assert {"mean", "std"} <= set(model.state_dict())  # saved with the weights
    assert model.net.fc.out_features == 1


def test_2d_model_resizes_to_input_size_and_does_not_change_its_input():
    model = ImageNetResNet2D(pretrained=False, input_size=24).eval()
    x = torch.rand(2, 3, 10, 10)
    before = x.clone()
    seen = []
    model.net.conv1.register_forward_hook(lambda m, inp, out: seen.append(inp[0].shape))
    with torch.no_grad():
        model(x)
    assert seen == [(2, 3, 24, 24)]
    assert torch.equal(x, before)


def test_check_patch_input_rejects_the_wrong_number_of_channels():
    model = build_patch_model({"architecture": "resnet18_2d_imagenet", "pretrained": False})
    model.train()
    with pytest.raises(ValueError, match="cannot process"):
        check_patch_input(model, (1, 16, 16))
    assert model.training
    with pytest.raises(ValueError, match="cannot process"):
        check_patch_input(build_patch_model({"architecture": "resnet18_3d"}), (3, 16, 16))


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"architecture": "resnet18"}, "must be one of"),
        ({}, "must be one of"),
        ({"architecture": "resnet18_3d", "params": {"num_classes": 3}}, "must not set"),
        ({"architecture": "resnet18_2d_imagenet", "params": {"x": 1}}, "takes no model.params"),
        (
            {"architecture": "resnet18_2d_imagenet", "pretrained": False, "input_size": 0},
            "input_size",
        ),
    ],
)
def test_bad_patch_model_config(cfg, match):
    with pytest.raises(ValueError, match=match):
        build_patch_model(cfg)
