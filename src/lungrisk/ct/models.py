"""Stage 2 networks, each with one output logit.

Whole-lung volumes (``model.architecture`` in ``configs/ct.yaml``, :func:`build_ct_model`),
trained from scratch:

* ``resnet10`` / ``resnet18``: 3D ResNets (Hara et al., CVPR 2018), any input size
* ``densenet121``: 3D DenseNet-121 (Huang et al., CVPR 2017), needs >= 32 voxels per side

Nodule patches (``configs/stage2_nodules*.yaml``, :func:`build_patch_model`):

* ``resnet18_3d``: MONAI 3D ResNet-18 on the (1, 48, 48, 48) patch, from scratch
* ``resnet18_2d_imagenet``: torchvision ResNet-18 (He et al., CVPR 2016) with ImageNet
  weights (``model.pretrained``; downloaded by torchvision on first use) on the three
  central orthogonal slices as the 3 input channels, normalised with the ImageNet mean
  and std that come with the weights, optionally upsampled to ``model.input_size``.

Tests in ``tests/test_ct_models.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

ARCHITECTURES = ("resnet10", "resnet18", "densenet121")
_RESERVED = {"spatial_dims", "n_input_channels", "num_classes", "in_channels", "out_channels"}


def build_ct_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Create the network named by ``model.architecture`` (``model.params`` passed through)."""
    from monai.networks import nets  # heavy import; keep it local

    arch = model_cfg.get("architecture")
    params = dict(model_cfg.get("params") or {})
    if _RESERVED & params.keys():
        raise ValueError(f"model.params must not set {sorted(_RESERVED & params.keys())}")
    if arch in ("resnet10", "resnet18"):
        return getattr(nets, arch)(spatial_dims=3, n_input_channels=1, num_classes=1, **params)
    if arch == "densenet121":
        return nets.DenseNet121(spatial_dims=3, in_channels=1, out_channels=1, **params)
    raise ValueError(f"model.architecture must be one of {ARCHITECTURES}, got {arch!r}")


def check_input_shape(model: nn.Module, shape: Sequence[int]) -> None:
    """Fail fast (with a clear message) if ``model`` cannot take a (1, 1, *shape) input."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(torch.zeros(1, 1, *[int(s) for s in shape]))
    except RuntimeError as exc:
        raise ValueError(
            f"Model cannot process volumes of shape {tuple(shape)}: {exc}. "
            "Increase preprocess.output_shape or choose another architecture."
        ) from exc
    finally:
        model.train(was_training)
    if tuple(out.shape) != (1, 1):
        raise ValueError(f"Model must output one logit per volume, got shape {tuple(out.shape)}")


# --- nodule patch models --------------------------------------------------------------

PATCH_ARCHITECTURES = {"resnet18_3d": 3, "resnet18_2d_imagenet": 2}  # name -> input dims


def patch_dims(model_cfg: dict[str, Any]) -> int:
    """3 (volume input) or 2 (three-slice input) for ``model.architecture``."""
    arch = model_cfg.get("architecture")
    if arch not in PATCH_ARCHITECTURES:
        raise ValueError(f"model.architecture must be one of {sorted(PATCH_ARCHITECTURES)}")
    return PATCH_ARCHITECTURES[arch]


class ImageNetResNet2D(nn.Module):
    """torchvision ResNet-18 with one output logit, for (B, 3, H, W) inputs in [0, 1]."""

    def __init__(self, *, pretrained: bool = True, input_size: int | None = None) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18  # heavy import; keep it local

        weights = ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=weights if pretrained else None)
        self.net.fc = nn.Linear(self.net.fc.in_features, 1)
        # The normalisation the ImageNet weights were trained with (torchvision's metadata).
        preset = weights.transforms()
        self.register_buffer("mean", torch.tensor(preset.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(preset.std).view(1, 3, 1, 1))
        if input_size is not None and int(input_size) < 1:
            raise ValueError("model.input_size must be a positive number of pixels or null")
        self.input_size = None if input_size is None else int(input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected (B, 3, H, W) input, got {tuple(x.shape)}")
        if self.input_size is not None and tuple(x.shape[-2:]) != (self.input_size,) * 2:
            x = nn.functional.interpolate(
                x, size=(self.input_size,) * 2, mode="bilinear", align_corners=False
            )
        return self.net((x - self.mean) / self.std)


def build_patch_model(model_cfg: dict[str, Any]) -> nn.Module:
    """The nodule patch network named by ``model.architecture``."""
    arch = model_cfg.get("architecture")
    patch_dims(model_cfg)
    params = dict(model_cfg.get("params") or {})
    if arch == "resnet18_3d":
        from monai.networks import nets  # heavy import; keep it local

        if _RESERVED & params.keys():
            raise ValueError(f"model.params must not set {sorted(_RESERVED & params.keys())}")
        return nets.resnet18(spatial_dims=3, n_input_channels=1, num_classes=1, **params)
    if params:
        raise ValueError(f"{arch} takes no model.params; use model.pretrained / input_size")
    return ImageNetResNet2D(
        pretrained=bool(model_cfg.get("pretrained", True)), input_size=model_cfg.get("input_size")
    )


def check_patch_input(model: nn.Module, input_shape: Sequence[int]) -> None:
    """Fail fast unless ``model`` maps a (2, *input_shape) batch to (2, 1) logits."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model(torch.zeros(2, *[int(s) for s in input_shape]))
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"Model cannot process inputs of shape {tuple(input_shape)}: {exc}"
        ) from exc
    finally:
        model.train(was_training)
    if tuple(out.shape) != (2, 1):
        raise ValueError(f"Model must output one logit per patch, got shape {tuple(out.shape)}")
