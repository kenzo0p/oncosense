"""Stage 2 networks: MONAI 3D CNNs with one output logit (lung cancer risk).

``model.architecture`` in ``configs/ct.yaml``:

* ``resnet10`` / ``resnet18``: 3D ResNets (Hara et al., CVPR 2018), any input size
* ``densenet121``: 3D DenseNet-121 (Huang et al., CVPR 2017), needs >= 32 voxels per side

All are trained from scratch (no pretrained weights are downloaded).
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
