"""Lung segmentation with the pretrained ``lungmask`` U-Net.

Source: Hofmanninger J, Prayer F, Pan J, et al. Automatic lung segmentation in routine
imaging is primarily a data diversity problem, not a methodology problem.
Eur Radiol Exp. 2020;4:50. doi:10.1186/s41747-020-00173-2

lungmask downloads its weights to the torch hub cache on first use. They are never
stored in this repository.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk


def segment_lungs(image: sitk.Image, *, model: str = "R231", force_cpu: bool = False) -> np.ndarray:
    """Return a (z, y, x) label array: 0 = background, 1 = right lung, 2 = left lung (R231)."""
    from lungmask import LMInferer  # heavy import (torch); keep it local

    inferer = LMInferer(modelname=model, force_cpu=force_cpu)
    return inferer.apply(image)
