"""Lung segmentation with the pretrained ``lungmask`` U-Net.

Source: Hofmanninger J, Prayer F, Pan J, et al. Automatic lung segmentation in routine
imaging is primarily a data diversity problem, not a methodology problem.
Eur Radiol Exp. 2020;4:50. doi:10.1186/s41747-020-00173-2

lungmask downloads its weights to the torch hub cache on first use. They are never
stored in this repository.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import SimpleITK as sitk

Segmenter = Callable[[sitk.Image], np.ndarray]


def make_lung_segmenter(*, model: str = "R231", force_cpu: bool = False) -> Segmenter:
    """Load the lungmask model once and return ``image -> (z, y, x) label array``.

    R231 labels: 0 = background, 1 = right lung, 2 = left lung.
    """
    from lungmask import LMInferer  # heavy import (torch); keep it local

    inferer = LMInferer(modelname=model, force_cpu=force_cpu, tqdm_disable=True)
    return inferer.apply


def segment_lungs(image: sitk.Image, *, model: str = "R231", force_cpu: bool = False) -> np.ndarray:
    """One-off segmentation. For many scans use :func:`make_lung_segmenter` instead."""
    return make_lung_segmenter(model=model, force_cpu=force_cpu)(image)
