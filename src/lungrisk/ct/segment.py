"""Lung segmentation: the pretrained ``lungmask`` U-Net, and a threshold fallback.

lungmask (default): Hofmanninger J, Prayer F, Pan J, et al. Automatic lung segmentation
in routine imaging is primarily a data diversity problem, not a methodology problem.
Eur Radiol Exp. 2020;4:50. doi:10.1186/s41747-020-00173-2. Its weights download to the
torch hub cache on first use; they are never stored in this repository.

Fallback (:func:`threshold_lung_mask`), used when lungmask is unavailable, fails or finds
no lung (``preprocess.lung_mask_fallback: threshold``) or when it is chosen outright
(``preprocess.lung_mask_method: threshold``). It follows the gray-level step of Hu S,
Hoffman EA, Reinhardt JM. Automatic lung segmentation for accurate quantitation of
volumetric X-ray CT images. IEEE Trans Med Imaging. 2001;20(6):490-498.
doi:10.1109/42.929615:

1. a threshold between low-density voxels (air, lung) and body tissue, chosen per scan
   by iterative selection (:func:`intermeans_threshold`; Ridler TW, Calvard S. Picture
   thresholding using an iterative selection method. IEEE Trans Syst Man Cybern.
   1978;8(8):630-632. doi:10.1109/TSMC.1978.4310039), so no fixed HU value is needed;
2. 3D connected components of the low-density voxels; those touching the in-plane
   border of the scan are the air around the body and are dropped;
3. the two largest remaining components are kept (two lungs, or one if they touch);
4. holes inside the mask (vessels, nodules) are filled slice by slice.

It is cruder than lungmask: it keeps the trachea and main bronchi, and if the lungs
touch each other, the second component it keeps can be gas in the bowel or stomach.
The cache sidecar records which method made each mask, so those scans can be reviewed.
Tests in ``tests/test_ct_segment.py``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import SimpleITK as sitk

Segmenter = Callable[[sitk.Image], np.ndarray]
METHODS = ("lungmask", "threshold")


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


def intermeans_threshold(values: np.ndarray, *, max_iter: int = 100) -> float:
    """Iterative selection threshold of HU values (Ridler & Calvard 1978).

    Start at the mean; repeat ``T = (mean below T + mean above T) / 2`` until it moves
    by less than half a histogram bin. Computed on a 1 HU histogram, so it is fast on
    whole scans. ``values`` is not modified.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("No finite values to threshold")
    low = float(v.min())
    if float(v.max()) == low:
        raise ValueError("The image is constant; there is nothing to threshold")
    counts = np.bincount(np.rint(v - low).astype(np.int64)).astype(np.float64)
    levels = low + np.arange(len(counts), dtype=np.float64)
    weighted = counts * levels
    t = float(np.sum(weighted) / np.sum(counts))
    for _ in range(max_iter):
        below = levels <= t
        n_below, n_above = counts[below].sum(), counts[~below].sum()
        if n_below == 0 or n_above == 0:
            raise ValueError("Threshold left one class empty")
        new = 0.5 * (weighted[below].sum() / n_below + weighted[~below].sum() / n_above)
        if abs(new - t) < 0.5:
            return new
        t = new
    return t


def threshold_lung_mask(image: sitk.Image, *, floor_hu: float) -> np.ndarray:
    """Fallback lung mask (see the module docstring): ``(z, y, x)`` uint8, 1 = lung.

    ``floor_hu``: values below it (padding outside the reconstructed field of view,
    often -2000 or -3024) are raised to it before thresholding; pass the HU of air.
    Returns an all-zero mask when nothing qualifies.
    """
    from scipy import ndimage

    hu = np.maximum(sitk.GetArrayFromImage(image).astype(np.float32), np.float32(floor_hu))
    if hu.ndim != 3:
        raise ValueError(f"Expected a 3D image, got {hu.ndim}D")
    low = hu <= intermeans_threshold(hu)
    labels, n = ndimage.label(low)
    if n == 0:
        return np.zeros(hu.shape, dtype=np.uint8)
    border = np.concatenate(
        [
            labels[:, 0, :].ravel(),
            labels[:, -1, :].ravel(),
            labels[:, :, 0].ravel(),
            labels[:, :, -1].ravel(),
        ]
    )
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sizes[0] = 0
    sizes[np.unique(border)] = 0  # air around the body
    keep = [int(lab) for lab in np.argsort(sizes)[::-1][:2] if sizes[lab] > 0]
    mask = np.isin(labels, keep)
    for z in range(mask.shape[0]):
        mask[z] = ndimage.binary_fill_holes(mask[z])
    return mask.astype(np.uint8)
