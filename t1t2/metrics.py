"""Image-quality metrics with fixed settings, computed inside the head mask.

Every method (zero-filled, classical, every network) is scored with these
functions, so all numbers in the report are comparable. Do not change the
settings below without re-scoring every method.

Fixed settings
--------------
* Images are magnitudes. ``pred`` and ``target`` must be in the same units;
  any common per-slice scale is fine, because all three metrics are
  invariant to scaling both images by the same factor.
* Region: ``head_mask`` from the processed file (whole head, scalp included;
  M4Raw has no skull-stripped brain mask).
* ``data_range`` = max of the target inside the mask, **per slice**. Per slice
  (rather than fastMRI's per volume) so a slice gets the same score whether
  it is evaluated alone, in a batch, or with its whole volume.
* NRMSE = ||pred - target||_mask / ||target||_mask
* PSNR  = 20 log10(data_range / RMSE_mask)
* SSIM  = mean of the SSIM map over the mask pixels; the map is computed on
  the full image with a 7x7 uniform window, K1 = 0.01, K2 = 0.03 (the
  fastMRI / scikit-image settings).

Every score in the project goes through ``evaluate.score``, which calls
``volume_metrics``. Images are 2D ``[H, W]`` (or stacks ``[S, H, W]``).
"""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

SSIM_WIN = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
METRICS = ("ssim", "psnr", "nrmse")
HIGHER_IS_BETTER = {"ssim": True, "psnr": True, "nrmse": False}


def data_range(target: np.ndarray, mask: np.ndarray) -> float:
    """Max of the target inside the mask (the PSNR / SSIM dynamic range of this slice)."""
    return float(target[mask].max())


def nrmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """||pred - target|| / ||target|| over the mask pixels."""
    d = (pred - target)[mask]
    return float(np.linalg.norm(d) / np.linalg.norm(target[mask]))


def psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
         drange: float | None = None) -> float:
    """PSNR in dB inside the mask: 20 log10(drange / RMSE); inf if identical."""
    drange = data_range(target, mask) if drange is None else drange
    mse = float(np.mean((pred - target)[mask] ** 2))
    return float("inf") if mse == 0 else float(10 * np.log10(drange ** 2 / mse))


def ssim(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
         drange: float | None = None) -> float:
    """Mean of the SSIM map (computed on the whole image) over the mask pixels."""
    drange = data_range(target, mask) if drange is None else drange
    _, smap = structural_similarity(
        target.astype(np.float64), pred.astype(np.float64), data_range=drange,
        win_size=SSIM_WIN, K1=SSIM_K1, K2=SSIM_K2, gaussian_weights=False, full=True)
    return float(smap[mask].mean())


def slice_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    """SSIM, PSNR, NRMSE of one 2D slice inside ``mask``."""
    pred = np.abs(pred).astype(np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return dict(ssim=np.nan, psnr=np.nan, nrmse=np.nan, mask_frac=0.0)
    dr = data_range(target, mask)
    return dict(ssim=ssim(pred, target, mask, dr), psnr=psnr(pred, target, mask, dr),
                nrmse=nrmse(pred, target, mask), mask_frac=float(mask.mean()))


def volume_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                   slice_ids=None) -> list[dict]:
    """Per-slice metrics of a stack [S, H, W]; one dict per slice.

    ``slice_ids`` labels the rows (default 0..S-1), e.g. when only some slices
    of a subject were loaded.
    """
    slice_ids = range(len(pred)) if slice_ids is None else slice_ids
    return [dict(slice=int(s), **slice_metrics(p, t, m))
            for s, p, t, m in zip(slice_ids, pred, target, mask)]
