"""Read-only diagnostics that are not part of the evaluation protocol."""

from __future__ import annotations

import numpy as np

from . import evaluate
from .fft import ifft2c


def sense_magnitude(kspace: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """|sum_c conj(S_c) * ifft2c(k_c)|: [S, C, H, W] k-space and maps -> [S, H, W]."""
    return np.abs((np.conj(maps) * ifft2c(kspace)).sum(axis=-3)).astype(np.float32)


def scale_check(path, rep: int = 0, n_ref: int = 2, R: float = 6) -> tuple[list[dict], dict]:
    """Score the fully sampled RSS and SENSE images of ``rep`` against the
    reference (mean RSS of ``n_ref`` other reps) and compare their intensities.

    Both images are divided by the same per-slice scale every method gets
    (``evaluate.undersample`` at ``R``). SSIM, PSNR, NRMSE and the ratios are
    unchanged when both images are scaled by the same factor, so R does not matter.

    Returns (per-slice rows from ``evaluate.score``, one summary dict per subject):
    the RSS/SENSE mean ratio over all head-mask pixels and over the darkest and
    brightest third. Pixels are ranked by the *reference* (independent repetitions),
    so neither image picks its own noisy pixels into a bin. ``maps_cover`` is the
    fraction of head pixels where sum_c |S_c|^2 > 0.5, a check that SENSE is not
    zero inside the head.
    """
    sub = evaluate.load_subject(path, rep=rep, n_ref=n_ref)
    case = dict(evaluate.undersample(sub, R, "equi"), kind="full", R=1)   # rows labelled as fully sampled
    s = case["scale"][:, None, None]
    imgs = {f"full_rss_rep{rep}": sub["t2_rss"][rep] / s,
            f"full_sense_rep{rep}": sense_magnitude(sub["kspace"], sub["maps"]) / s}
    rows = [r for name, img in imgs.items() for r in evaluate.score(img, case, method=name)]

    hm = case["head_mask"]
    ref = case["target"][hm]
    a, b = (img[hm] for img in imgs.values())
    lo, hi = np.quantile(ref, [1 / 3, 2 / 3])
    dark, bright = ref <= lo, ref >= hi
    cover = ((np.abs(sub["maps"]) ** 2).sum(axis=-3) > 0.5)[hm].mean()
    return rows, dict(scan_id=case["scan_id"],
                      ratio_all=float(a.mean() / b.mean()),
                      ratio_dark=float(a[dark].mean() / b[dark].mean()),
                      ratio_bright=float(a[bright].mean() / b[bright].mean()),
                      maps_cover=float(cover))
