"""Read-only diagnostics that are not part of the evaluation protocol.

Used by notebook 03 (``fista_convergence``: is FISTA-TV converged at every R?)
and notebook 03b (``scale_check``, ``phase_check``: why references are
magnitude means of SENSE images). Nothing here writes files.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import evaluate
from .coils import coil_combine, sense_magnitude  # noqa: F401  (sense_magnitude kept here for notebook 03b)
from .fft import ifft2c
from .preprocess import read_subject


def scale_check(path, rep: int = 0, n_ref: int = 2, R: float = 6) -> tuple[list[dict], dict]:
    """Score the fully sampled RSS and SENSE images of ``rep`` against the
    reference of ``n_ref`` other reps and compare their intensities. (Before
    code version 0.2 the reference was an RSS mean, which is what notebook 03b
    section 3 reported; it is now the SENSE-magnitude mean.)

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


def sense_image(kspace: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """Complex SENSE image sum_c conj(S_c) * ifft2c(k_c): [S, C, H, W] -> [S, H, W]."""
    return coil_combine(ifft2c(kspace), maps)


def phase_check(path, reps=(0, 1, 2)) -> dict:
    """Are the repetitions phase-stable enough to average as complex images?

    Each rep's fully sampled k-space is combined with that rep's own maps, i.e.
    exactly the images a SENSE reference would average. Inside head_mask,
    pooled over all slices of the subject; the brightest third is ranked by
    mean_r |x_r|:

    dphase_deg_<i><j>         : median |angle(x_i * conj(x_j))| in degrees, all head pixels.
    dphase_deg_<i><j>_bright  : the same, brightest third only (less affected by noise).
    coherence_bright          : brightest third, mean |mean_r x_r| / mean(mean_r |x_r|).
                                ~1 = phase-stable; < 0.98 = complex averaging cancels signal.
    map0_maxphase_deg         : largest |angle(S_0)| in the head over all reps. SigPy's
                                EspiritCalib makes coil 0's map real and positive, so every
                                rep shares coil 0's phase reference; ~0 confirms the stored
                                maps follow that convention (otherwise dphase is meaningless).
    """
    xs, map0 = [], []
    for r in reps:
        d = read_subject(path, rep=r, aligned=None)            # T1 is not used: skip the shift
        xs.append(sense_image(d["kspace"], d["maps"]))
        map0.append(d["maps"][:, 0])
    hm = d["head_mask"]
    x = np.stack(xs)[:, hm]                                    # [n_reps, head pixels] complex
    mag = np.abs(x).mean(axis=0)
    bright = mag >= np.quantile(mag, 2 / 3)
    out = dict(scan_id=str(d["attrs"].get("scan_id", "")))
    for i, j in itertools.combinations(range(len(reps)), 2):
        dphi = np.abs(np.angle(x[i] * np.conj(x[j])))
        key = f"dphase_deg_{reps[i]}{reps[j]}"
        out[key] = float(np.degrees(np.median(dphi)))
        out[f"{key}_bright"] = float(np.degrees(np.median(dphi[bright])))
    out["coherence_bright"] = float(np.abs(x[:, bright].mean(axis=0)).mean() / mag[bright].mean())
    out["map0_maxphase_deg"] = float(np.degrees(np.abs(np.angle(np.stack(map0)[:, hm])).max()))
    return out


def fista_convergence(case: dict, lam: float, n_iter: int, n_inner: int, sl=slice(None),
                      device="cpu") -> dict:
    """How settled FISTA-TV is after ``n_iter`` iterations, for one case and lam.

    Runs 2 * n_iter iterations on the slices ``sl`` of ``case`` (from
    ``evaluate.undersample``) and compares iteration n_iter with 2 * n_iter:

    gap_at_n_iter : objective(n_iter) / objective(2 n_iter) - 1, objective
                    summed over the slices (MFISTA is monotone, so >= 0)
    ssim_change   : mean SSIM over the slices (against ``case["target"]``,
                    inside the head mask) at 2 n_iter minus at n_iter
    """
    import torch

    from . import recon
    from .metrics import slice_metrics

    y, maps = (recon.to_torch(case[k][sl], device) for k in ("kspace", "maps"))
    mask = recon.to_torch(case["mask"], device)
    op = recon.SenseOp(maps, mask)
    obj, mags = [], {}

    def track(k, x):                     # FISTA callback: objective every step, |x| at n and 2n
        obj.append(float(recon.objective(op, x, y, lam)))
        if k + 1 in (n_iter, 2 * n_iter):
            mags[k + 1] = x.abs().cpu().numpy()

    with torch.no_grad():
        recon.fista_tv(y, maps, mask, lam, n_iter=2 * n_iter, n_inner=n_inner, callback=track)
    target, hm = case["target"][sl], case["head_mask"][sl]
    ssim = {k: float(np.mean([slice_metrics(m, t, h)["ssim"] for m, t, h in zip(v, target, hm)]))
            for k, v in mags.items()}
    return dict(R=case["R"], lam=lam, n_iter=n_iter, gap_at_n_iter=obj[n_iter - 1] / obj[-1] - 1,
                ssim_at_n_iter=ssim[n_iter], ssim_at_2n_iter=ssim[2 * n_iter],
                ssim_change=ssim[2 * n_iter] - ssim[n_iter])
