"""Report helpers: the images behind the report's qualitative figures, and the report bundle.

Used by the last two sections of notebook ``04_evaluate`` (final run, ``RUN_TEST = True``):

* :func:`qualitative_cases` re-runs the frozen models on two fixed test slices and
  saves the images behind report Figs. 2, 4, 6 and 7 to
  ``figures/report_qual_<split>/`` (``methods_*`` and ``perturb_*`` ``.npz/.json``).
  The slices are chosen by fixed rules, never by looking at images:
  ``"median"`` is figure (a)'s slice (``experiments.pick_example_slice``) and
  ``"worst"`` is the subject with the lowest SSIM gain at ``R_ex``.
* :func:`export_bundle` copies every metric table, figure and dataset summary, and
  the training history of every run, into one zip (``report_bundle.zip``). The
  scripts in ``report/`` (figures, tables, in-text numbers) read either this zip
  (unzipped) or the project folder itself.

Images are 2D slices ``[FE, PE]`` = ``[256, 256]`` in the normalised units of
``evaluate.undersample``. Nothing here trains or tunes anything.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate
from . import experiments as ex
from .metrics import slice_metrics

# T1 settings shown in report Fig. 6 (MoDL + T1 given a perturbed guide)
PERTURB = [ex.Variant("E1", "aligned_avg"), ex.Variant("E3", "shift_pe", 1.0), ex.Variant("E3", "shift_pe", 2.0),
           ex.Variant("E3", "shift_fe", 2.0), ex.Variant("E3", "rotate", 2.0), ex.Variant("E3", "adjacent", 1.0),
           ex.Variant("E4", "blank"), ex.Variant("E4", "other_subject"), ex.Variant("E5", "single_rep")]


def _save_case(out_dir: Path, name: str, imgs: dict, target, hm, extra: dict, meta: dict) -> dict:
    """Write ``<name>.npz`` (target, head mask, ``imgs`` and ``extra``, all [H, W]) and
    ``<name>.json`` (``meta`` plus SSIM / PSNR / NRMSE of each image in ``imgs``).
    Returns the metrics."""
    mets = {k: slice_metrics(v, target, hm) for k, v in imgs.items()}
    np.savez_compressed(out_dir / f"{name}.npz", target=target, head_mask=hm,
                        **{k: np.asarray(v, np.float32) for k, v in {**imgs, **extra}.items()})
    (out_dir / f"{name}.json").write_text(json.dumps(dict(meta, metrics=mets), indent=1, default=float))
    return mets


def qualitative_cases(eval_paths, models: dict, lam03: dict, slices: pd.DataFrame, gains: pd.DataFrame,
                      pick: dict, out_dir, device, R_values=ex.R_VALUES, R_ex: float = 8) -> Path:
    """Images for the report's qualitative figures (see the module docstring).

    ``models``, ``lam03``, ``slices``, ``gains`` and ``pick`` are the objects that
    notebook ``04_evaluate`` already holds (``ex.load_models``, the FISTA-TV
    settings from notebook 03, ``ex.run_split``, ``ex.gains`` and
    ``ex.pick_example_slice``). Writes to ``out_dir``:

    * ``methods_median_R<R>`` for every R in ``R_values`` and ``methods_worst_R<R_ex>``:
      reference, zero-filled, FISTA-TV, MoDL T2-only, MoDL + T1 and the T1 guide;
    * ``perturb_median_R<R>`` and ``perturb_worst_R<R_ex>``: MoDL T2-only and MoDL + T1
      given each T1 setting of ``PERTURB`` (outputs ``t1_<setting>``, guides ``guide_<setting>``).

    Each normal-T1 image is checked against the cached evaluation: the two SSIM
    values printed on each ``check`` line must be identical. Returns ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(Path(p).stem for p in eval_paths)          # the same wrong-subject pairing as run_split
    donor_of = {ids[i]: ids[j] for i, j in enumerate(ex.derangement(len(ids), ex.PAIR_SEED))}
    path_of = {Path(p).stem: p for p in eval_paths}

    def methods(tag, scan_id, sl, R):
        """Every method on one slice (via ``experiments.example_images``)."""
        key = f"{ex.MASK_KIND}_R{R:g}"
        if key not in lam03["lam"]:
            print(f"no FISTA-TV lambda for {key}: skipping methods_{tag}_R{R:g}")
            return
        exm = ex.example_images(path_of[scan_id], models, lam03, device, R=R, slice_idx=sl)
        im = dict(exm["images"])
        target = im.pop("reference")
        mets = _save_case(out_dir, f"methods_{tag}_R{R:g}", im, target, exm["head_mask"], dict(t1=exm["t1"]),
                          dict(scan_id=scan_id, slice=sl, R=R, lam_fista=lam03["lam"][key]))
        print(f"methods_{tag}_R{R:g}", {k: round(v["ssim"], 4) for k, v in mets.items()})

    def perturbed(tag, scan_id, sl, R):
        """MoDL + T1 on one slice with each guide of ``PERTURB``, built as in ``eval_subject``."""
        sub = evaluate.load_subject(path_of[scan_id], rep=ex.INPUT_REP, aligned=ex.ALIGNED, n_ref=evaluate.N_REF)
        donor = dict(scan_id=donor_of[scan_id], t1=ex.load_t1(path_of[donor_of[scan_id]]))
        case = evaluate.undersample(sub, R, ex.MASK_KIND)
        keep = np.arange(len(case["kspace"])) == sl
        c1 = ex.subset_case(case, keep)
        imgs = {"modl_t2": ex._predict(models[("modl_t2", R)], c1, device, 6)[0][0]}
        guides = {}
        for v in PERTURB:
            t1, valid, _ = ex.guide_for(v, sub, donor)
            if not valid[sl]:
                continue
            name = v.setting if v.size == 0 else f"{v.setting}_{v.size:g}"
            t1n = evaluate.normalise_t1(t1)[keep]               # per-slice normalisation, as in eval_subject
            imgs[f"t1_{name}"] = ex._predict(models[("modl_t1", R)], dict(c1, t1=t1n), device, 6)[0][0]
            guides[f"guide_{name}"] = t1n[0]
        mets = _save_case(out_dir, f"perturb_{tag}_R{R:g}", imgs, c1["target"][0], c1["head_mask"][0], guides,
                          dict(scan_id=scan_id, slice=sl, R=R, donor=donor_of[scan_id]))
        row = slices[(slices.scan_id == scan_id) & (slices.slice == sl) & (slices.R == R) & (slices.ref == "target")
                     & (slices.method == "modl_t1") & (slices.setting == "aligned_avg")]
        print(f"perturb_{tag}_R{R:g} check: SSIM now {mets['t1_aligned_avg']['ssim']:.5f}, "
              f"in the evaluation cache {float(row.ssim.iloc[0]):.5f}")

    # figure (a)'s slice (fixed rule) and the subject with the lowest SSIM gain at R_ex
    gR = gains[(gains.setting == "aligned_avg") & (gains.R == R_ex) & (gains.ref == "target")].sort_values("d_ssim")
    worst = str(gR.iloc[0].scan_id)
    sg = ex.slice_gains(slices, R=R_ex).dropna(subset=["gain"])
    sw = sg[(sg.scan_id == worst) & sg.slice.between(*ex.EXAMPLE_SLICES)]
    w_slice = int(sw.slice.iloc[int(np.argmin(np.abs(sw.gain - sw.gain.median())))])
    print(f"median example: {pick['scan_id']} slice {pick['slice']} | worst subject: {worst} slice {w_slice}")
    for R in R_values:
        methods("median", pick["scan_id"], pick["slice"], R)
        perturbed("median", pick["scan_id"], pick["slice"], R)
    methods("worst", worst, w_slice, R_ex)
    perturbed("worst", worst, w_slice, R_ex)
    return out_dir


def export_bundle(root, out_zip=None, max_mb: float = 40) -> Path:
    """Copy the results the report needs into one zip (reads only; recomputes nothing).

    ``root`` is the project folder (``paths.drive``); the zip goes to ``out_zip``
    (default ``<root>/report_bundle.zip``). Contents:

    * ``metrics/*.csv|json`` smaller than ``max_mb`` (+ each evaluation cache's
      ``fingerprint.json`` as ``metrics/eval_cache_<split>_fingerprint.json``);
    * ``figures/``: every file, plus the ``poster_panels_*`` and ``report_qual_*`` folders;
    * ``meta/``: ``audit_summary.json``, ``alignment.csv``, ``preprocess_log.csv``, ``splits.csv``;
    * ``runs/<run>_history.csv`` + ``runs/runs_summary.csv``: training curve, best epoch,
      learned lambda and parameter count of every run with a ``last.pt`` (no weights).

    Returns the path of the zip.
    """
    import torch

    root = Path(root)
    out_zip = Path(out_zip) if out_zip else root / "report_bundle.zip"
    staging = tempfile.TemporaryDirectory(prefix="report_bundle_")
    tmp = Path(staging.name)
    for sub in ("metrics", "figures", "runs", "meta"):
        (tmp / sub).mkdir(parents=True)

    for p in sorted((root / "metrics").glob("*")):
        if p.is_file() and p.suffix in (".csv", ".json"):
            if p.stat().st_size < max_mb * 1e6:
                shutil.copy2(p, tmp / "metrics" / p.name)
            else:
                print(f"skipped (large): {p.name}")
    for d in sorted((root / "metrics").glob("eval_cache_*")):
        if (d / "fingerprint.json").exists():
            shutil.copy2(d / "fingerprint.json", tmp / "metrics" / f"{d.name}_fingerprint.json")
    for p in sorted((root / "figures").glob("*")):
        if p.is_file():
            shutil.copy2(p, tmp / "figures" / p.name)
        elif p.is_dir() and p.name.startswith(("poster_panels", "report_qual")):
            shutil.copytree(p, tmp / "figures" / p.name)
    for name in ("audit_summary.json", "alignment.csv", "preprocess_log.csv", "splits.csv"):
        if (root / "meta" / name).exists():
            shutil.copy2(root / "meta" / name, tmp / "meta" / name)

    rows = []
    for run in sorted(p for p in (root / "runs").iterdir() if p.is_dir()):
        last, best = run / "last.pt", run / "best.pt"
        if not last.exists():
            continue
        ck = torch.load(last, map_location="cpu", weights_only=False)
        hist = pd.DataFrame(ck["hist"])
        hist.insert(0, "run", run.name)
        hist.to_csv(tmp / "runs" / f"{run.name}_history.csv", index=False)
        b = torch.load(best, map_location="cpu", weights_only=False) if best.exists() else {}
        net = b.get("net", ck["net"])
        rows.append(dict(run=run.name, epochs_done=int(ck["epoch"]) + 1, best_epoch=b.get("epoch"),
                         **{f"best_val_{k}": float(v) for k, v in b.get("val", {}).items()},
                         lam_best=float(torch.exp(net["log_lam"])),
                         n_weights=int(sum(v.numel() for v in net.values())),
                         minutes_total=float(hist["minutes"].sum()) if "minutes" in hist else None,
                         cfg=json.dumps(ck["cfg"])))
    pd.DataFrame(rows).to_csv(tmp / "runs" / "runs_summary.csv", index=False)

    z = shutil.make_archive(str(out_zip.with_suffix("")), "zip", tmp)
    staging.cleanup()
    print(f"{z} ({Path(z).stat().st_size / 1e6:.1f} MB)")
    return Path(z)
