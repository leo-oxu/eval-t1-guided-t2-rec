"""The evaluation protocol shared by every method.

A *case* is one subject, one input repetition and one undersampling mask.
Every method (zero-filled, FISTA-TV, MoDL with or without T1, ...) is given
the same case and scored the same way, so the numbers are comparable:

    sub  = load_subject(path, rep=0)            # read once per subject
    case = undersample(sub, R=4, kind="equi")   # cheap: one per mask
    pred = my_method(case)                      # [S, 256, 256] magnitude, normalised units
    rows = score(pred, case, method="my_method")

Used by notebook 03 directly, by the MoDL notebooks through ``t1t2.modl`` and by
notebook 04 through ``t1t2.experiments``. Arrays are ``[slice, coil, FE, PE]``.

Rules built in (see ``t1t2/README.md`` and Sec. 3 of the report):

* input  = one T2 repetition ``rep``, undersampled by ``mask``
* images = SENSE-combined magnitudes |sum_c conj(S_c) ifft2c(k_c)| of each
  repetition, with that repetition's ACS-only maps (``t2_sense`` in the file).
  RSS brightens dark tissue with noise, and every reconstruction here is a
  SENSE combination, so references are SENSE magnitudes too.
* target     = magnitude mean of ``t2_sense`` over ``N_REF`` = 2 other
  repetitions (the first ones; the same noise level in every split)
* target_all = the same over all other repetitions (2 in train / val, 5 in
  test); secondary. Repetitions are not phase-stable, so no complex mean.
* zero-filled baseline = |A^H y|, the SENSE combination of the undersampled data
* full_single_rep = ``t2_sense`` of the input repetition itself (fully
  sampled, one repetition): the noise reference, not a method
* normalisation: each slice is divided by the 99th percentile of its
  zero-filled RSS image, computed from the undersampled input only, so
  nothing from the fully sampled data leaks in. Every image of the case is
  divided by the same number, so ``pred`` and ``target`` share units.
* T1 is shifted with the ACS-only estimate (``aligned="acs"``), the one that
  is realistic at test time, and divided by its own per-slice 99th percentile.
* random masks use a fixed seed per split (``MASK_SEEDS``).
* metrics: ``t1t2.metrics`` (fixed settings, inside ``head_mask``).

Read-only: nothing here writes to the processed files.
"""

from __future__ import annotations

import h5py
import numpy as np

from . import masks as _masks
from .coils import sense_magnitude
from .fft import kspace_to_rss
from .metrics import volume_metrics
from .preprocess import read_subject

NORM_PERCENTILE = 99
MASK_KINDS = ("equi", "rand")
N_REF = 2                                    # repetitions averaged into the main target
MASK_SEEDS = {"val": 999, "test": 1234}      # seeds of the random ('rand') masks per split
REFS = ("target", "target_all")


REQUIRED_KEYS = ("t2_kspace", "pe_acquired", "t2_maps_f16", "t2_rss", "t2_sense", "t1_avg",
                 "t1_rep1", "head_mask", "shift_full", "shift_acs")


def check_subject_file(path, r_values=_masks.R_VALUES) -> list[str]:
    """Why a processed file (from notebook 02) cannot be evaluated; [] if it can.

    Reads only shapes, attributes and ``pe_acquired``, so it is quick even
    on Drive. Checks the keys and shapes ``read_subject`` relies on, that the
    file was made with the same ACS size as the masks here (the coil maps and
    ``shift_acs`` were computed from exactly those lines), that there are at
    least 2 T2 repetitions (input + reference), and that a mask can be built
    at every R.
    """
    try:
        f = h5py.File(path, "r")
    except Exception as e:
        return [f"cannot open: {type(e).__name__}: {e}"]
    problems = []
    with f:
        missing = [k for k in REQUIRED_KEYS if k not in f]
        if missing:
            hint = "; run t1t2.add_t2_sense on this folder" if missing == ["t2_sense"] else ""
            return [f"missing datasets {missing}{hint}"]
        k = f["t2_kspace"]
        if k.ndim != 5:
            return [f"t2_kspace has shape {k.shape}, expected [reps, slices, coils, FE, acquired PE]"]
        n_rep, n_sl, n_coil, n_fe, n_acq = k.shape
        pe = f["pe_acquired"][()]
        n_pe = len(pe)
        expected = {"t2_maps_f16": (n_rep, n_sl, n_coil, n_fe, n_pe, 2), "t2_rss": (n_rep, n_sl, n_fe, n_pe),
                    "t2_sense": (n_rep, n_sl, n_fe, n_pe), "t1_avg": (n_sl, n_fe, n_pe), "t1_rep1": (n_sl, n_fe, n_pe),
                    "head_mask": (n_sl, n_fe, n_pe), "shift_full": (2,), "shift_acs": (n_rep, 2)}
        problems += [f"{key} has shape {f[key].shape}, expected {shape}"
                     for key, shape in expected.items() if f[key].shape != shape]
        if pe.dtype != bool or int(pe.sum()) != n_acq:
            problems.append(f"pe_acquired ({pe.dtype}, {int(pe.sum())} True) does not match {n_acq} stored lines")
        if not k.dtype == np.complex64:
            problems.append(f"t2_kspace dtype {k.dtype}, expected complex64")
        if n_rep < 2:
            problems.append(f"only {n_rep} T2 repetition(s): need an input and a reference")
        n_acs = int(f.attrs.get("n_acs", -1))
        if n_acs != _masks.N_ACS:
            problems.append(f"made with n_acs={n_acs}, masks here use {_masks.N_ACS}")
        if not pe[_masks.acs_mask(n_pe)].all():
            problems.append("ACS lines are not all acquired")
        for R in r_values:
            try:
                _masks.equispaced_mask(pe, R)
            except ValueError as e:
                problems.append(f"R={R}: {e}")
        for key in ("scan_id", "split"):
            if key not in f.attrs:
                problems.append(f"attribute {key!r} missing")
    return problems


def reference(images: np.ndarray, rep: int, n_ref: int | None = N_REF) -> np.ndarray:
    """Reference image [S, H, W]: magnitude mean of ``images`` [R, S, H, W]
    (``t2_sense``) over the repetitions other than ``rep``.

    ``n_ref`` limits how many of the other repetitions are used (first ones
    first): ``N_REF`` = 2 gives the main target, None all of them (the
    secondary ``target_all``: 2 in train / val, 5 in test).
    """
    others = [r for r in range(images.shape[0]) if r != rep]
    if n_ref is not None:
        others = others[:n_ref]
    return images[others].mean(axis=0).astype(np.float32)


def make_mask(pe_acquired: np.ndarray, R: float, kind: str = "equi", seed: int = 0) -> np.ndarray:
    """[256] bool. ``kind`` is 'equi' (main) or 'rand' (second, seeded)."""
    if kind == "equi":
        return _masks.equispaced_mask(pe_acquired, R)
    if kind == "rand":
        return _masks.random_mask(pe_acquired, R, seed=seed)
    raise ValueError(f"mask kind must be one of {MASK_KINDS}, got {kind!r}")


def mask_seed(split: str, kind: str, seed: int | None = None) -> int | None:
    """The random-mask seed to use: ``seed`` if given, else ``MASK_SEEDS[split]``.
    None for equispaced masks, which need no seed."""
    if kind != "rand":
        return None
    if seed is not None:
        return seed
    if split not in MASK_SEEDS:
        raise ValueError(f"no default random-mask seed for split {split!r}; pass seed=")
    return MASK_SEEDS[split]


def _pct(x: np.ndarray, q: float = NORM_PERCENTILE) -> np.ndarray:
    """Per-slice percentile of a stack [S, H, W] -> [S], never zero."""
    p = np.percentile(x.reshape(len(x), -1), q, axis=1).astype(np.float32)
    return np.maximum(p, 1e-12)


def normalise_t1(t1: np.ndarray) -> np.ndarray:
    """T1 stack [S, H, W] divided by its own per-slice 99th percentile (the guide
    the models see). All zeros stays all zeros."""
    return (t1 / _pct(t1)[:, None, None]).astype(np.float32)


def load_subject(path, rep: int = 0, slices=None, aligned: str | None = "acs",
                 n_ref: int | None = N_REF) -> dict:
    """Read one subject once: fully sampled k-space of ``rep``, maps, the
    references ``target`` (``n_ref`` other reps) and ``target_all`` (all other
    reps), T1 and head mask (all in scanner units). See ``preprocess.read_subject``."""
    d = read_subject(path, rep=rep, slices=slices, aligned=aligned)
    d["target"] = reference(d["t2_sense"], rep, n_ref)
    d["target_all"] = reference(d["t2_sense"], rep, None)
    d["rep"] = rep
    d["slice_ids"] = np.arange(len(d["kspace"])) if slices is None else np.asarray(slices)
    d["scan_id"] = str(d["attrs"].get("scan_id", ""))
    d["split"] = str(d["attrs"].get("split", ""))
    return d


def undersample(sub: dict, R: float, kind: str = "equi", seed: int | None = None) -> dict:
    """Build one case from a loaded subject. All images are normalised.

    ``seed`` only matters for random masks; None uses ``MASK_SEEDS[split]``.

    Returns
        kspace           [S, C, H, W] complex64  undersampled k-space / scale
        maps             [S, C, H, W] complex64
        mask             [W] bool
        zf               [S, H, W] float32  |A^H y| / scale (the zero-filled baseline)
        target           [S, H, W] float32  main reference / scale
        target_all       [S, H, W] float32  reference from all other reps / scale
        full_single_rep  [S, H, W] float32  t2_sense of the input rep / scale (noise reference)
        t1               [S, H, W] float32  aligned T1 / its own 99th percentile
        head_mask        [S, H, W] bool
        scale            [S] float32        multiply by it to get scanner units back
        plus scan_id, split, rep, slice_ids, R, kind, seed
    """
    seed = mask_seed(sub["split"], kind, seed)
    mask = make_mask(sub["pe_acquired"], R, kind, seed)
    k_us = sub["kspace"] * mask
    scale = _pct(kspace_to_rss(k_us))            # 99th pct of the zero-filled RSS (input only)
    s3 = scale[:, None, None]
    return dict(kspace=(k_us / scale[:, None, None, None]).astype(np.complex64),
                maps=sub["maps"], mask=mask, zf=sense_magnitude(k_us, sub["maps"]) / s3,
                target=sub["target"] / s3, target_all=sub["target_all"] / s3,
                full_single_rep=sub["t2_sense"][sub["rep"]] / s3,
                t1=normalise_t1(sub["t1"]), head_mask=sub["head_mask"],
                scale=scale, scan_id=sub["scan_id"], split=sub["split"], rep=sub["rep"],
                slice_ids=sub["slice_ids"], R=R, kind=kind, seed=seed)


def score(pred: np.ndarray, case: dict, ref: str = "target", **labels) -> list[dict]:
    """Per-slice metric rows for ``pred`` [S, H, W] (normalised magnitude),
    scored against ``case[ref]`` (``"target"``, or ``"target_all"``).

    Every row carries scan_id, split, rep, mask kind, R, ref and slice, plus
    any ``labels`` (e.g. method="fista_tv", lam=0.01), ready for a DataFrame.
    """
    if ref not in REFS:
        raise ValueError(f"ref must be one of {REFS}, got {ref!r}")
    base = dict(scan_id=case["scan_id"], split=case["split"], rep=case["rep"],
                mask=case["kind"], R=case["R"], ref=ref, **labels)
    return [dict(base, **m) for m in volume_metrics(np.abs(pred), case[ref],
                                                     case["head_mask"], case["slice_ids"])]
