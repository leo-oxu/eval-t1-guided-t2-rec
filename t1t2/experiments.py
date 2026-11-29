"""Evaluation of the frozen models (notebook ``04_evaluate``). No training here.

* E1 main table: zero-filled, FISTA-TV (rows from notebook 03), MoDL T2-only,
  MoDL + T1 and the noise reference ``full_single_rep``, at R = 4 and 8.
* E2 paired comparison: MoDL + T1 minus MoDL T2-only, per subject.
* E3 misaligned T1: shifted along FE or PE, rotated, or taken from the adjacent slice.
* E4 wrong or missing T1: blank, or another subject's.
* E5 guide quality: single-repetition T1 given to the model trained on averaged T1.

Every case is built by ``t1t2.evaluate`` (input repetition 0, equispaced
mask, SENSE reference of 2 other repetitions, per-slice normalisation from
the undersampled input, ACS-aligned T1) and every number comes from
``evaluate.score`` inside the head mask. On test both references are scored
(``target`` and ``target_all``).

T1 perturbations are applied to the ACS-aligned T1 in scanner units, before
the per-slice normalisation (``evaluate.normalise_t1``), so a perturbed guide
reaches the model exactly as the normal one does. Only the T1 input changes:
the T2 input, the reference and the head mask are those of the normal case.
The T2-only model never sees T1, so its score on the same slices is the fixed
baseline every T1 setting is compared with (gain = T1 model - T2-only).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from . import evaluate, modl, recon
from .align import apply_shift
from .metrics import HIGHER_IS_BETTER, METRICS, slice_metrics

INPUT_REP = 0
MASK_KIND = "equi"
ALIGNED = "acs"
R_VALUES = (4, 8)
PAIR_SEED = 1234                     # wrong-subject pairing (E4), the same on val and test
SHIFTS_PX = (0, 0.5, 1, 2, 3, 4)
ROTATIONS_DEG = (1, 2, 4)
NEIGHBOURS = (1, -1)                 # T1 of slice s+1, s-1
METHODS = ("zero_filled", "fista_tv", "modl_t2", "modl_t1", "full_single_rep")
METHOD_LABELS = {"zero_filled": "zero-filled |A^H y|", "fista_tv": "FISTA-TV",
                 "modl_t2": "MoDL T2-only", "modl_t1": "MoDL + T1",
                 "full_single_rep": "full_single_rep (fully sampled, 1 rep; noise reference)"}
SETTING_LABELS = {"aligned_avg": "normal: ACS-aligned, averaged T1",
                  "shift_fe": "shift along FE (px)", "shift_pe": "shift along PE (px)",
                  "rotate": "rotation (degrees)", "adjacent": "T1 from slice s + offset",
                  "blank": "blank T1 (all zeros)", "other_subject": "T1 from another subject",
                  "single_rep": "trained on averaged T1, tested with single-rep T1"}
SLICE_COLUMNS = (modl.CSV_COLUMNS[:7] + ["experiment", "setting", "size", "t1_from"]
                 + modl.CSV_COLUMNS[7:])
COLORS = {4: "#2a78d6", 8: "#eb6834", 6: "#1baf7a", 10: "#6250d6"}   # one fixed colour per R


# --------------------------------------------------------------------------
# T1 perturbations (scanner units, [S, H, W]; normalise afterwards)
# --------------------------------------------------------------------------
def shift_t1(t1: np.ndarray, d_fe: float = 0.0, d_pe: float = 0.0) -> np.ndarray:
    """Translate by (d_FE, d_PE) pixels with the Fourier shift of ``align.apply_shift``."""
    if d_fe == 0 and d_pe == 0:
        return np.array(t1, dtype=np.float32)
    return apply_shift(t1, (d_fe, d_pe))


def rotate_t1(t1: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate every slice about the image centre (cubic spline, zero outside);
    positive = counter-clockwise as shown by imshow."""
    if degrees == 0:
        return np.array(t1, dtype=np.float32)
    out = ndimage.rotate(np.asarray(t1, np.float32), degrees, axes=(-1, -2), reshape=False,
                         order=3, mode="constant", cval=0.0)
    return out.astype(np.float32)


def neighbour_t1(t1: np.ndarray, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """T1 of slice s + offset in place of slice s. Returns (stack, valid [S]):
    slices without that neighbour are not valid (zeros) and are skipped."""
    S = len(t1)
    out = np.zeros_like(t1, dtype=np.float32)
    valid = np.zeros(S, bool)
    for s in range(S):
        if 0 <= s + offset < S:
            out[s], valid[s] = t1[s + offset], True
    return out, valid


def derangement(n: int, seed: int = PAIR_SEED) -> np.ndarray:
    """A fixed random permutation of range(n) with no fixed points:
    subject i gets the T1 of subject perm[i] != i."""
    if n < 2:
        raise ValueError("the wrong-subject pairing needs at least 2 subjects")
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not (p == np.arange(n)).any():
            return p


def load_t1(path, rep: int = INPUT_REP) -> np.ndarray:
    """T1 of a subject, ACS-aligned to its own T2 repetition ``rep`` (the same
    array ``evaluate.load_subject(path, rep)["t1"]`` holds), without the k-space."""
    with h5py.File(path, "r") as f:
        return apply_shift(f["t1_avg"][()], f["shift_acs"][rep])


@dataclass(frozen=True)
class Variant:
    """One T1 setting for the T1 model."""
    experiment: str        # E1 (normal guide), E3, E4, E5
    setting: str
    size: float = 0.0      # px (shift), degrees (rotate), slice offset (adjacent); 0 otherwise


def variants() -> list[Variant]:
    v = [Variant("E1", "aligned_avg")]
    v += [Variant("E3", f"shift_{ax}", float(s)) for ax in ("fe", "pe") for s in SHIFTS_PX]
    v += [Variant("E3", "rotate", float(d)) for d in ROTATIONS_DEG]
    v += [Variant("E3", "adjacent", float(o)) for o in NEIGHBOURS]
    v += [Variant("E4", "blank"), Variant("E4", "other_subject"), Variant("E5", "single_rep")]
    return v


def guide_for(v: Variant, sub: dict, donor: dict | None = None):
    """(T1 in scanner units [S, H, W], valid slices [S] bool, scan_id the T1 comes from)."""
    t1, own = sub["t1"], sub["scan_id"]
    S = len(t1)
    every = np.ones(S, bool)
    if v.setting == "aligned_avg":
        return t1, every, own
    if v.setting == "shift_fe":
        return shift_t1(t1, v.size, 0), every, own
    if v.setting == "shift_pe":
        return shift_t1(t1, 0, v.size), every, own
    if v.setting == "rotate":
        return rotate_t1(t1, v.size), every, own
    if v.setting == "adjacent":
        out, valid = neighbour_t1(t1, int(v.size))
        return out, valid, own
    if v.setting == "blank":
        return np.zeros_like(t1), every, "blank"
    if v.setting == "other_subject":
        d = donor["t1"]
        n = min(S, len(d))
        out = np.zeros_like(t1)
        out[:n] = d[:n]
        return out, np.arange(S) < n, donor["scan_id"]
    if v.setting == "single_rep":
        return sub["t1_rep1"], every, own
    raise ValueError(f"unknown setting {v.setting!r}")


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
@dataclass
class Model:
    net: modl.UnrolledNet
    cfg: modl.Cfg
    info: dict


def load_models(run_root, device, R_values=R_VALUES, seed: int = 0) -> dict:
    """The four frozen runs ``<run_root>/{t2_only,t1_assisted}_R<R>_s<seed>/best.pt``,
    keyed by (method, R). Checks that each was trained and validated with the
    protocol used here, and warns if a T2-only / T1 pair differs in anything
    but use_t1."""
    models = {}
    for R in R_values:
        pair = {}
        for use_t1 in (False, True):
            name = modl.Cfg(use_t1=use_t1, R=R, seed=seed).run_name
            ck_path = Path(run_root) / name / "best.pt"
            if not ck_path.exists():
                raise FileNotFoundError(f"{ck_path} not found: train {name} first")
            net, cfg = modl.load_run(ck_path.parent, device)
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            expect = dict(use_t1=use_t1, R=R, val_rep=INPUT_REP, eval_aligned=ALIGNED,
                          mask_kind=MASK_KIND, n_ref=evaluate.N_REF)
            wrong = {k: (getattr(cfg, k), v) for k, v in expect.items() if getattr(cfg, k) != v}
            if wrong:
                raise ValueError(f"{name}: saved settings differ from this protocol (saved, expected): {wrong}")
            st = ck_path.stat()
            info = dict(run=name, method=cfg.method, R=R, best_epoch=int(ck["epoch"]), epochs=cfg.epochs,
                        val_ssim_at_best=float(ck["val"]["ssim"]), lam=net.lam.item(),
                        params=modl.count_params(net), file_bytes=st.st_size, file_mtime=int(st.st_mtime))
            models[(cfg.method, R)] = pair[use_t1] = Model(net, cfg, info)
        a, b = asdict(pair[False].cfg), asdict(pair[True].cfg)
        diff = {k: (a[k], b[k]) for k in a if k not in ("use_t1", "num_workers") and a[k] != b[k]}
        if diff:
            print(f"WARNING: R={R}: the T2-only and T1 runs differ in more than use_t1: {diff}")
    return models


def models_table(models: dict) -> pd.DataFrame:
    return pd.DataFrame([m.info for m in models.values()]).drop(columns=["file_bytes", "file_mtime"])


# --------------------------------------------------------------------------
# inference on one subject
# --------------------------------------------------------------------------
_PER_SLICE = ("kspace", "maps", "zf", "target", "target_all", "full_single_rep", "t1",
              "head_mask", "scale", "slice_ids")


def subset_case(case: dict, keep: np.ndarray) -> dict:
    """The case restricted to the slices where ``keep`` is True."""
    return {k: (v[keep] if k in _PER_SLICE else v) for k, v in case.items()}


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def zero_filled(case: dict, device) -> tuple[np.ndarray, float]:
    """|A^H y| on ``device`` and its time per slice (synchronised, transfers included)."""
    _sync(device)
    t0 = time.perf_counter()
    out = recon.zero_filled_sense(recon.to_torch(case["kspace"], device),
                                  recon.to_torch(case["maps"], device)).cpu().numpy()
    _sync(device)
    return out, (time.perf_counter() - t0) / len(out)


def _predict(m: Model, case: dict, device, bs: int) -> tuple[np.ndarray, float]:
    _sync(device)
    pred, sec = modl.predict(m.net, case, m.cfg, device, bs)   # ends with .cpu(): synchronised
    return pred, sec


def _score(pred, case, refs, **labels) -> list[dict]:
    return [r for ref in refs for r in evaluate.score(pred, case, ref=ref, **labels)]


def eval_subject(path, models: dict, device, refs=("target",), donor: dict | None = None,
                 R_values=R_VALUES, bs: int = 6) -> list[dict]:
    """Per-slice rows for one subject: zero-filled, full_single_rep and MoDL
    T2-only once per R, the T1 model once per T1 setting (``variants``).
    ``donor`` = dict(scan_id, t1) for the wrong-subject setting."""
    sub = evaluate.load_subject(path, rep=INPUT_REP, aligned=ALIGNED, n_ref=evaluate.N_REF)
    rows = []
    for R in R_values:
        case = evaluate.undersample(sub, R, MASK_KIND)
        none = dict(experiment="E1", setting="none", size=0.0, t1_from="none")
        img, sec = zero_filled(case, device)
        rows += _score(img, case, refs, method="zero_filled", **none, lam=0.0, sec_per_slice=sec,
                       n_iter=0, n_inner=0)
        rows += _score(case["full_single_rep"], case, refs, method="full_single_rep", **none, lam=0.0,
                       sec_per_slice=np.nan, n_iter=0, n_inner=0)
        m2 = models[("modl_t2", R)]
        img, sec = _predict(m2, case, device, bs)
        rows += _score(img, case, refs, method="modl_t2", **none, lam=m2.info["lam"], sec_per_slice=sec,
                       n_iter=m2.cfg.K, n_inner=m2.cfg.cg_iters)
        m1 = models[("modl_t1", R)]
        normal = None
        for v in variants():
            t1, keep, src = guide_for(v, sub, donor)
            c = case if keep.all() else subset_case(case, keep)
            if v.setting.startswith("shift") and v.size == 0 and normal is not None:
                img, sec = normal                            # identical input: reuse
            else:
                img, sec = _predict(m1, dict(c, t1=evaluate.normalise_t1(t1[keep])), device, bs)
            if v.setting == "aligned_avg":
                normal = (img, sec)
            rows += _score(img, c, refs, method="modl_t1", experiment=v.experiment, setting=v.setting,
                           size=v.size, t1_from=src, lam=m1.info["lam"], sec_per_slice=sec,
                           n_iter=m1.cfg.K, n_inner=m1.cfg.cg_iters)
    return rows


def _warm_up(path, models: dict, device, R_values, bs: int) -> None:
    """One untimed pass of every model (CUDA kernels, cuDNN set-up), so the
    first timed subject is not slower than the rest."""
    sub = evaluate.load_subject(path, rep=INPUT_REP, slices=[0], aligned=ALIGNED, n_ref=evaluate.N_REF)
    for R in R_values:
        case = evaluate.undersample(sub, R, MASK_KIND)
        zero_filled(case, device)
        for method in ("modl_t2", "modl_t1"):
            _predict(models[(method, R)], case, device, bs)


def run_split(paths, models: dict, device, refs=("target",), cache_dir=None, fingerprint=None,
              R_values=R_VALUES, bs: int = 6, pair_seed: int = PAIR_SEED) -> pd.DataFrame:
    """Every subject of ``paths``: per-slice rows (``SLICE_COLUMNS``).

    With ``cache_dir`` each subject's rows are written to ``<cache_dir>/<scan_id>.csv``
    as soon as it is done, so a rerun after a disconnect skips finished subjects.
    The cache is cleared when anything that changes the numbers differs from
    ``fingerprint.json`` there (models, subjects, settings, plus ``fingerprint``).
    """
    from tqdm.auto import tqdm

    paths = sorted((Path(p) for p in paths), key=lambda p: p.stem)
    ids = [p.stem for p in paths]
    perm = derangement(len(paths), pair_seed)
    pairing = {ids[i]: ids[j] for i, j in enumerate(perm)}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = json.loads(json.dumps(dict(
            fingerprint or {}, subjects=ids, refs=list(refs), R_values=list(R_values), pairing=pairing,
            variants=[asdict(v) for v in variants()],
            models={m.info["run"]: [m.info["best_epoch"], m.info["file_bytes"], m.info["file_mtime"]]
                    for m in models.values()})))
        fp_path = cache_dir / "fingerprint.json"
        if fp_path.exists() and json.loads(fp_path.read_text()) != fp:
            old = sorted(cache_dir.glob("*.csv"))
            print(f"models, subjects or settings changed since the cached results: recomputing "
                  f"({len(old)} cached subjects discarded)")
            for p in old:
                p.unlink()
        fp_path.write_text(json.dumps(fp, indent=1))
    todo = [p for p in paths if cache_dir is None or not (cache_dir / f"{p.stem}.csv").exists()]
    if todo:
        _warm_up(todo[0], models, device, R_values, bs)
    frames = []
    for i, path in enumerate(tqdm(paths, desc="subjects")):
        part = None if cache_dir is None else cache_dir / f"{path.stem}.csv"
        if part is not None and part.exists():
            frames.append(read_rows(part))
            continue
        donor = dict(scan_id=ids[perm[i]], t1=load_t1(paths[perm[i]]))
        df = pd.DataFrame(eval_subject(path, models, device, refs, donor, R_values, bs))
        df = df.reindex(columns=SLICE_COLUMNS)
        if part is not None:
            tmp = part.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, part)                        # never half a file after a disconnect
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def read_rows(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"scan_id": str, "t1_from": str})


# --------------------------------------------------------------------------
# E1: main table
# --------------------------------------------------------------------------
def classical_rows(metrics_dir, split: str, subjects, refs=("target",), R_values=R_VALUES):
    """FISTA-TV rows from notebook 03 (``classical_<split>.csv`` with the λ of
    ``classical_lambda.json``), plus its zero-filled rows for a consistency check.

    Returns (fista rows, zero-filled rows, λ settings dict or None, problems):
    one line per missing file or per (R, ref) with subjects missing."""
    metrics_dir = Path(metrics_dir)
    subjects = sorted(set(subjects))
    lam_path, csv = metrics_dir / "classical_lambda.json", metrics_dir / f"classical_{split}.csv"
    empty = pd.DataFrame(columns=modl.CSV_COLUMNS)
    if not lam_path.exists():
        return empty, empty, None, [f"{lam_path} not found (notebook 03 has not tuned λ)"]
    lam = json.loads(lam_path.read_text())
    if not csv.exists():
        return empty, empty, lam, [f"{csv} not found"]
    df = pd.read_csv(csv, dtype={"scan_id": str})
    if "ref" not in df:
        df["ref"] = "target"
    df = df[(df["mask"] == MASK_KIND) & (df.rep == INPUT_REP) & df.R.isin(R_values)
            & df.scan_id.isin(subjects)]
    tuned = df.apply(lambda r: np.isclose(r.lam, lam["lam"].get(f"{MASK_KIND}_R{r.R:g}", np.nan)), axis=1) \
        if len(df) else pd.Series(dtype=bool)
    fista = df[(df.method == "fista_tv") & tuned] if len(df) else df
    zf = df[df.method == "zero_filled"]
    problems = []
    for R in R_values:
        for ref in refs:
            have = set(fista[(fista.R == R) & (fista.ref == ref)].scan_id)
            missing = [s for s in subjects if s not in have]
            if missing:
                problems.append(f"{csv.name}: FISTA-TV with the tuned λ, R={R}, ref={ref}: "
                                f"{len(missing)} of {len(subjects)} subjects missing (e.g. {missing[:3]})")
    return fista.reindex(columns=modl.CSV_COLUMNS), zf, lam, problems


def fista_instructions(split: str) -> str:
    splits = '["val"]' if split == "val" else '["val", "test"]'
    return f"""How to produce the missing FISTA-TV rows (no retuning):
  1. Open notebooks/03_classical_baselines.ipynb fresh from GitHub, on a GPU runtime (T4).
  2. Settings cell: SMOKE = False and EVAL_SPLITS = {splits}. Change nothing else.
  3. Runtime -> Run all. λ is not retuned: section 4 skips every (subject, mask, R, λ) already in
     metrics/classical_tuning.csv and picks the same λ again; section 5 skips subjects already in
     metrics/classical_<split>.csv{' and scores test against target and target_all' if split == 'test' else ''}.
  4. When it has finished, Run all in this notebook again: finished subjects are read from
     metrics/eval_cache_{split}/, so only the tables and figures are redone."""


def main_rows(slices: pd.DataFrame, fista: pd.DataFrame) -> pd.DataFrame:
    """Per-slice rows of the five methods (normal T1 for the T1 model),
    in the ``classical_<split>.csv`` columns."""
    keep = (slices.experiment == "E1") & slices.setting.isin(["none", "aligned_avg"])
    df = pd.concat([slices[keep].reindex(columns=modl.CSV_COLUMNS), fista.reindex(columns=modl.CSV_COLUMNS)],
                   ignore_index=True)
    order = {m: i for i, m in enumerate(METHODS)}
    return df.sort_values(["ref", "R", "method", "scan_id", "slice"],
                          key=lambda c: c.map(order) if c.name == "method" else c).reset_index(drop=True)


def per_subject(df: pd.DataFrame, keys) -> pd.DataFrame:
    """Slices -> one row per subject (mean of each metric and of sec_per_slice)."""
    cols = list(METRICS) + (["sec_per_slice"] if "sec_per_slice" in df else [])
    return df.groupby(list(keys) + ["scan_id"], dropna=False)[cols].mean().reset_index()


def main_summary(main: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Mean and std over subjects (slices -> subject -> mean) per (ref, R, method),
    with seconds per slice and the number of trained parameters."""
    ps = per_subject(main, ["ref", "R", "method"])
    out = []
    for (ref, R, method), g in ps.groupby(["ref", "R", "method"]):
        row = dict(ref=ref, R=R, method=method, n_subjects=len(g))
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = g[m].mean(), g[m].std()
        row["sec_per_slice"] = g.sec_per_slice.mean()
        row["params"] = (models[(method, R)].info["params"] if (method, R) in models
                         else 0 if method in ("zero_filled", "fista_tv") else np.nan)
        out.append(row)
    order = {m: i for i, m in enumerate(METHODS)}
    return (pd.DataFrame(out).sort_values(["ref", "R", "method"], key=lambda c: c.map(order)
                                          if c.name == "method" else c).reset_index(drop=True))


def pretty(summary: pd.DataFrame) -> pd.DataFrame:
    """The summary as 'mean ± std' strings for display."""
    t = summary[["ref", "R", "method", "n_subjects"]].copy()
    t["method"] = t.method.map(METHOD_LABELS)
    for m, nd in (("ssim", 4), ("psnr", 2), ("nrmse", 4)):
        t[m.upper()] = [f"{a:.{nd}f} ± {b:.{nd}f}" for a, b in zip(summary[f"{m}_mean"], summary[f"{m}_std"])]
    t["ms / slice"] = (1e3 * summary.sec_per_slice).round(1)
    t["params"] = summary.params.map(lambda p: "-" if pd.isna(p) else f"{int(p):,}")
    return t.set_index(["ref", "R", "method"])


def compare_zero_filled(slices: pd.DataFrame, classical_zf: pd.DataFrame) -> pd.DataFrame:
    """Largest per-slice difference between the zero-filled scores here and in
    notebook 03 (same subjects, R, slices, reference). ~0 shows both notebooks
    score the same cases."""
    a = slices[slices.method == "zero_filled"]
    keys = ["scan_id", "R", "ref", "slice"]
    m = a.merge(classical_zf, on=keys, suffixes=("", "_03"))
    return pd.DataFrame([dict(slices_compared=len(m),
                              **{f"max_abs_diff_{k}": float((m[k] - m[f"{k}_03"]).abs().max()) if len(m) else np.nan
                                 for k in METRICS})])


# --------------------------------------------------------------------------
# gains of the T1 model over T2-only (E2 to E5)
# --------------------------------------------------------------------------
def gains(slices: pd.DataFrame) -> pd.DataFrame:
    """Per subject and T1 setting: T1-model score minus T2-only score, averaged
    over the same slices (slices without a valid T1 are left out of both).
    For NRMSE a negative gain means T1 helps."""
    keys = ["ref", "R", "scan_id", "slice"]
    t2 = slices[slices.method == "modl_t2"][keys + list(METRICS)]
    t1 = slices[slices.method == "modl_t1"].merge(t2, on=keys, how="left", suffixes=("", "_t2"))
    for m in METRICS:
        t1[f"d_{m}"] = t1[m] - t1[f"{m}_t2"]
    g = t1.groupby(["ref", "R", "experiment", "setting", "size", "scan_id"]).agg(
        t1_from=("t1_from", "first"), n_slices=("slice", "size"),
        **{f"d_{m}": (f"d_{m}", "mean") for m in METRICS})
    return g.reset_index()


def _improved(d: pd.Series, metric: str) -> int:
    return int((d > 0).sum() if HIGHER_IS_BETTER[metric] else (d < 0).sum())


def summarize_gains(g: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std over subjects of each gain, and how many subjects improved."""
    out = []
    for key, grp in g.groupby(["ref", "R", "experiment", "setting", "size"]):
        row = dict(zip(["ref", "R", "experiment", "setting", "size"], key), n_subjects=len(grp))
        for m in METRICS:
            d = grp[f"d_{m}"]
            row[f"d_{m}_mean"], row[f"d_{m}_std"] = d.mean(), d.std()
            row[f"{m}_improved"] = _improved(d, m)
        out.append(row)
    df = pd.DataFrame(out)
    df.insert(5, "label", df.setting.map(SETTING_LABELS))
    return df


def experiment_rows(g: pd.DataFrame, experiment: str) -> pd.DataFrame:
    """The per-subject gains of one experiment, with the normal-T1 gain alongside."""
    return g[(g.experiment == experiment) | (g.setting == "aligned_avg")].reset_index(drop=True)


def paired_table(slices: pd.DataFrame) -> pd.DataFrame:
    """MoDL + T1 (normal T1) vs MoDL T2-only per R and reference: per-subject
    difference (T1 - T2-only) mean and std, subjects improved out of N, and the
    two-sided Wilcoxon signed-rank p-value."""
    from scipy.stats import wilcoxon

    keys = ["ref", "R"]
    sub = slices[(slices.method == "modl_t2") | (slices.setting == "aligned_avg")]
    ps = per_subject(sub, keys + ["method"])
    out = []
    for (ref, R), grp in ps.groupby(keys):
        w = grp.pivot(index="scan_id", columns="method", values=list(METRICS)).dropna()
        for m in METRICS:
            d = w[(m, "modl_t1")] - w[(m, "modl_t2")]
            p = wilcoxon(d).pvalue if len(d) > 1 and (d != 0).any() else np.nan
            out.append(dict(ref=ref, R=R, metric=m, better="higher" if HIGHER_IS_BETTER[m] else "lower",
                            t2_only_mean=w[(m, "modl_t2")].mean(), t1_mean=w[(m, "modl_t1")].mean(),
                            diff_mean=d.mean(), diff_std=d.std(), n_improved=_improved(d, m),
                            n_subjects=len(d), wilcoxon_p=p))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def _zoom_box(head_mask: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left corner of a size x size box centred on the head."""
    yy, xx = np.nonzero(head_mask)
    cy, cx = int(yy.mean()), int(xx.mean())
    H, W = head_mask.shape
    return (int(np.clip(cy - size // 2, 0, H - size)), int(np.clip(cx - size // 2, 0, W - size)))


def figure_example(path, models: dict, lam: dict, device, R: int = 8, slice_idx: int | None = None,
                   zoom: int = 64):
    """Reference, zero-filled, FISTA-TV, MoDL T2-only and MoDL + T1 on one slice
    (default: the middle one), with error maps on one colour scale and a zoomed
    region. ``lam`` is notebook 03's classical_lambda.json (λ and FISTA settings)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    with h5py.File(path, "r") as f:
        n = f["t2_kspace"].shape[1]
    i = n // 2 if slice_idx is None else slice_idx
    sub = evaluate.load_subject(path, rep=INPUT_REP, slices=[i], aligned=ALIGNED, n_ref=evaluate.N_REF)
    case = evaluate.undersample(sub, R, MASK_KIND)
    tgt, hm = case["target"][0], case["head_mask"][0]
    fista = recon.fista_tv_case(case, lam["lam"][f"{MASK_KIND}_R{R:g}"], device=device, **lam["fista"])[0]
    imgs = [("reference", tgt), (METHOD_LABELS["zero_filled"], case["zf"][0]), ("FISTA-TV", fista)]
    for method in ("modl_t2", "modl_t1"):
        imgs.append((METHOD_LABELS[method], _predict(models[(method, R)], case, device, 6)[0][0]))
    vmax = np.percentile(tgt[hm], 99.5)
    emax = np.percentile(np.abs(case["zf"][0] - tgt)[hm], 99)
    y0, x0 = _zoom_box(hm, zoom)
    fig, ax = plt.subplots(3, 5, figsize=(20, 12.5))
    for j, (name, img) in enumerate(imgs):
        ax[0, j].imshow(img, cmap="gray", vmin=0, vmax=vmax)
        title = name
        if j:
            m = slice_metrics(img, tgt, hm)
            title += f"\nSSIM {m['ssim']:.3f}  PSNR {m['psnr']:.2f}"
            h = ax[1, j].imshow(np.abs(img - tgt) * hm, cmap="magma", vmin=0, vmax=emax)
            ax[1, j].set_title(f"|error|, {name}", fontsize=10)
        ax[0, j].set_title(title, fontsize=10)
        ax[2, j].imshow(img[y0:y0 + zoom, x0:x0 + zoom], cmap="gray", vmin=0, vmax=vmax)
        ax[2, j].set_title(f"zoom: {name.split(' (')[0]}", fontsize=10)
    ax[0, 0].add_patch(Rectangle((x0, y0), zoom, zoom, fill=False, ec="#eda100", lw=1.5))
    ax[1, 0].imshow(case["t1"][0], cmap="gray", vmin=0, vmax=1)
    ax[1, 0].set_title("T1 guide (ACS-aligned, normalised)", fontsize=10)
    for a in ax.ravel():
        a.axis("off")
    fig.colorbar(h, cax=ax[1, -1].inset_axes([1.03, 0, 0.04, 1]), label="|error| (same scale for all)")
    fig.suptitle(f"{case['scan_id']} slice {i}, R = {R}, input repetition {INPUT_REP} (validation)")
    fig.tight_layout()
    return fig


def _style(a, ylabel):
    a.axhline(0, color="#555555", lw=1, zorder=0)
    a.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.set_ylabel(ylabel)


def figure_gain_vs_R(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr")):
    """T1 gain (normal T1) per subject vs R: grey lines join a subject's points,
    the coloured marker is the mean."""
    import matplotlib.pyplot as plt

    d = g[(g.setting == "aligned_avg") & (g.ref == ref)]
    Rs = sorted(d.R.unique())
    fig, ax = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.2))
    for a, m in zip(np.atleast_1d(ax), metrics):
        w = d.pivot(index="scan_id", columns="R", values=f"d_{m}")[Rs]
        x = np.arange(len(Rs))
        for _, r in w.iterrows():
            a.plot(x, r.values, color="#bbbbbb", lw=0.8, marker="o", ms=3, zorder=1)
        for k, R in enumerate(Rs):
            a.plot(k, w[R].mean(), "o", ms=10, color=COLORS.get(R, "k"), mec="white", mew=1.5, zorder=3,
                   label=f"R = {R}: mean {w[R].mean():+.4f}" if m != "psnr" else f"R = {R}: mean {w[R].mean():+.2f} dB")
        a.set_xticks(x, [f"R = {R}" for R in Rs])
        _style(a, f"{m.upper()} gain (T1 - T2-only)" + (" [dB]" if m == "psnr" else ""))
        a.legend(frameon=False, fontsize=9)
        a.set_title(f"{m.upper()}: one grey line per subject")
    fig.tight_layout()
    return fig


def figure_gain_vs_shift(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr")):
    """T1 gain vs T1 shift: FE solid / circles, PE dashed / squares; one colour per R;
    error bars = std over subjects."""
    import matplotlib.pyplot as plt

    d = g[g.setting.isin(["shift_fe", "shift_pe"]) & (g.ref == ref)]
    fig, ax = plt.subplots(1, len(metrics), figsize=(5.8 * len(metrics), 4.2))
    for a, m in zip(np.atleast_1d(ax), metrics):
        for R in sorted(d.R.unique()):
            for setting, ls, mk, dx in (("shift_fe", "-", "o", -0.04), ("shift_pe", "--", "s", 0.04)):
                s = d[(d.R == R) & (d.setting == setting)].groupby("size")[f"d_{m}"].agg(["mean", "std"])
                a.errorbar(s.index + dx, s["mean"], yerr=s["std"], color=COLORS.get(R, "k"), ls=ls, marker=mk,
                           ms=6, lw=2, capsize=2, label=f"R = {R}, {setting[-2:].upper()}")
        a.set_xlabel("shift of T1 (pixels)")
        a.set_xticks(SHIFTS_PX)
        _style(a, f"{m.upper()} gain (T1 - T2-only)" + (" [dB]" if m == "psnr" else ""))
        a.legend(frameon=False, fontsize=9)
        a.set_title(f"{m.upper()}: below 0 = T1 now hurts")
    fig.tight_layout()
    return fig


E4E5_BARS = (("aligned_avg", "normal\n(aligned, averaged T1)"), ("blank", "blank T1"),
             ("other_subject", "other subject's T1"), ("single_rep", "single-rep T1\n(trained on averaged)"))


def figure_e4_e5(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr")):
    """Mean T1 gain (± std over subjects) for the normal T1 next to E4 and E5."""
    import matplotlib.pyplot as plt

    d = g[g.ref == ref]
    Rs = sorted(d.R.unique())
    fig, ax = plt.subplots(1, len(metrics), figsize=(6.2 * len(metrics), 4.4))
    width = 0.8 / len(Rs)
    for a, m in zip(np.atleast_1d(ax), metrics):
        for k, R in enumerate(Rs):
            s = [d[(d.R == R) & (d.setting == st)][f"d_{m}"] for st, _ in E4E5_BARS]
            x = np.arange(len(E4E5_BARS)) + (k - (len(Rs) - 1) / 2) * width
            a.bar(x, [v.mean() for v in s], width * 0.92, yerr=[v.std() for v in s], color=COLORS.get(R, "k"),
                  capsize=3, label=f"R = {R}", zorder=2, error_kw=dict(lw=1, ecolor="#333333"))
        a.set_xticks(np.arange(len(E4E5_BARS)), [lab for _, lab in E4E5_BARS], fontsize=9)
        _style(a, f"{m.upper()} gain (T1 - T2-only)" + (" [dB]" if m == "psnr" else ""))
        a.legend(frameon=False, fontsize=9)
        a.set_title(f"{m.upper()}: E4 and E5 next to the normal T1")
    fig.tight_layout()
    return fig
