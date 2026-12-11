"""Evaluation of the frozen models (notebook ``04_evaluate``). No training here.

* E1 main table: zero-filled, FISTA-TV (rows from notebook 03), MoDL T2-only,
  MoDL + T1 and the noise reference ``full_single_rep``, at R = 4, 8 and 12.
* E2 paired comparison: MoDL + T1 minus MoDL T2-only, per subject.
* E3 misaligned T1: shifted along FE or PE, rotated, or taken from the adjacent slice.
* E4 wrong or missing T1: blank, or another subject's.
* E5 guide quality: single-repetition T1 given to the model trained on averaged T1.
* Alignment diagnostic (validation only): T1 gain vs the difference between the
  test-time (ACS) and the training-time (fully sampled) T1 -> T2 shift.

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

The report figures and the report bundle are made from these results by
``t1t2.report`` and the scripts in ``report/``.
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
R_VALUES = (4, 8, 12)                # the final runs; enters the cache fingerprint (run_split)
PAIR_SEED = 1234                     # wrong-subject pairing (E4), the same on val and test
SHIFTS_PX = (0, 0.5, 1, 2, 3, 4)
NEG_SHIFTS_PX = (-0.5, -1, -2)       # appended after the settings above, so caches made before them stay valid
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
COLORS = {4: "#2a78d6", 8: "#eb6834", 12: "#1baf7a", 6: "#6250d6", 10: "#8a8a8a"}   # one fixed colour per R
FLAG_COLOR = "#c8265e"               # subjects whose T1 gain is <= 0
EXAMPLE_SLICES = (6, 12)             # figure (a) picks its slice among these (inclusive, 0-based)
N_BOOT, BOOT_SEED = 2000, 1234       # bootstrap 95% CI of a mean over subjects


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
    """Every T1 setting given to the T1 model, in a fixed order. New settings are
    only ever appended (the order and values enter the evaluation cache)."""
    v = [Variant("E1", "aligned_avg")]
    v += [Variant("E3", f"shift_{ax}", float(s)) for ax in ("fe", "pe") for s in SHIFTS_PX]
    v += [Variant("E3", "rotate", float(d)) for d in ROTATIONS_DEG]
    v += [Variant("E3", "adjacent", float(o)) for o in NEIGHBOURS]
    v += [Variant("E4", "blank"), Variant("E4", "other_subject"), Variant("E5", "single_rep")]
    v += [Variant("E3", f"shift_{ax}", float(s)) for ax in ("fe", "pe") for s in NEG_SHIFTS_PX]
    return v


def variant_key(experiment, setting, size) -> tuple:
    """How a T1 setting is identified in the per-slice rows."""
    return (str(experiment), str(setting), round(float(size), 6))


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
    """A frozen run: the network, its saved ``modl.Cfg`` and a summary (``info``)."""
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
    """One row per loaded run: name, method, R, best epoch, learned lambda, parameters."""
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
                 R_values=R_VALUES, bs: int = 6, settings: list | None = None, base: bool = True) -> list[dict]:
    """Per-slice rows for one subject: zero-filled, full_single_rep and MoDL
    T2-only once per R (``base``), the T1 model once per T1 setting
    (``settings``, default ``variants()``). ``donor`` = dict(scan_id, t1) for
    the wrong-subject setting. ``base=False`` with a few ``settings`` adds
    new settings to a subject already in the cache."""
    sub = evaluate.load_subject(path, rep=INPUT_REP, aligned=ALIGNED, n_ref=evaluate.N_REF)
    rows = []
    for R in R_values:
        case = evaluate.undersample(sub, R, MASK_KIND)
        if base:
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
        for v in (variants() if settings is None else settings):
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


_NOT_COMPARED = ("commit", "variants")    # changing these keeps the cache (see run_split)


def run_split(paths, models: dict, device, refs=("target",), cache_dir=None, fingerprint=None,
              R_values=R_VALUES, bs: int = 6, pair_seed: int = PAIR_SEED) -> pd.DataFrame:
    """Every subject of ``paths``: per-slice rows (``SLICE_COLUMNS``).

    With ``cache_dir`` each subject's rows are written to ``<cache_dir>/<scan_id>.csv``
    as soon as it is done, so a rerun after a disconnect skips finished subjects.

    The cache is cleared when anything that changes the existing numbers differs
    from ``fingerprint.json`` there: the models, subjects, references, R values,
    the wrong-subject pairing, or a key of ``fingerprint`` other than
    ``commit``. A new code version or new T1 settings keep it: a cached subject
    that lacks some of the current ``variants()`` gets only those computed and
    appended (its existing rows are left exactly as they are).
    """
    from tqdm.auto import tqdm

    paths = sorted((Path(p) for p in paths), key=lambda p: p.stem)
    ids = [p.stem for p in paths]
    perm = derangement(len(paths), pair_seed)
    pairing = {ids[i]: ids[j] for i, j in enumerate(perm)}
    current = variants()
    keys = {variant_key(v.experiment, v.setting, v.size) for v in current}
    cached = {}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        fp = json.loads(json.dumps(dict(
            fingerprint or {}, subjects=ids, refs=list(refs), R_values=list(R_values), pairing=pairing,
            variants=[asdict(v) for v in current],
            models={m.info["run"]: [m.info["best_epoch"], m.info["file_bytes"], m.info["file_mtime"]]
                    for m in models.values()})))
        fp_path = cache_dir / "fingerprint.json"
        if fp_path.exists():
            old_fp = json.loads(fp_path.read_text())
            core = lambda d: {k: v for k, v in d.items() if k not in _NOT_COMPARED}
            if core(old_fp) != core(fp):
                changed = sorted(k for k in set(core(old_fp)) | set(core(fp)) if old_fp.get(k) != fp.get(k))
                old = sorted(cache_dir.glob("*.csv"))
                print(f"models, subjects or settings changed since the cached results ({', '.join(changed)}): "
                      f"recomputing ({len(old)} cached subjects discarded)")
                for p in old:
                    p.unlink()
        fp_path.write_text(json.dumps(fp, indent=1))
        for p in paths:
            part = cache_dir / f"{p.stem}.csv"
            if part.exists():
                df = read_rows(part)
                t1 = df.method == "modl_t1"
                have = set(zip(df.experiment[t1], df.setting[t1], df["size"][t1].round(6)))
                cached[p.stem] = (df, [v for v in current if variant_key(v.experiment, v.setting, v.size)
                                       not in have])
    n_add = sum(bool(miss) for _, miss in cached.values())
    if n_add:
        n_new = len({v for _, miss in cached.values() for v in miss})
        print(f"{n_add} cached subjects lack {n_new} new T1 setting(s): computing only those")
    if len(cached) < len(paths) or n_add:
        first = next(p for p in paths if p.stem not in cached or cached[p.stem][1])
        _warm_up(first, models, device, R_values, bs)
    frames = []
    for i, path in enumerate(tqdm(paths, desc="subjects")):
        old, missing = cached.get(path.stem, (None, current))
        if old is not None and not missing:
            frames.append(_current_rows(old, keys))
            continue
        donor = None
        if any(v.setting == "other_subject" for v in missing):
            donor = dict(scan_id=ids[perm[i]], t1=load_t1(paths[perm[i]]))
        new = pd.DataFrame(eval_subject(path, models, device, refs, donor, R_values, bs, settings=missing,
                                        base=old is None)).reindex(columns=SLICE_COLUMNS)
        df = new if old is None else pd.concat([old.reindex(columns=SLICE_COLUMNS), new], ignore_index=True)
        if cache_dir is not None:
            part = cache_dir / f"{path.stem}.csv"
            tmp = part.with_suffix(".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, part)                        # never half a file after a disconnect
        frames.append(_current_rows(df, keys))
    return pd.concat(frames, ignore_index=True)


def _current_rows(df: pd.DataFrame, keys: set) -> pd.DataFrame:
    """Drop T1-model rows of settings no longer in ``variants()``."""
    t1 = df.method == "modl_t1"
    k = [variant_key(*r) for r in zip(df.experiment, df.setting, df["size"])]
    return df[~t1 | np.array([x in keys for x in k], bool)].reset_index(drop=True)


def read_cache(cache_dir) -> pd.DataFrame:
    """All per-subject rows saved by ``run_split`` in ``cache_dir`` (empty if none)."""
    files = sorted(Path(cache_dir).glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=SLICE_COLUMNS)
    return pd.concat([read_rows(p) for p in files], ignore_index=True)


def read_rows(path) -> pd.DataFrame:
    """One cached subject's per-slice rows (scan IDs kept as strings)."""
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
    """What to run in notebook 03 when FISTA-TV rows for ``split`` are missing."""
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
# statistics for the figures
# --------------------------------------------------------------------------
def bootstrap_ci(x, n_boot: int = N_BOOT, seed: int = BOOT_SEED, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean of ``x`` (one value
    per subject): ``n_boot`` resamples of the subjects with replacement, fixed seed."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(means, [a, 100 - a])
    return float(lo), float(hi)


def _mean_ci(x) -> tuple[float, float, float]:
    """(mean, lower, upper) with the bootstrap 95% CI."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = bootstrap_ci(x)
    return float(np.nanmean(x)) if len(x) else np.nan, lo, hi


def slice_gains(slices: pd.DataFrame, R: float = 8, ref: str = "target", metric: str = "ssim") -> pd.DataFrame:
    """Per slice: normal-T1 model score minus T2-only score (columns scan_id, slice, gain)."""
    keys = ["scan_id", "slice"]
    sel = (slices.R == R) & (slices.ref == ref)
    t2 = slices[sel & (slices.method == "modl_t2")][keys + [metric]]
    t1 = slices[sel & (slices.method == "modl_t1") & (slices.setting == "aligned_avg")][keys + [metric]]
    m = t1.merge(t2, on=keys, suffixes=("_t1", "_t2"))
    m["gain"] = m[f"{metric}_t1"] - m[f"{metric}_t2"]
    return m[keys + ["gain"]].sort_values(keys).reset_index(drop=True)


def pick_example_slice(slices: pd.DataFrame, R: float = 8, ref: str = "target",
                       slice_range: tuple[int, int] = EXAMPLE_SLICES) -> dict:
    """The fixed rule for figure (a): among slices ``slice_range`` (inclusive) of
    every subject, the slice whose R = 8 SSIM gain (T1 - T2-only) is closest to
    the median gain of those slices. Ties: lowest scan_id, then lowest slice.
    Slices without a score (empty head mask) are not candidates. If no subject has
    such slices (tiny test data), every slice is a candidate."""
    g = slice_gains(slices, R, ref, "ssim").dropna(subset=["gain"])      # slices without a score
    lo, hi = slice_range
    cand = g[(g.slice >= lo) & (g.slice <= hi)]
    rule = f"slices {lo}-{hi}"
    if cand.empty:
        cand, rule = g, "all slices (none in the range)"
    med = float(np.median(cand.gain))
    cand = cand.assign(dist=(cand.gain - med).abs()).sort_values(["dist", "scan_id", "slice"], kind="mergesort")
    best = cand.iloc[0]
    n_sub = cand.scan_id.nunique()
    split = str(slices.split.iloc[0]) if "split" in slices and len(slices) else ""
    text = (f"slice rule: among {rule} of all {n_sub} {split} subjects, the slice whose R = {R:g} SSIM gain "
            f"(T1 - T2-only) is closest to their median ({med:+.4f})")
    return dict(scan_id=str(best.scan_id), slice=int(best.slice), gain=float(best.gain), median=med,
                n_candidates=len(cand), rule=text)


# --------------------------------------------------------------------------
# alignment diagnostic (validation only)
# --------------------------------------------------------------------------
def alignment_table(paths, g: pd.DataFrame, R: float = 8, ref: str = "target") -> pd.DataFrame:
    """Per validation subject: the T1 -> T2 shift estimated at test time from the
    input repetition's ACS (``shift_acs``, the one applied in evaluation) and at
    training time from the fully sampled T2 (``shift_full``), FE and PE in px, their
    difference (ACS - full), and the subject's normal-T1 SSIM gain at R.
    Refuses files that are not from the validation split."""
    d = g[(g.setting == "aligned_avg") & (g.R == R) & (g.ref == ref)].set_index("scan_id")
    rows = []
    for p in sorted(Path(x) for x in paths):
        with h5py.File(p, "r") as f:
            split = str(f.attrs.get("split", ""))
            if split != "val":
                raise ValueError(f"{p.name} is from split {split!r}: the alignment diagnostic is validation only")
            acs, full = f["shift_acs"][INPUT_REP].astype(float), f["shift_full"][()].astype(float)
        if p.stem not in d.index:
            continue
        row = dict(scan_id=p.stem)
        for k, ax in enumerate(("fe", "pe")):
            row[f"shift_acs_{ax}"], row[f"shift_full_{ax}"] = acs[k], full[k]
            row[f"diff_{ax}"] = acs[k] - full[k]
            row[f"abs_diff_{ax}"] = abs(acs[k] - full[k])
        row[f"ssim_gain_R{R:g}"] = float(d.loc[p.stem, "d_ssim"])
        row[f"psnr_gain_R{R:g}"] = float(d.loc[p.stem, "d_psnr"])
        row["gain_le_0"] = row[f"ssim_gain_R{R:g}"] <= 0
        rows.append(row)
    return pd.DataFrame(rows)


def alignment_correlation(tab: pd.DataFrame, R: float = 8) -> pd.DataFrame:
    """Spearman correlation of the SSIM gain with |shift_acs - shift_full|, per axis."""
    from scipy.stats import spearmanr

    out = []
    for ax in ("fe", "pe"):
        x, y = tab[f"abs_diff_{ax}"], tab[f"ssim_gain_R{R:g}"]
        rho, p = (spearmanr(x, y) if len(tab) > 2 and x.nunique() > 1 and y.nunique() > 1
                  else (np.nan, np.nan))
        out.append(dict(axis=ax.upper(), n_subjects=len(tab), spearman_rho=float(rho), p_value=float(p)))
    return pd.DataFrame(out)


def figure_alignment(tab: pd.DataFrame, R: float = 8):
    """Per-subject R = 8 SSIM gain vs |shift_acs - shift_full|, one panel per axis."""
    import matplotlib.pyplot as plt

    corr = alignment_correlation(tab, R).set_index("axis")
    y = tab[f"ssim_gain_R{R:g}"]
    flag = tab.gain_le_0.to_numpy(bool)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for a, axn in zip(ax, ("fe", "pe")):
        x = tab[f"abs_diff_{axn}"]
        if (~flag).any():
            a.scatter(x[~flag], y[~flag], s=36, color=COLORS[8], ec="white", lw=0.8, zorder=3, label="gain > 0")
        if flag.any():
            a.scatter(x[flag], y[flag], s=44, color=FLAG_COLOR, ec="white", lw=0.8, zorder=3, label="gain <= 0")
        for xi, yi, sid in zip(x[flag], y[flag], tab.scan_id[flag]):
            a.annotate(sid, (xi, yi), xytext=(4, -10), textcoords="offset points", fontsize=7, color="#333333")
        c = corr.loc[axn.upper()]
        a.set_title(f"{axn.upper()}: Spearman rho = {c.spearman_rho:+.2f} (p = {c.p_value:.2g}, n = {int(c.n_subjects)})",
                    fontsize=10)
        a.set_xlabel(f"|shift_acs - shift_full| along {axn.upper()} (px)")
        _style(a, f"SSIM gain at R = {R:g} (T1 - T2-only)" if axn == "fe" else "")
        a.legend(frameon=False, fontsize=8)
    fig.suptitle("Validation: T1 gain vs the error of the test-time (ACS) alignment, one point per subject")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def save_figure(fig, stem, dpi: int = 150) -> list[Path]:
    """Save ``fig`` as <stem>.png and <stem>.pdf."""
    stem = Path(stem)
    out = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for p in out:
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
    return out


def _zoom_box(head_mask: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left corner of a size x size box centred on the head."""
    yy, xx = np.nonzero(head_mask)
    cy, cx = int(yy.mean()), int(xx.mean())
    H, W = head_mask.shape
    return (int(np.clip(cy - size // 2, 0, H - size)), int(np.clip(cx - size // 2, 0, W - size)))


def example_images(path, models: dict, lam: dict, device, R: int = 8, slice_idx: int | None = None) -> dict:
    """Every image of figure (a) for one slice (default: the middle one):
    reference, zero-filled, FISTA-TV (``lam`` = notebook 03's classical_lambda.json),
    MoDL T2-only and MoDL + T1, plus the T1 guide and head mask."""
    with h5py.File(path, "r") as f:
        n = f["t2_kspace"].shape[1]
    i = n // 2 if slice_idx is None else int(slice_idx)
    sub = evaluate.load_subject(path, rep=INPUT_REP, slices=[i], aligned=ALIGNED, n_ref=evaluate.N_REF)
    case = evaluate.undersample(sub, R, MASK_KIND)
    fista = recon.fista_tv_case(case, lam["lam"][f"{MASK_KIND}_R{R:g}"], device=device, **lam["fista"])[0]
    imgs = {"reference": case["target"][0], "zero_filled": case["zf"][0], "fista_tv": fista}
    for method in ("modl_t2", "modl_t1"):
        imgs[method] = _predict(models[(method, R)], case, device, 6)[0][0]
    return dict(images=imgs, t1=case["t1"][0], head_mask=case["head_mask"][0], scan_id=case["scan_id"],
                split=case["split"], slice=i, R=R)


ERROR_METHODS = ("zero_filled", "fista_tv", "modl_t2", "modl_t1")


def _example_scales(exm: dict, zoom: int) -> dict:
    """The display scales of figure (a), shared with ``save_poster_panels``: grey
    window 0..vmax (99.5th percentile of the reference in the head), one |error|
    scale 0..emax (99th percentile of the zero-filled error), the error
    difference |err T2-only| - |err T1| (head mask) clipped at +-dmax, and the
    zoom box."""
    im, hm = exm["images"], exm["head_mask"]
    tgt = im["reference"]
    vmax = np.percentile(tgt[hm], 99.5)
    emax = np.percentile(np.abs(im["zero_filled"] - tgt)[hm], 99)
    diff = (np.abs(im["modl_t2"] - tgt) - np.abs(im["modl_t1"] - tgt)) * hm
    dmax = max(float(np.percentile(np.abs(diff[hm]), 99)), 1e-6)
    y0, x0 = _zoom_box(hm, zoom)
    return dict(vmax=vmax, emax=emax, diff=diff, dmax=dmax, box=(y0, x0),
                zs=(slice(y0, y0 + zoom), slice(x0, x0 + zoom)))


def save_poster_panels(exm: dict, out_dir, pick: dict | None = None, zoom: int = 64, scale: int = 1) -> Path:
    """Every panel of figure (a) as its own image, at the pixel size of the data
    (``scale`` > 1 repeats each pixel, nearest neighbour), with no axes or titles,
    on exactly the scales of figure (a). Writes to ``out_dir``:

    * ``<name>.png`` and ``<name>_zoom.png`` for reference, zero_filled, fista_tv,
      modl_t2, modl_t1, t1 (the guide), err_<method> for the 4 methods (one shared
      vmax) and err_diff (|err T2-only| - |err T1|, RdBu, blue = T1 better);
    * ``reference_box.png``: the reference with the zoom box drawn in;
    * ``colorbar_error.png``, ``colorbar_diff.png``: the two colour scales;
    * ``panels.npz``: the unscaled arrays (images, t1, head_mask, err_*, err_diff);
    * ``panels.json``: subject, slice, R, gain (from ``pick``), display ranges,
      colormaps, zoom box and the SSIM / PSNR of each method (as in figure a).

    Uses only ``example_images`` output: nothing is reconstructed again."""
    import matplotlib.pyplot as plt
    from matplotlib import colormaps

    if pick is not None and (str(pick["scan_id"]), int(pick["slice"])) != (str(exm["scan_id"]), int(exm["slice"])):
        raise ValueError(f"exm is subject {exm['scan_id']} slice {exm['slice']}, "
                         f"pick is subject {pick['scan_id']} slice {pick['slice']}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    im, hm = exm["images"], exm["head_mask"]
    tgt = im["reference"]
    sc = _example_scales(exm, zoom)
    y0, x0 = sc["box"]
    vmax, emax, dmax = float(sc["vmax"]), float(sc["emax"]), float(sc["dmax"])
    panels = {k: (np.asarray(v), "gray", 0.0, vmax) for k, v in im.items()}
    panels["t1"] = (np.asarray(exm["t1"]), "gray", 0.0, 1.0)
    for k in ERROR_METHODS:
        panels[f"err_{k}"] = (np.abs(im[k] - tgt) * hm, "magma", 0.0, emax)
    panels["err_diff"] = (sc["diff"], "RdBu", -dmax, dmax)

    def rgb(a, cmap, lo, hi):            # array -> uint8 RGB on a fixed display range
        x = np.clip((np.asarray(a, dtype=np.float64) - lo) / (hi - lo), 0, 1)
        return (colormaps[cmap](x)[..., :3] * 255).round().astype(np.uint8)

    def write(name, img):                # one PNG, each pixel repeated ``scale`` times
        if scale > 1:
            img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
        plt.imsave(out_dir / f"{name}.png", img)

    for k, (a, cmap, lo, hi) in panels.items():
        write(k, rgb(a, cmap, lo, hi))
        write(f"{k}_zoom", rgb(a[sc["zs"]], cmap, lo, hi))
    boxed = rgb(*panels["reference"])                          # 1-pixel box, the colour of figure (a)
    c = (np.array([0xED, 0xA1, 0x00]))
    boxed[y0, x0:x0 + zoom] = boxed[y0 + zoom - 1, x0:x0 + zoom] = c
    boxed[y0:y0 + zoom, x0] = boxed[y0:y0 + zoom, x0 + zoom - 1] = c
    write("reference_box", boxed)

    for name, cmap, lo, hi, label in (("colorbar_error", "magma", 0.0, emax, "|error|"),
                                      ("colorbar_diff", "RdBu", -dmax, dmax,
                                       "|error T2-only| - |error T1|  (blue = T1 better)")):
        fig, ax = plt.subplots(figsize=(6, 0.5))
        fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(lo, hi), cmap), cax=ax, orientation="horizontal",
                     label=label)
        fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    np.savez_compressed(out_dir / "panels.npz", head_mask=hm,
                        **{k: np.asarray(a, dtype=np.float32) for k, (a, *_) in panels.items()})
    meta = dict(scan_id=str(exm["scan_id"]), split=str(exm["split"]), slice=int(exm["slice"]), R=float(exm["R"]),
                input_rep=INPUT_REP, mask=MASK_KIND, t1_aligned=ALIGNED,
                gain_ssim=None if pick is None else float(pick["gain"]),
                median_gain_ssim=None if pick is None else float(pick["median"]),
                rule=None if pick is None else pick["rule"],
                vmax_image=vmax, vmax_t1=1.0, vmax_error=emax, clip_diff=dmax,
                display={k: dict(cmap=cmap, vmin=lo, vmax=hi) for k, (_, cmap, lo, hi) in panels.items()},
                zoom_box=dict(y0=y0, x0=x0, size=zoom, rows=[y0, y0 + zoom], cols=[x0, x0 + zoom]),
                image_shape=list(np.shape(tgt)), png_scale=scale,
                metrics={k: {m: None if np.isnan(v) else float(v) for m, v in slice_metrics(im[k], tgt, hm).items()}
                         for k in ERROR_METHODS})
    (out_dir / "panels.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    return out_dir


def figure_example(exm: dict, zoom: int = 64, rule: str | None = None):
    """Figure (a) from ``example_images``: images (top), |error| on one colour
    scale (middle), a zoomed region (bottom), and |error T2-only| - |error T1|
    (blue = T1 better)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    im, hm = exm["images"], exm["head_mask"]
    tgt = im["reference"]
    names = {"reference": "reference", **{k: METHOD_LABELS[k] for k in ("zero_filled", "modl_t2", "modl_t1")},
             "fista_tv": "FISTA-TV"}
    sc = _example_scales(exm, zoom)
    vmax, emax, diff, dmax, (y0, x0), zs = sc["vmax"], sc["emax"], sc["diff"], sc["dmax"], sc["box"], sc["zs"]

    fig = plt.figure(figsize=(23, 11.6))
    gs = fig.add_gridspec(3, 8, width_ratios=[1, 1, 1, 1, 1, 0.06, 1, 0.06])
    ax = [[fig.add_subplot(gs[r, c]) for c in range(8)] for r in range(3)]
    for j, (k, img) in enumerate(im.items()):
        ax[0][j].imshow(img, cmap="gray", vmin=0, vmax=vmax)
        title = names[k]
        if j:
            m = slice_metrics(img, tgt, hm)
            title += f"\nSSIM {m['ssim']:.3f}  PSNR {m['psnr']:.2f}"
            h_err = ax[1][j].imshow(np.abs(img - tgt) * hm, cmap="magma", vmin=0, vmax=emax)
            ax[1][j].set_title(f"|error|, {names[k].split(' (')[0]}", fontsize=10)
        ax[0][j].set_title(title, fontsize=10)
        ax[2][j].imshow(img[zs], cmap="gray", vmin=0, vmax=vmax)
        ax[2][j].set_title(f"zoom: {names[k].split(' (')[0]}", fontsize=10)
    ax[0][0].add_patch(Rectangle((x0, y0), zoom, zoom, fill=False, ec="#eda100", lw=1.5))
    ax[1][0].imshow(exm["t1"], cmap="gray", vmin=0, vmax=1)
    ax[1][0].set_title("T1 guide (ACS-aligned, normalised)", fontsize=10)
    h_d = ax[1][6].imshow(diff, cmap="RdBu", vmin=-dmax, vmax=dmax)
    ax[1][6].set_title("|error T2-only| - |error T1|\n(head mask; blue = T1 better)", fontsize=10)
    ax[2][6].imshow(diff[zs], cmap="RdBu", vmin=-dmax, vmax=dmax)
    ax[2][6].set_title("zoom: error difference", fontsize=10)
    for row in ax:
        for a in row:
            a.axis("off")
    fig.colorbar(h_err, cax=ax[1][5], label="|error| (same scale for all)")
    ax[1][5].axis("on")
    fig.colorbar(h_d, cax=ax[1][7], label="T1 better (blue) / worse (red)")
    ax[1][7].axis("on")
    split = {"val": "validation", "test": "test"}.get(exm["split"], exm["split"])
    title = f"{split} subject {exm['scan_id']}, slice {exm['slice']}, R = {exm['R']:g}, input repetition {INPUT_REP}"
    fig.suptitle(title + (f"\n{rule}" if rule else ""), fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94 if rule else 0.96))
    return fig


def figure_background(exm: dict, frac: float = 0.05):
    """MoDL T2-only and MoDL + T1 with a tight grey window (0 to ``frac`` of each
    image's maximum), so texture in the background outside the head shows. The
    yellow line is the head mask."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 5.8))
    for a, k in zip(ax, ("modl_t2", "modl_t1")):
        img = exm["images"][k]
        top = frac * float(img.max())
        a.imshow(img, cmap="gray", vmin=0, vmax=top)
        a.contour(exm["head_mask"], levels=[0.5], colors="#eda100", linewidths=0.8)
        a.set_title(f"{METHOD_LABELS[k]}\nwindow 0 to {100 * frac:g}% of its maximum ({top:.3f})", fontsize=10)
        a.axis("off")
    fig.suptitle(f"{exm['split']} subject {exm['scan_id']}, slice {exm['slice']}, R = {exm['R']:g}: background texture")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def _style(a, ylabel):
    a.axhline(0, color="#555555", lw=1, zorder=0)
    a.grid(axis="y", color="#e5e5e5", lw=0.8, zorder=0)
    a.spines[["top", "right"]].set_visible(False)
    a.set_ylabel(ylabel)


def _unit(m):
    return " [dB]" if m == "psnr" else ""


def figure_gain_vs_R(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr"), flag_R: float = 8):
    """T1 gain (normal T1) per subject vs R: grey lines join a subject's points, the
    coloured markers (joined by a line) are the means. Subjects whose SSIM gain at
    ``flag_R`` is <= 0 are drawn in colour and labelled with their scan_id."""
    import matplotlib.pyplot as plt

    d = g[(g.setting == "aligned_avg") & (g.ref == ref)]
    Rs = sorted(d.R.unique())
    ssim = d.pivot(index="scan_id", columns="R", values="d_ssim")
    flagged = set(ssim.index[ssim[flag_R] <= 0]) if flag_R in ssim else set()
    fig, ax = plt.subplots(1, len(metrics), figsize=(5.6 * len(metrics), 4.6))
    for a, m in zip(np.atleast_1d(ax), metrics):
        w = d.pivot(index="scan_id", columns="R", values=f"d_{m}")[Rs]
        x = np.arange(len(Rs))
        for sid, r in w.iterrows():
            if sid in flagged:
                a.plot(x, r.values, color=FLAG_COLOR, lw=1.2, marker="o", ms=4, zorder=2)
                a.annotate(sid, (x[-1], r.values[-1]), xytext=(6, 0), textcoords="offset points",
                           fontsize=7, va="center", color="#333333")
            else:
                a.plot(x, r.values, color="#bbbbbb", lw=0.8, marker="o", ms=3, zorder=1)
        means = w.mean().to_numpy()
        a.plot(x, means, color="#333333", lw=2, zorder=3)
        for k, R in enumerate(Rs):
            lab = f"R = {R:g}: mean {means[k]:+.4f}" if m != "psnr" else f"R = {R:g}: mean {means[k]:+.2f} dB"
            a.plot(k, means[k], "o", ms=10, color=COLORS.get(R, "k"), mec="white", mew=1.5, zorder=4, label=lab)
        if flagged:
            a.plot([], [], color=FLAG_COLOR, lw=1.2, marker="o", ms=4,
                   label=f"SSIM gain at R = {flag_R:g} <= 0 ({len(flagged)})")
        a.set_xticks(x, [f"R = {R:g}" for R in Rs])
        a.set_xlim(-0.3, len(Rs) - 0.4)
        _style(a, f"{m.upper()} gain (T1 - T2-only){_unit(m)}")
        a.legend(frameon=False, fontsize=8)
        a.set_title(f"{m.upper()}: one line per subject ({len(w)} subjects)")
    fig.tight_layout()
    return fig


def figure_gain_vs_shift(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr")):
    """T1 gain vs T1 shift (negative and positive): FE solid / circles, PE dashed /
    squares, one colour per R; error bars = bootstrap 95% CI of the mean over subjects."""
    import matplotlib.pyplot as plt

    d = g[g.setting.isin(["shift_fe", "shift_pe"]) & (g.ref == ref)]
    n = d.scan_id.nunique()
    sizes = sorted(d["size"].unique())
    fig, ax = plt.subplots(1, len(metrics), figsize=(6.4 * len(metrics), 4.6))
    for a, m in zip(np.atleast_1d(ax), metrics):
        a.axvline(0, color="#555555", lw=1, ls="--", zorder=0)
        for R in sorted(d.R.unique()):
            for setting, ls, mk, dx in (("shift_fe", "-", "o", -0.04), ("shift_pe", "--", "s", 0.04)):
                grp = d[(d.R == R) & (d.setting == setting)].groupby("size")[f"d_{m}"]
                s = pd.DataFrame([dict(size=k, **dict(zip(("mean", "lo", "hi"), _mean_ci(v)))) for k, v in grp])
                if s.empty:
                    continue
                s = s.sort_values("size")
                a.errorbar(s["size"] + dx, s["mean"], yerr=[s["mean"] - s["lo"], s["hi"] - s["mean"]],
                           color=COLORS.get(R, "k"), ls=ls, marker=mk, ms=6, lw=2, capsize=2,
                           label=f"R = {R:g}, {setting[-2:].upper()}")
        a.set_xlabel("shift of T1 (pixels)")
        a.set_xticks(sizes, [f"{x:g}" for x in sizes])
        _style(a, f"{m.upper()} gain (T1 - T2-only){_unit(m)}")
        a.legend(frameon=False, fontsize=9)
        a.set_title(f"{m.upper()}: below 0 = T1 now hurts")
    fig.suptitle(f"T1 gain vs shift: mean ± 95% CI over {n} subjects (bootstrap, {N_BOOT} resamples)", fontsize=11)
    fig.tight_layout()
    return fig


E4E5_BARS = (("aligned_avg", "normal\n(aligned, averaged T1)"), ("blank", "blank T1"),
             ("other_subject", "other subject's T1"), ("single_rep", "single-rep T1\n(trained on averaged)"))


def figure_e4_e5(g: pd.DataFrame, ref: str = "target", metrics=("ssim", "psnr")):
    """Mean T1 gain (bootstrap 95% CI over subjects) for the normal T1 next to E4
    and E5, with "improved / total" above each bar."""
    import matplotlib.pyplot as plt

    d = g[g.ref == ref]
    n = d[d.setting.isin([st for st, _ in E4E5_BARS])].scan_id.nunique()
    Rs = sorted(d.R.unique())
    fig, ax = plt.subplots(1, len(metrics), figsize=(6.8 * len(metrics), 4.8))
    width = 0.8 / len(Rs)
    for a, m in zip(np.atleast_1d(ax), metrics):
        span = []
        for k, R in enumerate(Rs):
            s = [d[(d.R == R) & (d.setting == st)][f"d_{m}"] for st, _ in E4E5_BARS]
            st = np.array([_mean_ci(v) for v in s])
            x = np.arange(len(E4E5_BARS)) + (k - (len(Rs) - 1) / 2) * width
            a.bar(x, st[:, 0], width * 0.92, yerr=[st[:, 0] - st[:, 1], st[:, 2] - st[:, 0]],
                  color=COLORS.get(R, "k"), capsize=3, label=f"R = {R:g}", zorder=2,
                  error_kw=dict(lw=1, ecolor="#333333"))
            span += list(st[:, 1:].ravel())
            for xi, v, top in zip(x, s, st[:, 2]):
                if len(v):
                    a.annotate(f"{_improved(v, m)}/{len(v)}\nimproved", (xi, max(top, 0)), xytext=(0, 3),
                               textcoords="offset points", ha="center", va="bottom", fontsize=7, color="#333333")
        a.set_xticks(np.arange(len(E4E5_BARS)), [lab for _, lab in E4E5_BARS], fontsize=9)
        lo, hi = np.nanmin(span + [0]), np.nanmax(span + [0])
        a.set_ylim(lo - 0.08 * (hi - lo or 1), hi + 0.25 * (hi - lo or 1))   # room for the labels
        _style(a, f"{m.upper()} gain (T1 - T2-only){_unit(m)}")
        a.legend(frameon=False, fontsize=9, loc="lower left")
        a.set_title(f"{m.upper()}: E4 and E5 next to the normal T1")
    fig.suptitle(f"mean ± 95% CI over {n} subjects (bootstrap, {N_BOOT} resamples)", fontsize=11)
    fig.tight_layout()
    return fig
