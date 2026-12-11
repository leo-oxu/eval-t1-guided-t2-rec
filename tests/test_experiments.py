"""Checks of t1t2.experiments (notebook 04_evaluate) on a tiny synthetic project (CPU).

Run from the repo root:  python -m pytest tests -q
"""

import json
from dataclasses import asdict

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import ndimage

from t1t2 import evaluate, experiments as ex, modl
from t1t2.m4raw import index_files, subject_files
from t1t2.preprocess import process_subject

from tests.synth import make_dataset

matplotlib.use("Agg")
from matplotlib.pyplot import imread  # noqa: E402
VAL = ["2022020101", "2022020102", "2022020103"]
TINY = dict(K=1, cg_iters=2, base=8, num_workers=0)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """<root>/meta/splits.csv + <root>/processed/val/<id>.h5, 3 subjects x 3 slices."""
    raw = tmp_path_factory.mktemp("raw")
    make_dataset(raw, subjects={"val": VAL}, n_slices=3)
    idx = index_files(raw)
    out = tmp_path_factory.mktemp("t1t2")
    for scan_id in VAL:
        process_subject(subject_files(idx, scan_id), out / "processed" / "val" / f"{scan_id}.h5", scan_id, "val")
    (out / "meta").mkdir()
    pd.DataFrame(dict(scan_id=VAL, split="val", usable=True)).to_csv(out / "meta" / "splits.csv", index=False)
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Untrained tiny T2-only and T1 models at every R of ex.R_VALUES, saved like train() does."""
    d = tmp_path_factory.mktemp("runs")
    torch.manual_seed(0)
    for R in ex.R_VALUES:
        for use_t1 in (False, True):
            cfg = modl.Cfg(use_t1=use_t1, R=R, **TINY)
            (d / cfg.run_name).mkdir()
            torch.save(dict(net=modl.build_net(cfg).state_dict(), cfg=asdict(cfg), epoch=3,
                            val=dict(ssim=0.5, psnr=20.0, nrmse=0.2)), d / cfg.run_name / "best.pt")
    return d


def smooth_stack(seed=0, S=2):
    rng = np.random.default_rng(seed)
    x = ndimage.gaussian_filter(rng.random((S, 256, 256)).astype(np.float32), (0, 6, 6))
    yy, xx = np.mgrid[:256, :256]
    head = x * ((yy - 128) ** 2 + (xx - 128) ** 2 < 90 ** 2)                       # zero outside a "head"
    return ndimage.gaussian_filter(head, (0, 2, 2)).astype(np.float32)               # soft edge, like MR


# --------------------------------------------------------------------------
# T1 perturbations
# --------------------------------------------------------------------------
def test_zero_shift_and_zero_rotation_leave_t1_unchanged():
    t1 = smooth_stack()
    assert np.array_equal(ex.shift_t1(t1, 0, 0), t1)
    assert np.array_equal(ex.rotate_t1(t1, 0), t1)


@pytest.mark.parametrize("d_fe,d_pe", [(0.5, 0), (0, 0.5), (2, 0), (0, 3), (1.5, -4)])
def test_shift_then_inverse_shift_is_unchanged(d_fe, d_pe):
    t1 = smooth_stack()
    back = ex.shift_t1(ex.shift_t1(t1, d_fe, d_pe), -d_fe, -d_pe)
    # not exact for sub-pixel shifts: apply_shift keeps the real part, which drops
    # the Nyquist row / column (tiny for images, largest at sharp edges)
    assert np.linalg.norm(back - t1) < 1e-3 * np.linalg.norm(t1)
    assert np.abs(back - t1).max() < 1e-2 * np.abs(t1).max()
    moved = ex.shift_t1(t1, d_fe, d_pe)
    assert np.abs(moved - t1).max() > 1e-2 * np.abs(t1).max()        # it does move


@pytest.mark.parametrize("size", [0.5, 1, 2])
@pytest.mark.parametrize("axis", ["fe", "pe"])
def test_negative_then_positive_shift_returns_the_original(size, axis):
    t1 = smooth_stack()
    d = dict(fe=(1, 0), pe=(0, 1))[axis]
    neg = ex.shift_t1(t1, -size * d[0], -size * d[1])
    back = ex.shift_t1(neg, size * d[0], size * d[1])
    assert np.linalg.norm(back - t1) < 1e-3 * np.linalg.norm(t1)
    if float(size).is_integer():                                       # whole pixels: a roll, exact
        assert np.allclose(back, t1, atol=1e-5)
        assert np.allclose(neg, np.roll(t1, -int(size), axis=-2 if axis == "fe" else -1), atol=1e-4)
    v = {(x.setting, x.size) for x in ex.variants()}
    assert (f"shift_{axis}", -float(size)) in v                     # and it is an E3 setting


def test_integer_shift_moves_along_the_named_axis():
    t1 = smooth_stack()
    assert np.allclose(ex.shift_t1(t1, 2, 0), np.roll(t1, 2, axis=-2), atol=1e-4)   # FE = rows
    assert np.allclose(ex.shift_t1(t1, 0, 3), np.roll(t1, 3, axis=-1), atol=1e-4)   # PE = columns


def test_rotation_is_about_the_centre_and_counter_clockwise():
    t1 = smooth_stack()
    assert np.allclose(ex.rotate_t1(t1, 90), np.rot90(t1, axes=(1, 2)), atol=1e-4)
    back = ex.rotate_t1(ex.rotate_t1(t1, 4), -4)
    inside = smooth_stack() > 0
    assert np.abs(back - t1)[inside].mean() < 0.02 * t1[inside].mean()


def test_neighbour_slice():
    t1 = smooth_stack(S=3)
    up, valid = ex.neighbour_t1(t1, 1)
    assert list(valid) == [True, True, False] and np.array_equal(up[:2], t1[1:])
    down, valid = ex.neighbour_t1(t1, -1)
    assert list(valid) == [False, True, True] and np.array_equal(down[1:], t1[:2])


def test_wrong_subject_pairing_has_no_fixed_points():
    for n in range(2, 60):
        for seed in (0, ex.PAIR_SEED):
            p = ex.derangement(n, seed)
            assert sorted(p) == list(range(n)) and not (p == np.arange(n)).any()
    assert np.array_equal(ex.derangement(30), ex.derangement(30))     # fixed by the seed
    with pytest.raises(ValueError):
        ex.derangement(1)


def test_normal_guide_is_the_evaluation_t1(root):
    path = root / "processed" / "val" / f"{VAL[0]}.h5"
    sub = evaluate.load_subject(path, rep=0, aligned="acs")
    assert np.array_equal(ex.load_t1(path), sub["t1"])
    case = evaluate.undersample(sub, 4)
    t1, keep, src = ex.guide_for(ex.Variant("E1", "aligned_avg"), sub)
    assert keep.all() and src == VAL[0] and np.array_equal(evaluate.normalise_t1(t1), case["t1"])
    shifted, _, _ = ex.guide_for(ex.Variant("E3", "shift_pe", 0.0), sub)
    assert np.array_equal(evaluate.normalise_t1(shifted), case["t1"])
    blank, _, _ = ex.guide_for(ex.Variant("E4", "blank"), sub)
    assert not evaluate.normalise_t1(blank).any()


# --------------------------------------------------------------------------
# statistics: bootstrap CI and the example-slice rule
# --------------------------------------------------------------------------
@pytest.mark.parametrize("n,seed", [(5, 0), (30, 1), (30, 2), (100, 3)])
def test_bootstrap_ci_contains_the_mean(n, seed):
    x = np.random.default_rng(seed).normal(0.01, 0.02, n)
    lo, hi = ex.bootstrap_ci(x)
    assert lo < x.mean() < hi
    assert ex.bootstrap_ci(x) == (lo, hi)                              # fixed seed
    se = x.std(ddof=1) / np.sqrt(n)
    assert 2.5 * se < hi - lo < 5.5 * se                               # about 2 x 1.96 standard errors
    assert ex.bootstrap_ci([0.3]) == (0.3, 0.3)
    assert np.isnan(ex.bootstrap_ci([])[0])


def fake_slices(seed=0, subjects=("2022020101", "2022020102", "2022020103"), n_slices=18):
    """Per-slice rows of the two models at R = 8 with random T1 gains."""
    rng = np.random.default_rng(seed)
    rows = []
    for sid in subjects:
        for sl in range(n_slices):
            base = rng.uniform(0.6, 0.9)
            rows.append(dict(scan_id=sid, split="val", R=8, ref="target", slice=sl, method="modl_t2",
                             setting="none", ssim=base))
            rows.append(dict(scan_id=sid, split="val", R=8, ref="target", slice=sl, method="modl_t1",
                             setting="aligned_avg", ssim=base + rng.normal(0.01, 0.01)))
    return pd.DataFrame(rows)


def test_example_slice_rule_is_deterministic():
    df = fake_slices()
    pick = ex.pick_example_slice(df)
    assert 6 <= pick["slice"] <= 12 and pick["n_candidates"] == 3 * 7
    for seed in range(5):                                             # row order does not matter
        assert ex.pick_example_slice(df.sample(frac=1, random_state=seed)) == pick
    g = ex.slice_gains(df)
    cand = g[g.slice.between(6, 12)]
    assert pick["median"] == pytest.approx(np.median(cand.gain))
    assert pick["gain"] == pytest.approx(cand.gain.iloc[(cand.gain - pick["median"]).abs().argmin()])
    assert "slices 6-12" in pick["rule"] and "3 val subjects" in pick["rule"]
    # ties go to the lowest scan_id, then the lowest slice
    tie = df.copy()
    tie.loc[tie.method == "modl_t1", "ssim"] = tie.loc[tie.method == "modl_t2", "ssim"].to_numpy() + 0.01
    assert ex.pick_example_slice(tie)["scan_id"] == "2022020101"
    assert ex.pick_example_slice(tie)["slice"] == 6
    # a slice without a score is never picked and does not shift the median
    nan = df.copy()
    nan.loc[nan.slice == 9, "ssim"] = np.nan
    p2 = ex.pick_example_slice(nan)
    assert np.isfinite(p2["median"]) and p2["slice"] != 9 and p2["n_candidates"] == 3 * 6
    # tiny data without slices 6-12: every slice is a candidate
    small = fake_slices(n_slices=3)
    assert ex.pick_example_slice(small)["n_candidates"] == 9


# --------------------------------------------------------------------------
# the whole pipeline on untrained models
# --------------------------------------------------------------------------
def classical_csv(root, metrics, drop=None):
    """notebook-03-like classical_val.csv + classical_lambda.json for the val subjects."""
    lam = {f"{k}_R{R}": 0.01 for k in ("equi", "rand") for R in ex.R_VALUES}
    (metrics / "classical_lambda.json").write_text(json.dumps(dict(lam=lam, fista=dict(n_iter=3, n_inner=2))))
    rows = []
    for scan_id in VAL:
        sub = evaluate.load_subject(root / "processed" / "val" / f"{scan_id}.h5", rep=0)
        for R in ex.R_VALUES:
            case = evaluate.undersample(sub, R)
            rows += evaluate.score(case["zf"], case, method="zero_filled", lam=0.0, sec_per_slice=1e-3,
                                   n_iter=0, n_inner=0)
            if (scan_id, R) != drop:
                rows += evaluate.score(case["zf"] * 0.9, case, method="fista_tv", lam=0.01, sec_per_slice=0.1,
                                       n_iter=3, n_inner=2)
                rows += evaluate.score(case["zf"], case, method="fista_tv", lam=0.03, sec_per_slice=0.1,
                                       n_iter=3, n_inner=2)   # an untuned λ: must be ignored
    pd.DataFrame(rows).to_csv(metrics / "classical_val.csv", index=False)


def test_pipeline(root, runs, tmp_path, capsys):
    models = ex.load_models(runs, "cpu")
    assert set(models) == {(m, R) for m in ("modl_t2", "modl_t1") for R in ex.R_VALUES}
    assert set(ex.models_table(models).best_epoch) == {3}
    paths = modl.subject_paths(root, "val")
    cache = tmp_path / "cache"
    slices = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="a"))
    assert list(slices.columns) == ex.SLICE_COLUMNS and set(slices.ref) == {"target"}
    n_t1 = len(ex.variants())
    per_r = 3 * (3 + n_t1) - 2                        # 3 slices x (zf, fsr, T2, T1 settings), adjacent: 2 slices
    assert len(slices) == len(VAL) * len(ex.R_VALUES) * per_r
    e4 = slices[slices.setting == "other_subject"]
    assert (e4.t1_from != e4.scan_id).all() and e4.t1_from.isin(VAL).all()

    # the untrained models ignore T1 (zero last conv), so every gain is 0
    g = ex.gains(slices)
    assert len(g) == len(VAL) * len(ex.R_VALUES) * n_t1
    assert np.abs(g[[f"d_{m}" for m in ("ssim", "psnr", "nrmse")]].to_numpy()).max() < 1e-5
    assert set(g[g.setting == "adjacent"].n_slices) == {2}
    s = ex.summarize_gains(g)
    assert set(s.n_subjects) == {len(VAL)}
    assert len(ex.experiment_rows(g, "E4")) == len(VAL) * len(ex.R_VALUES) * 3

    # a rerun reads the cache, also with a new code version; other subjects recompute
    again = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="a"))
    pd.testing.assert_frame_equal(again, slices, check_dtype=False)
    again = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="b"))
    pd.testing.assert_frame_equal(again, slices, check_dtype=False)
    capsys.readouterr()
    ex.run_split(paths[:2], models, "cpu", cache_dir=cache, fingerprint=dict(commit="b"))
    out = capsys.readouterr().out
    assert "recomputing (3 cached subjects discarded)" in out and "subjects" in out
    assert len(list(cache.glob("*.csv"))) == 2

    # main table with notebook 03's rows
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    classical_csv(root, metrics)
    fista, zf03, lam, problems = ex.classical_rows(metrics, "val", VAL)
    assert not problems and set(fista.lam) == {0.01} and set(fista.R) == set(ex.R_VALUES)
    assert (ex.compare_zero_filled(slices, zf03).filter(like="max_abs") < 1e-6).all(axis=None)
    main = ex.main_rows(slices, fista)
    assert list(main.columns) == modl.CSV_COLUMNS
    assert set(main.method) == set(ex.METHODS) and len(main) == len(VAL) * len(ex.R_VALUES) * 3 * 5
    summ = ex.main_summary(main, models)
    assert list(summ.method[:5]) == list(ex.METHODS)
    params = summ.set_index(["R", "method"]).params
    assert params[(4, "modl_t1")] == params[(4, "modl_t2")] + 9 * 8          # the T1 input channel only
    assert params[(4, "fista_tv")] == 0
    assert set(ex.pretty(summ).columns) >= {"SSIM", "PSNR", "NRMSE", "ms / slice", "params"}

    paired = ex.paired_table(slices)
    assert len(paired) == len(ex.R_VALUES) * 3 and set(paired.n_subjects) == {len(VAL)}
    assert (paired.diff_mean.abs() < 1e-5).all() and paired.wilcoxon_p.isna().all()   # no difference

    # missing FISTA-TV rows are reported, not invented
    classical_csv(root, metrics, drop=(VAL[1], 8))
    _, _, _, problems = ex.classical_rows(metrics, "val", VAL)
    assert len(problems) == 1 and "R=8" in problems[0] and "1 of 3" in problems[0]
    _, _, _, problems = ex.classical_rows(metrics, "test", VAL, refs=evaluate.REFS)
    assert "classical_test.csv not found" in problems[0]

    # figures render, as PNG and PDF
    pick = ex.pick_example_slice(slices)
    exm = ex.example_images(paths[0], models, lam, "cpu", slice_idx=pick["slice"])
    assert set(exm["images"]) == {"reference", "zero_filled", "fista_tv", "modl_t2", "modl_t1"}
    align = ex.alignment_table(paths, g)
    for i, fig in enumerate((ex.figure_example(exm, rule=pick["rule"]), ex.figure_background(exm),
                             ex.figure_gain_vs_R(g), ex.figure_gain_vs_shift(g), ex.figure_e4_e5(g),
                             ex.figure_alignment(align))):
        out = ex.save_figure(fig, tmp_path / f"fig{i}")
        assert [p.suffix for p in out] == [".png", ".pdf"] and all(p.stat().st_size > 0 for p in out)

    # poster panels: figure (a)'s images one by one, at the data's pixel size, on figure (a)'s scales
    zoom = 8
    d = ex.save_poster_panels(exm, tmp_path / "poster_panels_val", pick=pick, zoom=zoom)
    names = ["reference", "zero_filled", "fista_tv", "modl_t2", "modl_t1", "t1",
             "err_zero_filled", "err_fista_tv", "err_modl_t2", "err_modl_t1", "err_diff"]
    shape = exm["images"]["reference"].shape
    for n in names:
        assert imread(d / f"{n}.png").shape[:2] == shape
        assert imread(d / f"{n}_zoom.png").shape[:2] == (zoom, zoom)
    assert (d / "reference_box.png").exists() and (d / "colorbar_error.png").exists()
    arr, meta = np.load(d / "panels.npz"), json.loads((d / "panels.json").read_text())
    sc = ex._example_scales(exm, zoom)
    assert np.allclose(arr["err_diff"], sc["diff"]) and np.allclose(arr["modl_t1"], exm["images"]["modl_t1"])
    assert np.allclose(arr["err_fista_tv"], np.abs(exm["images"]["fista_tv"] - exm["images"]["reference"])
                       * exm["head_mask"])
    assert (meta["scan_id"], meta["slice"], meta["gain_ssim"]) == (pick["scan_id"], pick["slice"], pick["gain"])
    assert meta["vmax_error"] == float(sc["emax"]) and meta["clip_diff"] == float(sc["dmax"])
    assert {meta["display"][f"err_{k}"]["vmax"] for k in ex.ERROR_METHODS} == {meta["vmax_error"]}
    assert meta["zoom_box"] == dict(y0=sc["box"][0], x0=sc["box"][1], size=zoom,
                                    rows=[sc["box"][0], sc["box"][0] + zoom], cols=[sc["box"][1], sc["box"][1] + zoom])
    assert imread(ex.save_poster_panels(exm, tmp_path / "x4", zoom=zoom, scale=4)
                                    / "t1.png").shape[:2] == (4 * shape[0], 4 * shape[1])
    with pytest.raises(ValueError, match="pick is subject"):
        ex.save_poster_panels(exm, tmp_path / "bad", pick={**pick, "slice": pick["slice"] + 1})


def test_new_settings_are_added_to_an_old_cache(root, runs, tmp_path, monkeypatch, capsys):
    """A cache written before the negative shifts existed (and by another code
    version) is kept: only the new settings run, every old row stays as it was.
    One R is enough here (the caching does not depend on R) and keeps the test fast."""
    Rs = (4,)
    models = ex.load_models(runs, "cpu", Rs)
    paths = modl.subject_paths(root, "val")
    cache = tmp_path / "cache"
    with monkeypatch.context() as m:
        m.setattr(ex, "NEG_SHIFTS_PX", ())
        old = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="old", split="val"),
                           R_values=Rs)
    negshift = lambda df: df.setting.str.startswith("shift") & (df["size"] < 0)
    assert not negshift(old).any()
    calls = []
    real = ex._predict
    monkeypatch.setattr(ex, "_predict", lambda m_, case, *a: calls.append(m_.cfg.use_t1) or real(m_, case, *a))
    capsys.readouterr()
    new = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="new", split="val"),
                       R_values=Rs)
    assert "3 cached subjects lack 6 new T1 setting(s): computing only those" in capsys.readouterr().out
    n_new = 2 * len(ex.NEG_SHIFTS_PX)
    warm = 2 * len(Rs)
    assert len(calls) == warm + len(VAL) * len(Rs) * n_new and all(calls[warm:])   # T1 model only
    pd.testing.assert_frame_equal(new[~negshift(new)].reset_index(drop=True), old, check_dtype=False)  # untouched
    neg = new[negshift(new)]
    assert set(neg.setting) == {"shift_fe", "shift_pe"} and set(neg["size"]) == {-0.5, -1.0, -2.0}
    assert len(neg) == len(VAL) * len(Rs) * n_new * 3
    # and a third run computes nothing
    calls.clear()
    third = ex.run_split(paths, models, "cpu", cache_dir=cache, fingerprint=dict(commit="new", split="val"),
                         R_values=Rs)
    assert not calls
    pd.testing.assert_frame_equal(third, new, check_dtype=False)
    g = ex.gains(new)
    assert set(ex.experiment_rows(g, "E3")["size"]) >= {-2.0, -1.0, -0.5, 0.0, 4.0}


def test_alignment_table(root, tmp_path):
    import h5py
    import shutil
    paths = modl.subject_paths(root, "val")
    g = pd.DataFrame([dict(ref="target", R=8, experiment="E1", setting="aligned_avg", size=0.0, scan_id=p.stem,
                           d_ssim=x, d_psnr=10 * x, d_nrmse=-x) for p, x in zip(paths, (0.01, -0.002, 0.0))])
    tab = ex.alignment_table(paths, g)
    assert list(tab.scan_id) == VAL and list(tab.gain_le_0) == [False, True, True]
    with h5py.File(paths[1], "r") as f:
        acs, full = f["shift_acs"][0], f["shift_full"][()]
    assert tab.diff_fe[1] == pytest.approx(acs[0] - full[0]) and tab.abs_diff_pe[1] == pytest.approx(abs(acs[1] - full[1]))
    corr = ex.alignment_correlation(tab)
    assert list(corr.axis) == ["FE", "PE"] and set(corr.n_subjects) == {3}
    other = tmp_path / "x.h5"                                           # never on test files
    shutil.copy(paths[0], other)
    with h5py.File(other, "r+") as f:
        f.attrs["split"] = "test"
    with pytest.raises(ValueError, match="validation only"):
        ex.alignment_table([other], g)


def test_test_split_scores_both_references(root, runs):
    models = ex.load_models(runs, "cpu")
    rows = ex.eval_subject(root / "processed" / "val" / f"{VAL[0]}.h5", models, "cpu", refs=evaluate.REFS,
                           donor=dict(scan_id=VAL[1], t1=ex.load_t1(root / "processed" / "val" / f"{VAL[1]}.h5")),
                           R_values=(4,))
    df = pd.DataFrame(rows)
    assert set(df.ref) == set(evaluate.REFS)
    assert (df.groupby("ref").size() == len(df) // 2).all()


def test_protocol_mismatch_is_refused(root, runs, tmp_path):
    import shutil
    shutil.copytree(runs, tmp_path / "runs")
    cfg = modl.Cfg(use_t1=True, R=8, **TINY, eval_aligned="full")
    torch.save(dict(net=modl.build_net(cfg).state_dict(), cfg=asdict(cfg), epoch=0, val=dict(ssim=0.5)),
               tmp_path / "runs" / cfg.run_name / "best.pt")
    with pytest.raises(ValueError, match="eval_aligned"):
        ex.load_models(tmp_path / "runs", "cpu")
