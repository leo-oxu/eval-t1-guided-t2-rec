"""Checks of t1t2.report (the last two sections of notebook 04_evaluate) on a tiny
synthetic project with a test split (CPU).

The ``project`` fixture runs the steps of notebook 04 with ``RUN_TEST = True``
on 3 synthetic test subjects (2 slices, 3 repetitions each: fewer than real test
subjects, to keep it fast) and tiny MoDL models whose output depends on T1, then
``report.qualitative_cases``. The files notebooks 01-03
would add (alignment, audit summary, FISTA-TV rows) are written directly.

Run from the repo root:  python -m pytest tests -q
"""

import io
import json
import os
import re
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from t1t2 import evaluate, experiments as ex, modl, report
from t1t2.m4raw import index_files, subject_files
from t1t2.preprocess import process_subject

from tests.synth import make_dataset

REPO = Path(__file__).resolve().parents[1]
TEST = ["2022030101", "2022030102", "2022030103"]
VAL = ["2022020101", "2022020102", "2022020103"]            # only named in the fabricated validation files
TINY = dict(K=1, cg_iters=2, base=8, num_workers=0)
FISTA = dict(n_iter=3, n_inner=2)


def _save_runs(run_root):
    """T2-only and T1 models at every R, saved like ``modl.train`` does (best.pt and
    last.pt with a 2-epoch history). The last conv is random rather than zero, so
    the T1 model's output depends on T1."""
    for R in ex.R_VALUES:
        for use_t1 in (False, True):
            torch.manual_seed(10 * R + use_t1)
            cfg = modl.Cfg(use_t1=use_t1, R=R, epochs=2, **TINY)
            net = modl.build_net(cfg)
            torch.nn.init.normal_(net.denoiser.out.weight, std=0.05)
            d = run_root / cfg.run_name
            d.mkdir(parents=True)
            val = dict(ssim=0.5, psnr=20.0, nrmse=0.2)
            hist = [dict(epoch=e, train_l1=0.1, lam=net.lam.item(), **val, minutes=1.5) for e in range(2)]
            torch.save(dict(net=net.state_dict(), cfg=asdict(cfg), epoch=1, val=val), d / "best.pt")
            torch.save(dict(net=net.state_dict(), opt={}, sched={}, epoch=1, best=0.5, hist=hist, cfg=asdict(cfg)),
                       d / "last.pt")


def _classical(root, metrics):
    """notebook-03-like classical_test.csv (both references), classical_lambda.json and
    classical_convergence.csv. "FISTA-TV" is 0.9 x zero-filled: only the files matter here."""
    lam = {f"equi_R{R}": 0.01 for R in ex.R_VALUES}
    (metrics / "classical_lambda.json").write_text(json.dumps(dict(
        lam=lam, fista=FISTA, tune_subjects=VAL, tune_metric="ssim")))
    rows = []
    for scan_id in TEST:
        sub = evaluate.load_subject(root / "processed" / "test" / f"{scan_id}.h5", rep=0)
        for R in ex.R_VALUES:
            case = evaluate.undersample(sub, R)
            for ref in evaluate.REFS:
                rows += evaluate.score(case["zf"], case, ref=ref, method="zero_filled", lam=0.0,
                                       sec_per_slice=1e-3, n_iter=0, n_inner=0)
                rows += evaluate.score(case["zf"] * 0.9, case, ref=ref, method="fista_tv", lam=0.01,
                                       sec_per_slice=0.1, **FISTA)
    pd.DataFrame(rows).to_csv(metrics / "classical_test.csv", index=False)
    pd.DataFrame(dict(R=list(ex.R_VALUES), lam=0.01, ssim_change=1e-5)).to_csv(
        metrics / "classical_convergence.csv", index=False)


def _meta(root, log_rows):
    """The notebook 01 / 02 summaries the report scripts read (values made up where
    the synthetic subjects, which are all the same phantom, have none)."""
    meta = root / "meta"
    pd.DataFrame(log_rows).to_csv(meta / "preprocess_log.csv", index=False)
    rows = []
    for scan_id, spread in zip(TEST + VAL, (0.1, 0.6, 2.0, 0.2, 1.5, 0.3)):
        if scan_id in TEST:
            with h5py.File(root / "processed" / "test" / f"{scan_id}.h5", "r") as f:
                d_fe, d_pe = (float(x) for x in f["shift_full"][()])
        else:
            d_fe, d_pe = 1.5, 0.0
        rows.append(dict(scan_id=scan_id, split="test" if scan_id in TEST else "val", d_fe=d_fe, d_pe=d_pe,
                         d_fe_slice_std=spread, d_pe_slice_std=spread / 2))
    pd.DataFrame(rows).to_csv(meta / "alignment.csv", index=False)
    (meta / "audit_summary.json").write_text(json.dumps(dict(
        rep_coherence_min=0.29, shift_fe_mean=1.7, shift_fe_std=1.0, shift_pe_mean=-0.1, shift_pe_std=0.8)))
    pd.DataFrame(dict(scan_id=VAL, diff_fe=[-0.3, -0.2, -0.4], ssim_gain_R8=[0.02, -0.01, 0.03])).to_csv(
        root / "metrics" / "eval_alignment_val.csv", index=False)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    make_dataset(raw, subjects={"val": TEST}, n_slices=2)          # 3 repetitions; processed as split "test"
    idx = index_files(raw)
    root = tmp_path_factory.mktemp("t1t2")
    log = [process_subject(subject_files(idx, s), root / "processed" / "test" / f"{s}.h5", s, "test")
           for s in TEST]
    for sub in ("meta", "metrics", "figures"):
        (root / sub).mkdir()
    pd.DataFrame(dict(scan_id=TEST, split="test", usable=True)).to_csv(root / "meta" / "splits.csv", index=False)
    _save_runs(root / "runs")
    _classical(root, root / "metrics")
    _meta(root, log)

    # notebook 04 with RUN_TEST = True
    metrics, figures = root / "metrics", root / "figures"
    out = lambda name: metrics / f"{name}_test.csv"
    models = ex.load_models(root / "runs", "cpu")
    paths = modl.subject_paths(root, "test")
    slices = ex.run_split(paths, models, "cpu", refs=evaluate.REFS, cache_dir=metrics / "eval_cache_test",
                          fingerprint=dict(commit="test", split="test"))
    fista, _, lam03, problems = ex.classical_rows(metrics, "test", slices.scan_id.unique(), evaluate.REFS)
    assert not problems
    main = ex.main_rows(slices, fista)
    main.to_csv(out("eval_main"), index=False)
    ex.main_summary(main, models).to_csv(out("eval_main_summary"), index=False)
    ex.paired_table(slices).to_csv(out("eval_paired"), index=False)
    g = ex.gains(slices)
    ex.summarize_gains(g).to_csv(out("eval_gains_summary"), index=False)
    for e in ("E3", "E4", "E5"):
        ex.experiment_rows(g, e).to_csv(out(f"eval_{e.lower()}"), index=False)
    # 2 slices only: the example rule and the "worst" slice look at slice 0, whose
    # neighbour (+1, used in Fig. 6) exists
    pick = ex.pick_example_slice(slices, R=8, slice_range=(0, 0))
    exm = ex.example_images(next(p for p in paths if p.stem == pick["scan_id"]), models, lam03, "cpu",
                            R=8, slice_idx=pick["slice"])
    ex.save_poster_panels(exm, figures / "poster_panels_test", pick=pick)
    buf = io.StringIO()
    with pytest.MonkeyPatch.context() as mp, redirect_stdout(buf):
        mp.setattr(ex, "EXAMPLE_SLICES", (0, 0))
        qual = report.qualitative_cases(paths, models, lam03, slices, g, pick, figures / "report_qual_test", "cpu")
    return dict(root=root, models=models, paths=paths, slices=slices, gains=g, pick=pick, qual=qual,
                log=buf.getvalue())


def _cached(slices, scan_id, sl, R, method, setting, size=0.0):
    row = slices[(slices.scan_id == scan_id) & (slices.slice == sl) & (slices.R == R) & (slices.ref == "target")
                 & (slices.method == method) & (slices.setting == setting) & np.isclose(slices["size"], size)]
    assert len(row) == 1
    return row.iloc[0]


def test_qualitative_cases_match_the_cached_evaluation(project):
    qual, slices, log = project["qual"], project["slices"], project["log"]
    names = {p.name for p in qual.iterdir()}
    stems = [f"{kind}_median_R{R}" for R in ex.R_VALUES for kind in ("methods", "perturb")]
    stems += ["methods_worst_R8", "perturb_worst_R8"]
    assert names == {f"{s}{ext}" for s in stems for ext in (".npz", ".json")}

    # the check printed for every perturbation case: SSIM now == SSIM in the cache, to the digits shown
    checks = re.findall(r"(\S+) check: SSIM now ([\d.]+), in the evaluation cache ([\d.]+)", log)
    assert len(checks) == len(ex.R_VALUES) + 1
    assert all(now == cached for _, now, cached in checks), checks

    # every image saved for the figures scores exactly as in the evaluation tables
    ids = sorted(p.stem for p in project["paths"])
    donor_of = {ids[i]: ids[j] for i, j in enumerate(ex.derangement(len(ids)))}      # run_split's pairing
    for stem in stems:
        meta = json.loads((qual / f"{stem}.json").read_text())
        sid, sl, R, m = meta["scan_id"], meta["slice"], meta["R"], meta["metrics"]
        assert m["modl_t2"]["ssim"] == pytest.approx(_cached(slices, sid, sl, R, "modl_t2", "none").ssim, abs=1e-5)
        if stem.startswith("methods"):
            assert m["modl_t1"]["ssim"] == pytest.approx(
                _cached(slices, sid, sl, R, "modl_t1", "aligned_avg").ssim, abs=1e-5)
            assert m["zero_filled"]["ssim"] == pytest.approx(
                _cached(slices, sid, sl, R, "zero_filled", "none").ssim, abs=1e-6)
            continue
        assert meta["donor"] == donor_of[sid]
        arr = np.load(qual / f"{stem}.npz")
        for v in report.PERTURB:
            name = v.setting if v.size == 0 else f"{v.setting}_{v.size:g}"
            assert {f"t1_{name}", f"guide_{name}"} <= set(arr.files)
            assert m[f"t1_{name}"]["ssim"] == pytest.approx(
                _cached(slices, sid, sl, R, "modl_t1", v.setting, v.size).ssim, abs=1e-5), name

    # the median case is figure (a)'s slice; the worst case is the subject with the lowest R = 8 gain
    med = json.loads((qual / "methods_median_R8.json").read_text())
    assert (med["scan_id"], med["slice"]) == (project["pick"]["scan_id"], project["pick"]["slice"])
    g = project["gains"]
    g8 = g[(g.setting == "aligned_avg") & (g.R == 8) & (g.ref == "target")]
    worst = json.loads((qual / "methods_worst_R8.json").read_text())
    assert worst["scan_id"] == g8.sort_values("d_ssim").scan_id.iloc[0]
    # T1 matters for these models (otherwise the checks above would prove little)
    t1 = json.loads((qual / "perturb_median_R8.json").read_text())["metrics"]
    assert t1["t1_blank"]["ssim"] != pytest.approx(t1["t1_aligned_avg"]["ssim"], abs=1e-4)


def test_export_bundle(project, tmp_path):
    root = project["root"]
    z = report.export_bundle(root, out_zip=tmp_path / "bundle.zip")
    assert z == tmp_path / "bundle.zip"
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
        summary = pd.read_csv(zf.open("runs/runs_summary.csv"))
    runs = sorted(m.info["run"] for m in project["models"].values())
    expected = {"metrics/eval_main_summary_test.csv", "metrics/eval_paired_test.csv", "metrics/eval_e3_test.csv",
                "metrics/eval_gains_summary_test.csv", "metrics/classical_lambda.json",
                "metrics/eval_cache_test_fingerprint.json", "meta/alignment.csv", "meta/audit_summary.json",
                "meta/preprocess_log.csv", "meta/splits.csv", "figures/poster_panels_test/panels.json",
                "figures/report_qual_test/methods_worst_R8.npz", "runs/runs_summary.csv",
                *(f"runs/{r}_history.csv" for r in runs)}
    assert expected <= names
    assert not any(n.endswith(".pt") or n.startswith("metrics/eval_cache_test/") for n in names)  # no weights, no cache

    assert sorted(summary.run) == runs
    for r in summary.itertuples():
        m = next(m for m in project["models"].values() if m.info["run"] == r.run)
        assert r.n_weights == m.info["params"] and r.best_epoch == 1 and r.epochs_done == 2
        assert r.lam_best == pytest.approx(m.info["lam"]) and r.minutes_total == pytest.approx(3.0)
        assert json.loads(r.cfg)["R"] == m.cfg.R

    # metric files over max_mb are left out, the rest is unchanged
    with zipfile.ZipFile(report.export_bundle(root, out_zip=tmp_path / "small.zip", max_mb=1e-9)) as zf:
        small = set(zf.namelist())
    assert not any(n.startswith("metrics/") and n.endswith((".csv", ".json")) and "fingerprint" not in n
                   for n in small)
    assert "metrics/eval_cache_test_fingerprint.json" in small and "runs/runs_summary.csv" in small


def test_report_scripts_run_on_the_bundle(project, tmp_path):
    """report/make_tables.py, make_figures.py and report_numbers.py on an unzipped
    bundle, as in the README (outputs to tmp_path: the committed files are not touched)."""
    z = report.export_bundle(project["root"], out_zip=tmp_path / "report_bundle.zip")
    bundle = tmp_path / "report_bundle"
    with zipfile.ZipFile(z) as zf:
        zf.extractall(bundle)

    def run(script, out):
        r = subprocess.run([sys.executable, str(REPO / "report" / script), "--root", str(bundle), "--out", str(out)],
                           capture_output=True, text=True, cwd=REPO, env=dict(os.environ, MPLBACKEND="Agg"))
        assert r.returncode == 0, r.stderr[-3000:]
        return r.stdout

    run("make_tables.py", tmp_path / "tab")
    paired = pd.read_csv(bundle / "metrics" / "eval_paired_test.csv")
    d12 = paired[(paired.ref == "target") & (paired.R == 12) & (paired.metric == "ssim")].diff_mean.iloc[0]
    tab = (tmp_path / "tab" / "paired.tex").read_text()
    assert f"2-rep. & 12 & ${d12:+.3f}$" in tab and "5-rep. & 4 &" in tab
    assert r"\label{tab:main}" in (tmp_path / "tab" / "main.tex").read_text()

    stdout = run("report_numbers.py", tmp_path / "numbers.txt")
    lines = (tmp_path / "numbers.txt").read_text().splitlines()
    assert lines == stdout.splitlines()
    assert any(x.startswith(f"[4.2] R=12: dSSIM {d12:+.4f}") for x in lines)
    assert lines[-1].startswith("[Fig. 7] worst-subject slice SSIM")

    run("make_figures.py", tmp_path / "fig")
    figs = ("fig_methods_R8", "fig_quant", "fig_err_vs_R", "fig_robust", "fig_perturb_R8", "fig_failure")
    assert {p.name for p in (tmp_path / "fig").iterdir()} == {f"{f}{e}" for f in figs for e in (".pdf", ".png")}
