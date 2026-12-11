"""Checks of the classical baselines (notebook 03): forward model, FISTA-TV, metrics, evaluation protocol.

Run from the repo root:  python -m pytest tests -q
"""

import shutil

import h5py
import numpy as np
import pytest
import torch

from t1t2 import evaluate, metrics, recon
from t1t2.fft import fft2c as np_fft2c, kspace_to_rss
from t1t2.m4raw import index_files, subject_files
from t1t2.preprocess import process_subject

from tests.synth import make_dataset

torch.manual_seed(0)


def _crandn(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


@pytest.fixture(scope="module")
def processed_val(tmp_path_factory):
    """One synthetic val subject (3 reps, 2 slices) run through notebook 02's code."""
    raw = tmp_path_factory.mktemp("raw")
    make_dataset(raw, subjects={"val": ["2022020101"]}, n_slices=2)
    idx = index_files(raw)
    out = tmp_path_factory.mktemp("processed") / "2022020101.h5"
    process_subject(subject_files(idx, "2022020101"), out, "2022020101", "val")
    return out


# --------------------------------------------------------------------------
# forward model
# --------------------------------------------------------------------------
def test_torch_fft_matches_numpy():
    x = _crandn(2, 3, 16, 12)
    assert np.allclose(recon.fft2c(x).numpy(), np_fft2c(x.numpy()), atol=1e-5)
    assert torch.allclose(recon.ifft2c(recon.fft2c(x)), x, atol=1e-5)


def test_grad_adjoint():
    x, p = _crandn(3, 9, 7), _crandn(2, 3, 9, 7)
    lhs = torch.vdot(recon.grad2d(x).flatten(), p.flatten())
    rhs = torch.vdot(x.flatten(), recon.grad2d_adj(p).flatten())
    assert torch.allclose(lhs, rhs, rtol=1e-4)


def test_sense_adjoint_and_norm():
    maps = _crandn(2, 4, 16, 16)
    maps = maps / torch.sqrt((maps.abs() ** 2).sum(1, keepdim=True))    # sum_c |S|^2 = 1
    mask = torch.zeros(16, dtype=torch.bool)
    mask[::3] = True
    op = recon.SenseOp(maps, mask)
    x, y = _crandn(2, 16, 16), _crandn(2, 4, 16, 16)
    assert torch.allclose(torch.vdot(op.forward(x).flatten(), y.flatten()),
                          torch.vdot(x.flatten(), op.adjoint(y).flatten()), rtol=1e-4)
    assert abs(op.lipschitz() - 1) < 1e-5
    v = _crandn(2, 16, 16)                                              # power iteration
    for _ in range(50):
        v = op.normal(v)
        v = v / v.norm()
    assert op.normal(v).norm() <= 1 + 1e-4
    # extra leading dim (one image per lambda) broadcasts against the maps
    assert op.forward(_crandn(5, 2, 16, 16)).shape == (5, 2, 4, 16, 16)


def test_tv_prox_decreases_objective():
    b = _crandn(2, 32, 32)
    mu = 0.3
    x, _ = recon.tv_prox(b, mu, n_iter=50)
    f = lambda z: 0.5 * (z - b).abs().pow(2).sum() + mu * recon.tv(z).sum()
    assert f(x) < f(b)
    assert recon.tv(x).sum() < recon.tv(b).sum()
    x0, _ = recon.tv_prox(b, 1e-6, n_iter=5)                          # mu -> 0 returns b
    assert torch.allclose(x0, b, atol=1e-4)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def test_metrics():
    rng = np.random.default_rng(0)
    t = rng.random((64, 64)).astype(np.float32) + 1
    m = np.zeros((64, 64), bool)
    m[16:48, 16:48] = True
    perfect = metrics.slice_metrics(t, t, m)
    assert perfect["ssim"] == pytest.approx(1) and perfect["nrmse"] == 0 and perfect["psnr"] == np.inf
    noisy = t + 0.1 * rng.standard_normal(t.shape).astype(np.float32)
    a = metrics.slice_metrics(noisy, t, m)
    b = metrics.slice_metrics(7 * noisy, 7 * t, m)                    # common scale: no change
    for k in metrics.METRICS:
        assert a[k] == pytest.approx(b[k], rel=1e-5)
    outside = noisy.copy()
    outside[~m] = 0                                                   # errors outside the mask
    c = metrics.slice_metrics(outside, t, m)                          # do not count for NRMSE / PSNR
    assert c["nrmse"] == pytest.approx(a["nrmse"]) and c["psnr"] == pytest.approx(a["psnr"])
    assert metrics.nrmse(noisy, t, m) == pytest.approx(
        np.linalg.norm((noisy - t)[m]) / np.linalg.norm(t[m]))
    assert np.isnan(metrics.slice_metrics(t, t, np.zeros_like(m))["ssim"])


# --------------------------------------------------------------------------
# evaluation protocol + baselines on a processed (synthetic) subject
# --------------------------------------------------------------------------
def test_reference():
    img = np.arange(6 * 2 * 1 * 1, dtype=np.float32).reshape(6, 2, 1, 1)   # 6 reps, as in test
    assert np.allclose(evaluate.reference(img[:3], 0), img[1:3].mean(0))
    assert np.allclose(evaluate.reference(img[:3], 1), img[[0, 2]].mean(0))
    assert np.allclose(evaluate.reference(img[:3], 2, n_ref=1), img[0])
    assert np.allclose(evaluate.reference(img, 0), img[[1, 2]].mean(0))            # default N_REF = 2
    assert np.allclose(evaluate.reference(img, 0, n_ref=None), img[1:].mean(0))    # all others


def test_case_normalisation(processed_val):
    sub = evaluate.load_subject(processed_val, rep=0)
    case = evaluate.undersample(sub, R=4, kind="equi")
    assert case["kspace"].shape == (2, 4, 256, 256) and case["target"].shape == (2, 256, 256)
    assert case["mask"].sum() == round(195 / 4)
    assert not case["kspace"][..., ~case["mask"]].any()               # only sampled lines
    # scale = 99th pct of the zero-filled RSS of the input (unchanged in v0.2)
    zf_rss = kspace_to_rss(case["kspace"])
    assert np.allclose(np.percentile(zf_rss.reshape(2, -1), 99, axis=1), 1, atol=1e-3)
    assert np.allclose(case["target"] * case["scale"][:, None, None], sub["target"], rtol=1e-5)
    # references: magnitude means of t2_sense (SENSE), 2 other reps; all others on val = same
    assert np.allclose(sub["target"], sub["t2_sense"][1:].mean(0))
    assert np.allclose(sub["target_all"], sub["target"])
    assert np.allclose(case["full_single_rep"] * case["scale"][:, None, None], sub["t2_sense"][0], rtol=1e-5)
    # zero-filled baseline = |A^H y|; the torch code matches the numpy one
    zf_t = recon.zero_filled_sense(torch.from_numpy(case["kspace"]), torch.from_numpy(case["maps"])).numpy()
    assert np.allclose(zf_t, case["zf"], atol=1e-4)
    op = recon.SenseOp(torch.from_numpy(case["maps"]), torch.from_numpy(case["mask"]))
    assert np.allclose(op.adjoint(torch.from_numpy(case["kspace"])).abs().numpy(), case["zf"], atol=1e-4)
    # random masks: seed from MASK_SEEDS[split] unless given
    rand = evaluate.undersample(sub, R=4, kind="rand")
    assert rand["seed"] == evaluate.MASK_SEEDS["val"] == 999
    assert (rand["mask"] == evaluate.make_mask(sub["pe_acquired"], 4, "rand", 999)).all()
    assert rand["mask"].sum() == case["mask"].sum() and (rand["mask"] != case["mask"]).any()
    assert evaluate.undersample(sub, R=4, kind="rand", seed=0)["seed"] == 0
    assert case["seed"] is None                                       # equispaced: no seed


def test_score_refs(processed_val):
    sub = evaluate.load_subject(processed_val, rep=1, n_ref=1)
    case = evaluate.undersample(sub, R=4)
    assert np.allclose(sub["target"], sub["t2_sense"][0])            # first other rep only
    assert np.allclose(sub["target_all"], sub["t2_sense"][[0, 2]].mean(0))
    a = evaluate.score(case["zf"], case, method="zero_filled")
    b = evaluate.score(case["zf"], case, ref="target_all", method="zero_filled")
    assert a[0]["ref"] == "target" and b[0]["ref"] == "target_all" and a[0]["ssim"] != b[0]["ssim"]
    with pytest.raises(ValueError):
        evaluate.score(case["zf"], case, ref="t2_rss")


def test_fista_tv_beats_zero_filled(processed_val):
    sub = evaluate.load_subject(processed_val, rep=0)
    case = evaluate.undersample(sub, R=4, kind="equi")
    rows_zf = evaluate.score(case["zf"], case, method="zero_filled")
    lams = [1e-3, 1e-2]
    preds = recon.fista_tv_case(case, lams, n_iter=40, n_inner=5)
    assert preds.shape == (2, 2, 256, 256)
    single = recon.fista_tv_case(case, lams[1], n_iter=40, n_inner=5)  # batched == one at a time
    assert np.allclose(single, preds[1], atol=1e-3 * preds[1].max())
    rows_tv = evaluate.score(preds[1], case, method="fista_tv", lam=lams[1])
    assert {"scan_id", "split", "rep", "mask", "R", "ref", "slice", "method", "lam"} <= set(rows_tv[0])
    assert rows_tv[0]["scan_id"] == "2022020101" and rows_tv[0]["split"] == "val"
    mean = lambda rows, k: np.mean([r[k] for r in rows])
    assert mean(rows_tv, "ssim") > mean(rows_zf, "ssim") + 0.05
    assert mean(rows_tv, "nrmse") < mean(rows_zf, "nrmse")
    assert mean(rows_tv, "psnr") > mean(rows_zf, "psnr")


def test_fista_objective_is_monotone(processed_val):
    case = evaluate.undersample(evaluate.load_subject(processed_val, rep=0, slices=[0]), R=6)
    y, maps, mask = (recon.to_torch(case[k], "cpu") for k in ("kspace", "maps", "mask"))
    op, lams = recon.SenseOp(maps, mask), [1e-2, 1e-1]
    f0 = recon.objective(op, op.adjoint(y).expand(2, -1, -1, -1), y, lams).numpy()
    final = {}
    for monotone in (True, False):
        hist = []
        recon.fista_tv(y, maps, mask, lams, n_iter=40, n_inner=3, monotone=monotone,
                       callback=lambda k, x: hist.append(recon.objective(op, x, y, lams).numpy()))
        hist = np.array(hist)
        final[monotone] = hist[-1]
        if monotone:                                   # never goes up (MFISTA)
            assert (hist[-1] < f0).all()
            assert (np.diff(hist, axis=0) <= 1e-5 * hist[:-1]).all()
    assert (final[True] <= final[False] * (1 + 1e-5)).all()   # inexact prox: plain FISTA drifts


def test_check_subject_file(processed_val, tmp_path):
    assert evaluate.check_subject_file(processed_val) == []
    bad = tmp_path / "bad.h5"
    shutil.copy(processed_val, bad)
    with h5py.File(bad, "a") as f:
        f.attrs["n_acs"] = 16
        del f["t1_rep1"]
    assert any("missing" in p for p in evaluate.check_subject_file(bad))
    shutil.copy(processed_val, bad)
    with h5py.File(bad, "a") as f:
        f.attrs["n_acs"] = 16
    assert any("n_acs=16" in p for p in evaluate.check_subject_file(bad))
    assert evaluate.check_subject_file(tmp_path / "nope.h5")[0].startswith("cannot open")
    shutil.copy(processed_val, bad)                                   # a pre-0.2 file
    with h5py.File(bad, "a") as f:
        del f["t2_sense"]
    assert any("add_t2_sense" in p for p in evaluate.check_subject_file(bad))


def test_fista_convergence_check(processed_val):
    from t1t2 import checks
    case = evaluate.undersample(evaluate.load_subject(processed_val, rep=0), R=8)
    out = checks.fista_convergence(case, 1e-2, n_iter=10, n_inner=3, sl=slice(0, 1))
    assert out["R"] == 8 and out["gap_at_n_iter"] >= 0        # monotone FISTA
    assert out["ssim_change"] == pytest.approx(out["ssim_at_2n_iter"] - out["ssim_at_n_iter"])
