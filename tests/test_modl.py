"""Checks of t1t2.modl on a tiny synthetic project folder (CPU).

Run from the repo root:  python -m pytest tests -q
"""

from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest
import torch

from t1t2 import evaluate, modl
from t1t2.m4raw import index_files, subject_files
from t1t2.preprocess import process_subject

from tests.synth import make_dataset

SUBJECTS = {"train": ["2022010101", "2022010102"], "val": ["2022020101"]}


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    """<root>/meta/splits.csv + <root>/processed/<split>/<id>.h5, 2 slices per subject."""
    raw = tmp_path_factory.mktemp("raw")
    make_dataset(raw, subjects=SUBJECTS, n_slices=2)
    idx = index_files(raw)
    out = tmp_path_factory.mktemp("t1t2")
    rows = []
    for split, ids in SUBJECTS.items():
        for scan_id in ids:
            process_subject(subject_files(idx, scan_id), out / "processed" / split / f"{scan_id}.h5",
                            scan_id, split)
            rows.append(dict(scan_id=scan_id, split=split, usable=True))
    (out / "meta").mkdir()
    pd.DataFrame(rows).to_csv(out / "meta" / "splits.csv", index=False)
    return out


def tiny(**kw):
    """A small, fast configuration for CPU tests."""
    base = dict(K=1, cg_iters=2, base=8, batch_size=2, items_per_load=6, epochs=2, num_workers=0)
    return modl.Cfg(**{**base, **kw})


def test_model_size_and_run_names_match_the_report():
    assert modl.count_params(modl.build_net(modl.Cfg())) == 467_555
    assert modl.count_params(modl.build_net(modl.Cfg(use_t1=True))) == 467_843
    assert modl.Cfg().run_name == "t2_only_R6_s0" and modl.Cfg(use_t1=True).method == "modl_t1"
    # the checkpoint folders of the six report runs (runs/<run_name>/ on Drive)
    names = {modl.Cfg(use_t1=t, R=R).run_name for t in (False, True) for R in (4, 8, 12)}
    assert names == {f"{tag}_R{R}_s0" for tag in ("t2_only", "t1_assisted") for R in (4, 8, 12)}


def test_train_item_matches_evaluate(root):
    cfg = tiny()
    ds = modl.TrainScans(root, cfg)
    assert len(ds) == 2 * 3                                     # subjects x input reps
    item = ds[1]
    path, rep = ds.items[1]
    sub = evaluate.load_subject(path, rep=rep, aligned="full")
    case = evaluate.undersample(sub, cfg.R)
    assert item["kspace"].shape == (2, 4, 256, 256) and item["mask"].shape == (2, 256)
    assert np.allclose(item["target"].numpy(), case["target"])  # SENSE reference, same normalisation
    assert np.allclose(item["t1"].numpy(), case["t1"])
    assert rep == 1 and np.allclose(sub["target"], sub["t2_sense"][[0, 2]].mean(0))


def test_gates(root):
    out = modl.run_gates(tiny(use_t1=True), modl.TrainScans(root, tiny()), "cpu")
    assert out["adjoint_error"] < 1e-4
    assert abs(out["sum_S2_in_head"] - 1) < 1e-2
    assert out["cg_residual_30"] < out["cg_residual_6"] < out["cg_residual_0"] == 1
    assert out["K0_equals_AHy"] and out["untrained_K1_equals_cg"]


def test_loader_order_is_reproducible(root):
    cfg = tiny()
    ds = modl.TrainScans(root, cfg)
    order = lambda ep: [(s, int(r)) for b in modl.make_loader(ds, cfg, ep)
                        for s, r in zip(b["scan_id"], b["rep"])]
    assert order(0) == order(0)
    assert sorted(order(0)) == sorted((p.stem, r) for p, r in ds.items)   # nothing dropped
    assert any(order(e) != order(0) for e in (1, 2, 3))


def test_untrained_t1_and_t2_models_agree(root):
    """At initialisation the T1 channel has no effect (the last conv is zero)."""
    case = modl.eval_case(modl.subject_paths(root, "val")[0], tiny())
    torch.manual_seed(0)
    a, _ = modl.predict(modl.build_net(tiny()), case, tiny(), "cpu")
    b, _ = modl.predict(modl.build_net(tiny(use_t1=True)), case, tiny(use_t1=True), "cpu")
    assert np.allclose(a, b, atol=1e-5)


def test_train_resume_evaluate(root, tmp_path):
    cfg = tiny(use_t1=True)
    modl.seed_everything(cfg.seed)
    ds, val = modl.TrainScans(root, cfg), modl.subject_paths(root, "val")
    hist = modl.train(modl.build_net(cfg), cfg, ds, val, tmp_path / cfg.run_name, "cpu")
    assert list(hist.epoch) == [0, 1] and {"train_l1", "lam", "ssim", "psnr", "nrmse"} <= set(hist)
    assert (tmp_path / cfg.run_name / "best.pt").exists() and (tmp_path / cfg.run_name / "last.pt").exists()
    again = modl.train(modl.build_net(cfg), cfg, ds, val, tmp_path / cfg.run_name, "cpu")
    assert len(again) == 2                                      # resumed after the last epoch
    with pytest.raises(ValueError, match="different cfg"):
        modl.train(modl.build_net(tiny(use_t1=True, lr=1e-3)), tiny(use_t1=True, lr=1e-3), ds, val,
                   tmp_path / cfg.run_name, "cpu")

    net, cfg2 = modl.load_run(tmp_path / cfg.run_name, "cpu")
    assert asdict(cfg2) == asdict(cfg)
    best = torch.load(tmp_path / cfg.run_name / "best.pt", weights_only=False)
    assert best["val"]["ssim"] == pytest.approx(hist.ssim.max())

    rows = modl.evaluate_split(net, cfg2, val, "cpu", refs=("target", "target_all"))
    df = pd.read_csv(modl.save_rows(rows, tmp_path / "m.csv"), dtype={"scan_id": str})
    assert list(df.columns) == modl.CSV_COLUMNS
    assert set(df.method) == {"modl_t1"} and set(df.ref) == {"target", "target_all"}
    assert df.lam.iloc[0] == pytest.approx(net.lam.item()) and (df.n_iter == cfg.K).all()
    ref = modl.reference_rows(cfg2, val)
    assert {r["method"] for r in ref} == {"zero_filled", "full_single_rep"}
    table = modl.summarize(rows + ref)
    assert ("val", "target", "modl_t1") in table.index


def _drop_t2_sense(path):
    import h5py
    with h5py.File(path, "a") as f:
        del f["t2_sense"]


def test_prepare_data_full_recopies_and_checks(root, tmp_path, capsys):
    import os
    import shutil
    import time
    shared, local = tmp_path / "drive", tmp_path / "local"
    shutil.copytree(root, shared)
    old = time.time() - 1000                                           # Drive files: written long ago
    for p in shared.rglob("*"):
        os.utime(p, (old, old))
    staged = modl.prepare_data(False, shared, local)
    assert staged == local / "t1t2_full" and not modl.missing_t2_sense(staged)
    assert not (staged / "processed" / "test").exists()                 # test is never copied
    capsys.readouterr()
    modl.prepare_data(False, shared, local)
    assert "0 files copied" in capsys.readouterr().out                  # rerun: nothing to copy
    # a stale local copy is replaced even when its size is unchanged
    # (HDF5 does not shrink when a dataset is removed)
    stale = staged / "processed" / "val" / "2022020101.h5"
    size = stale.stat().st_size
    _drop_t2_sense(stale)
    assert stale.stat().st_size == size and modl.missing_t2_sense(staged) == [stale]
    modl.prepare_data(False, shared, local)
    assert "1 files copied" in capsys.readouterr().out
    assert not modl.missing_t2_sense(staged)
    # an out-of-date Drive file stops staging before any training
    _drop_t2_sense(shared / "processed" / "train" / "2022010102.h5")
    with pytest.raises(RuntimeError, match="1 staged files have no t2_sense.*train/2022010102"):
        modl.prepare_data(False, shared, local)


def test_prepare_data_mini_replaces_old_extraction(root, tmp_path):
    import shutil
    import tarfile
    shared, local = tmp_path / "drive", tmp_path / "local"
    shutil.copytree(root, shared / "t1t2_mini")
    with tarfile.open(shared / "t1t2_mini.tar", "w") as tar:
        tar.add(shared / "t1t2_mini", arcname="t1t2_mini")
    staged = modl.prepare_data(True, shared, local)
    _drop_t2_sense(staged / "processed" / "train" / "2022010101.h5")    # extracted from an older tar
    assert modl.missing_t2_sense(staged)
    assert not modl.missing_t2_sense(modl.prepare_data(True, shared, local))   # re-extracted
    with tarfile.open(shared / "t1t2_mini.tar", "w") as tar:            # the tar itself is old
        _drop_t2_sense(shared / "t1t2_mini" / "processed" / "val" / "2022020101.h5")
        tar.add(shared / "t1t2_mini", arcname="t1t2_mini")
    shutil.rmtree(staged)
    with pytest.raises(RuntimeError, match="t1t2_mini.tar"):
        modl.prepare_data(True, shared, local)
