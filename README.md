# eval-t1-guided-t2-rec

Does a fully sampled T1 scan help reconstruct a fast, noisy, undersampled T2 scan at low field (0.3 T, M4Raw)?
## How the project is organised

Everything runs in Google Colab. The notebooks in `notebooks/` are the only things you run; the reusable code they share lives in the `t1t2/` package, so every notebook uses the same forward model, masks, alignment and metrics.

| # | Notebook | What it does | Runtime | Status |
| --- | --- | --- | --- | --- |
| 01 | `01_data_audit` | Download M4Raw, check zero-padded lines, FFT convention, split, T1–T2 shift | CPU | ready |
| 02 | `02_preprocess` | Coil maps, masks, references, T1 guide, alignment → one file per subject | GPU | ready |
| 03 | `03_classical_baselines` | Zero-filled and FISTA-TV at every R, λ tuned on validation, metric code | GPU | ready |
| 03b | `03b_scale_check` | Diagnostics behind the reference choice: RSS vs SENSE scale, phase stability across repetitions (val only) | CPU | ready |
| 04 | `T2_only`, `T1_assisted` | MoDL without / with T1; generated from one template, differ only in `USE_T1`; code in `t1t2/modl.py` | GPU | ready |
| 04 | `04_evaluate` | Scores the frozen models, no training: E1 main table, E2 paired T1 vs T2-only (Wilcoxon), E3 misaligned T1 (shifts -2 to 4 px, rotations, adjacent slice), E4 blank / wrong-subject T1, E5 single-rep T1, alignment diagnostic (validation only), figures (PNG + PDF), figure (a)'s panels as separate full-resolution images for the poster (`figures/poster_panels_<split>/`); validation by default, test with `RUN_TEST = True`; code in `t1t2/experiments.py` | GPU | ready |

Notebooks never pass data to each other directly. Each reads and writes files in one Drive folder, so any of them can be re-run after a disconnect.

## Running a notebook

1. Open it in Colab from GitHub: `https://colab.research.google.com/github/leo-oxu/eval-t1-guided-t2-rec/blob/main/notebooks/<name>.ipynb`
2. Run the setup cell. It mounts Drive, pulls the latest code and makes `t1t2` importable.
3. Leave `SMOKE = True` for a first trial (3 validation subjects, outputs under `smoke/`), then set it to `False` for the real run.

If you edit a file in `t1t2/` inside Colab, commit and push it before the session ends, or the change is lost.

## Drive layout

```
MyDrive/t1t2/
├── raw_zips/      M4Raw zips cached from Zenodo (about 21 GB; can be deleted after notebook 02)
├── meta/          manifest.csv, splits.csv, alignment.csv, masks.npz, audit_summary.json
├── processed/     <split>/<scan_id>.h5, one per subject (about 35 GB in total)
├── runs/          <run_name>/ checkpoints and logs
├── metrics/       per-slice metric CSVs, e.g. classical_val.csv, classical_lambda.json
├── figures/
├── t1t2_mini/     small copy of processed/ and meta/ (3 train, 1 val, 1 test subject) for testing a pipeline
├── t1t2_mini.tar  the same, as one file (about 1 GB)
└── smoke/         the same folders, for SMOKE = True runs
```

Leo owns the shared `t1t2/` folder; Jackie mounts it through a shortcut in his own My Drive, which uses none of his storage.

**Training on this data:** see [t1t2/README.md](t1t2/README.md) for the file format, the subject lists, the mini copy and the cell that sets `DATA_ROOT`.

## Evaluation protocol (Week 2 onwards)

Every method is scored the same way, so its rows can be stacked with the classical baselines in `metrics/classical_val.csv`. The rules live in code, not in each notebook:

| Module | What it fixes |
| --- | --- |
| [`t1t2/evaluate.py`](t1t2/evaluate.py) | input = one T2 repetition; target = magnitude mean of the SENSE-combined images (`t2_sense`) of 2 other repetitions (`target_all`: all others); zero-filled baseline = \|Aᴴy\|; noise reference `full_single_rep` = `t2_sense` of the input repetition; per-slice normalisation by the 99th percentile of the zero-filled RSS of the input (no leakage); masks (random-mask seeds 999 val / 1234 test); ACS-aligned T1 |
| [`t1t2/metrics.py`](t1t2/metrics.py) | SSIM / PSNR / NRMSE inside the head mask, per slice, with fixed settings (7×7 window, data range = target max in the mask) |
| [`t1t2/recon.py`](t1t2/recon.py) | the 4-coil forward model `A = M F S` in PyTorch (`SenseOp`), zero-filled \|Aᴴy\|, FISTA-TV |
| [`t1t2/modl.py`](t1t2/modl.py) | MoDL with or without T1: config, dataset (built by `evaluate`), training with resume, evaluation rows in the `classical_val.csv` format |
| [`t1t2/experiments.py`](t1t2/experiments.py) | notebook `04_evaluate`: T1 perturbations (shift, rotation, adjacent slice, blank, other subject, single repetition), one pass of every frozen model per subject (cached; new settings are added without recomputing), main / paired / gain tables, bootstrap CIs, the example-slice rule, alignment diagnostic, figures, poster panels |

Scoring a model on one subject:

```python
from t1t2 import evaluate

sub = evaluate.load_subject(path, rep=0)                  # read once
for R in (4, 6, 8, 10):
    case = evaluate.undersample(sub, R, kind="equi")      # case["kspace"], ["maps"], ["mask"], ["t1"], ["zf"], ...
    pred = model(case)                                    # [S, 256, 256] magnitude, in the same normalised units
    rows += evaluate.score(pred, case, method="modl_t1")  # one dict per slice
```

Use the same subjects, `rep=0` and the same masks as notebook 03. To pass the Week 3 checkpoint, MoDL must clearly beat FISTA-TV in `metrics/classical_summary.csv`.

**Why SENSE references (code version 0.2).** On the 30 validation subjects RSS was 23% brighter than the SENSE combination in the darkest third of the head but only 2% in the brightest (noise bias), and the repetitions are not phase-stable (median phase difference ≈ 90°), so references are magnitude means of SENSE images. Results made with the earlier RSS references belong in `metrics/archive_rss/`.

## Tests

`python -m pytest tests -q` checks the data pipeline (`tests/test_core.py`), the Week 2 code: forward model, FISTA-TV, metrics and the evaluation protocol (`tests/test_baselines.py`), MoDL (`tests/test_modl.py`) and the evaluation of the frozen models (`tests/test_experiments.py`), on a small synthetic dataset in the M4Raw file format (`tests/synth.py`).
