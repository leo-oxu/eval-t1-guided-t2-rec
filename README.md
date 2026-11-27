# eval-t1-guided-t2-rec

Does a fully sampled T1 scan help reconstruct a fast, noisy, undersampled T2 scan at low field (0.3 T, M4Raw)? See [the project plan](T1-Assisted%20T2%20Reconstruction%20Project%20Plan.md).

## How the project is organised

Everything runs in Google Colab. The notebooks in `notebooks/` are the only things you run; the reusable code they share lives in the `t1t2/` package, so every notebook uses the same forward model, masks, alignment and metrics.

| # | Notebook | What it does | Runtime | Status |
| --- | --- | --- | --- | --- |
| 01 | `01_data_audit` | Download M4Raw, check zero-padded lines, FFT convention, split, T1–T2 shift | CPU | ready |
| 02 | `02_preprocess` | Coil maps, masks, references, T1 guide, alignment → one file per subject | GPU | ready |
| 03 | `03_classical_baselines` | Zero-filled and FISTA-TV at every R, λ tuned on validation, metric code | GPU | ready |
| 04 | `04_train` | One training notebook for every learned model, driven by a config cell | GPU | to do |
| 05 | `05_evaluate_main` | Test-set runs for E1 and E2 | GPU | to do |
| 06 | `06_robustness` | E3–E6: misaligned, wrong, blank or noisy T1 | GPU | to do |
| 07 | `07_figures_stats` | Wilcoxon tests, all figures and tables | CPU | to do |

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
| [`t1t2/evaluate.py`](t1t2/evaluate.py) | input = one T2 repetition; target = mean RSS of the other repetitions; per-slice normalisation by the 99th percentile of the zero-filled input (no leakage); masks; ACS-aligned T1 |
| [`t1t2/metrics.py`](t1t2/metrics.py) | SSIM / PSNR / NRMSE inside the head mask, per slice, with fixed settings (7×7 window, data range = target max in the mask) |
| [`t1t2/recon.py`](t1t2/recon.py) | the 4-coil forward model `A = M F S` in PyTorch (`SenseOp`), zero-filled RSS, FISTA-TV |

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

## Tests

`python -m pytest tests -q` checks the data pipeline (`tests/test_core.py`) and the Week 2 code: forward model, FISTA-TV, metrics and the evaluation protocol (`tests/test_baselines.py`), on a small synthetic dataset in the M4Raw file format (`tests/synth.py`).
