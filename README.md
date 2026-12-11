# When does T1 help? T1-guided reconstruction of undersampled low-field T2 MRI

Code for our CSC2529 (Computational Imaging) project. Report: [`report/paper/main.pdf`](report/paper/main.pdf).
Poster: [`report/poster.pdf`](report/poster.pdf) (made before the R = 12 runs, so it shows R = 4 and 8 only).

Low-field MRI is affordable but noisy, so T2-weighted scans are averaged over several repetitions and take long.
A fully sampled T1 scan of the same head is usually acquired in the same session and could guide a faster,
undersampled T2 scan. We train the same unrolled network ([MoDL](#citation)) twice, without and with T1 as an
extra input channel (467,555 vs 467,843 parameters), on raw 4-coil k-space from the 0.3 T
[M4Raw](#citation) dataset. A single noisy T2 repetition is undersampled at R = 4, 8 and 12, and T1 is aligned
using only the 12 auto-calibration lines. On the 25 held-out test subjects, **T1 improves SSIM by +0.006, +0.047
and +0.112 at R = 4, 8 and 12** (the last two significant: Wilcoxon p = 2.2·10⁻⁵ and 4.2·10⁻⁷). The gain is lost
after a 1–2 px shift of T1 along phase encoding, becomes a loss with a blank or wrong-subject T1, and shrinks in
subjects whose T1–T2 shift varies from slice to slice (head motion).

| R (lines of 195) | MoDL T2-only SSIM | MoDL + T1 SSIM | ΔSSIM (mean ± std) | subjects improved | Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| 4 (49) | 0.748 | 0.754 | +0.006 ± 0.014 | 18 / 25 | 0.052 |
| 8 (24) | 0.640 | 0.687 | +0.047 ± 0.039 | 22 / 25 | 2.2·10⁻⁵ |
| 12 (16) | 0.539 | 0.650 | +0.112 ± 0.058 | 23 / 25 | 4.2·10⁻⁷ |

(Test set, reference = SENSE magnitude averaged over two other repetitions; Tables 1 and 2 of the report.)

## Contents

- [Repository structure](#repository-structure)
- [Prerequisites and installation](#prerequisites-and-installation)
- [Three ways to run](#three-ways-to-run): tests only · rebuild the report from our results · full pipeline
- [Reproducing the report](#reproducing-the-report): which code makes each table, figure and number
- [Evaluation protocol](#evaluation-protocol)
- [Data split, test-set rules and Drive layout](#data-split-test-set-rules-and-drive-layout)
- [Authors and citation](#authors-and-citation)

## Repository structure

The notebooks are the only things you run for the pipeline. They contain no logic of their own: every cell calls
the `t1t2` package, so every experiment uses the same forward model, masks, alignment and metrics.

```
eval-t1-guided-t2-rec/
├── README.md                       this file
├── requirements.txt                Python dependencies (lower bounds; Colab ships all but sigpy)
├── notebooks/                      the pipeline, run in this order on Google Colab
│   ├── 01_data_audit.ipynb         download M4Raw; check acquired lines, FFT convention, split, T1-T2 shift, phase stability
│   ├── 02_preprocess.ipynb         coil maps, T1 guide, alignment -> one compact file per subject; mini copy
│   ├── 03_classical_baselines.ipynb  zero-filled and FISTA-TV at every R, lambda tuned on validation
│   ├── 03b_scale_check.ipynb       optional diagnostic behind the reference choice (RSS vs SENSE, phase stability)
│   ├── T2_only.ipynb               train MoDL without T1 (one run per R)
│   ├── T1_assisted.ipynb           train MoDL with T1 (identical to T2_only except USE_T1)
│   └── 04_evaluate.ipynb           score the frozen models (E1-E5), figures, report images, report bundle
├── t1t2/                           the shared package (each module's docstring says which notebook uses it)
│   ├── README.md                   data guide: processed file format, loading, masks, subject lists
│   ├── splits/{train,val,test}.txt subject IDs of the official M4Raw split (128 / 30 / 25)
│   ├── paths.py                    Drive / local folders; smoke/ outputs for trial runs
│   ├── m4raw.py                    M4Raw download from Zenodo, file index, raw loading
│   ├── fft.py                      centred orthonormal 2D FFT (fastMRI convention), RSS
│   ├── masks.py                    1D equispaced / random undersampling masks on the acquired PE lines
│   ├── coils.py                    ESPIRiT coil maps from the 12 ACS lines, SENSE combination
│   ├── align.py                    T1 -> T2 sub-pixel translation from edge maps
│   ├── preprocess.py               raw files -> processed/<split>/<scan_id>.h5; read_subject
│   ├── add_t2_sense.py             one-off migration for processed files made before code version 0.2
│   ├── evaluate.py                 the evaluation protocol: input, reference, masks, normalisation, scoring
│   ├── metrics.py                  SSIM / PSNR / NRMSE inside the head mask, fixed settings
│   ├── recon.py                    forward model A = M F S (PyTorch), zero-filled, FISTA-TV
│   ├── checks.py                   diagnostics: RSS vs SENSE scale, phase stability, FISTA-TV convergence
│   ├── modl.py                     MoDL with or without T1: config, data, model, training, evaluation
│   ├── experiments.py              evaluation of the frozen models: E1-E5, statistics, figures
│   └── report.py                   images behind report Figs. 2, 4, 6, 7; the report bundle (zip)
├── tests/                          pytest suite on synthetic data in the M4Raw file format (CPU)
│   ├── synth.py                    tiny M4Raw-like dataset (Shepp-Logan phantom, 4 coils, known T1-T2 shift)
│   ├── test_core.py                FFT, masks, alignment, ESPIRiT, preprocessing, t2_sense migration
│   ├── test_baselines.py           forward model, FISTA-TV, metrics, evaluation protocol (notebook 03)
│   ├── test_modl.py                MoDL: data, model size, training, resume, evaluation
│   ├── test_experiments.py         notebook 04: perturbations, cache, tables, statistics, figures
│   └── test_report.py              report images, report bundle, report/ scripts on a synthetic bundle
└── report/
    ├── README.md                   which script makes which table, figure and number; building the PDF
    ├── make_tables.py              Tables 1-2 (LaTeX) from the metric CSVs
    ├── make_figures.py             Figs. 2-7 (PDF + PNG) from the result files
    ├── report_numbers.py           every number quoted in the text, tagged with its section
    ├── numbers.txt                 report_numbers.py's output for our final results
    ├── poster.pdf                  course poster (v5; R = 4 and 8, made before the R = 12 runs)
    └── paper/                      LaTeX source (CVPR template), tab/, fig/ and the compiled main.pdf
```

## Prerequisites and installation

### Google Colab (full pipeline)

* A Google account with **about 60 GB free on Google Drive**: 21 GB of M4Raw zips (an optional cache, deletable
  after notebook 02), about 35 GB of processed files and a few hundred MB of results. The free 15 GB is not enough.
* A **GPU runtime** for notebooks 02, 03, the MoDL notebooks and 04. A **T4 is enough** (the timings below are for
  a T4); 01 and 03b need only a CPU.
* Nothing to install by hand. Open a notebook straight from GitHub at
  `https://colab.research.google.com/github/leo-oxu/eval-t1-guided-t2-rec/blob/main/notebooks/<name>.ipynb`.
  Its first cell mounts Drive, clones this repository, runs `pip install -r requirements.txt` (on Colab this only
  adds `sigpy`) and makes `t1t2` importable.
* Everything is written to one Drive folder, `DRIVE_ROOT = "/content/drive/MyDrive/t1t2"` (set in each notebook's
  settings cell; created on first use). Notebooks never pass data to each other directly, so any of them can be
  re-run after a disconnect, and the long loops resume where they stopped.

### Local machine (tests and report scripts)

Python ≥ 3.10.

```bash
git clone https://github.com/leo-oxu/eval-t1-guided-t2-rec.git
cd eval-t1-guided-t2-rec
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` lists numpy, scipy, pandas, matplotlib, h5py, scikit-image, torch, tqdm, pytest and sigpy with
lower bounds. **PyTorch:** pip installs the default build (CPU on macOS, CUDA on Linux). For a specific CUDA or
CPU-only build, install `torch` first following [pytorch.org](https://pytorch.org/get-started/locally/), then run
the command above. The tests and the report scripts need no GPU. The notebooks are written for Colab; outside it,
`t1t2.paths` reads the folders from the environment variables `T1T2_DRIVE_ROOT` and `T1T2_LOCAL_ROOT`, but this
path is not what we ran.

## Three ways to run

From cheapest to full.

### a. Tests only (CPU, about 3 minutes)

```bash
python -m pytest tests -q
```

The tests build a tiny synthetic dataset in the M4Raw file format (`tests/synth.py`) and run every stage on it:
data audit and preprocessing, the forward model and its adjoint, FISTA-TV, the metrics and the evaluation protocol,
MoDL training and resuming, the evaluation of frozen models (E1–E5, caching, tables, figures), the report images
and bundle, and the three `report/` scripts. No download and no GPU needed.

### b. Rebuild the report's tables, figures and in-text numbers from our results (CPU, minutes)

The results of our final run (every metric table, figure, dataset summary and the training history of each of
the six models; no weights, no raw data) are attached to the GitHub release as
[`report_bundle.zip`](https://github.com/leo-oxu/eval-t1-guided-t2-rec/releases/download/v1.0/report_bundle.zip). From the repository root:

```bash
unzip report_bundle.zip -d report_bundle                         # report_bundle/ is git-ignored
python report/make_tables.py    --root report_bundle             # Tables 1-2 -> report/paper/tab/
python report/make_figures.py   --root report_bundle             # Figs. 2-7   -> report/paper/fig/
python report/report_numbers.py --root report_bundle             # numbers     -> report/numbers.txt
git diff --stat report/numbers.txt report/paper/tab              # expected: no changes
```

Then optionally rebuild the PDF: `cd report/paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
See [`report/README.md`](report/README.md) for which file feeds which figure.

### c. Full pipeline from raw data (GPU)

Run the notebooks in this order, each with *Runtime → Run all*. All outputs go to `DRIVE_ROOT` on Drive.

| Step | Notebook | Settings of the final run | Runtime (T4) | Writes |
| --- | --- | --- | --- | --- |
| 1 | `01_data_audit` | `SMOKE = False` | CPU; dominated by the 21 GB download | `raw_zips/`, `meta/` (manifest, splits, alignment, audit summary) |
| 2 | `02_preprocess` | `SMOKE = False`, `ONLY_MINI = False` | prints its own estimate after the first subject | `processed/<split>/*.h5` (about 35 GB), `t1t2_mini.tar`, `meta/preprocess_log.csv` |
| 3 | `03_classical_baselines` | `SMOKE = False`, `EVAL_SPLITS = ["val"]` | about 1 h | `metrics/classical_{tuning,lambda,val,convergence,summary}.*` |
| 4 | `T2_only`, `T1_assisted` | `USE_MINI = False`; run each with `R = 4`, `8`, `12` (six runs) | 3–4 h per run, about 23 h in total | `runs/{t2_only,t1_assisted}_R{4,8,12}_s0/`, `metrics/<run>_val.csv` |
| 5 | `04_evaluate` | `RUN_TEST = False` | under 1 h | `metrics/eval_*_val.*`, `metrics/eval_alignment_val.csv`, `figures/eval_*_val.*` |
| 6 | `03_classical_baselines` | `EVAL_SPLITS = ["val", "test"]` (λ is not retuned) | about 15 min | `metrics/classical_test.csv` |
| 7 | `04_evaluate` | `RUN_TEST = True` | under 1 h | `metrics/eval_*_test.*`, `figures/report_qual_test/`, `report_bundle.zip` |

Steps 6 and 7 touch the test set and were run once, after every model and setting was frozen (see
[test-set rules](#data-split-test-set-rules-and-drive-layout)). `03b_scale_check` is optional (CPU, validation only).
Then run the three `report/` scripts with `--root /content/drive/MyDrive/t1t2` (or on the downloaded
`report_bundle.zip`), as in (b).

**Data.** Notebook 01 downloads M4Raw v1.6 from [Zenodo record 8056074](https://zenodo.org/records/8056074)
(train, val and test multicoil zips, about 21 GB, checked against their MD5) and keeps a copy on Drive so later
sessions skip Zenodo. Only the T1 and T2 files are extracted. The motion-corrupted subjects are in a separate zip
that is never downloaded. Notebook 02 turns each subject into one file (about 35 GB in total). Its format is in
the [data guide](t1t2/README.md).

**Trial mode.** Before a full run, each notebook can do a quick trial whose outputs go under `DRIVE_ROOT/smoke/`,
so real results are never overwritten: `SMOKE = True` in 01, 02 and 03 (a few validation subjects; this is the
default in 01 and 02), `USE_MINI = True` in the MoDL notebooks (3 epochs on the 5-subject mini copy made by
notebook 02; the default), and `QUICK = True` in 04 (3 subjects).

**Colab sessions.** Training saves `last.pt` every epoch, and re-running the notebook resumes from it (it refuses
if the settings changed). Notebooks 02, 03 and 04 skip finished subjects. Run each notebook's last cell (flush
Drive) before the session ends. The setup cell pulls the latest code from GitHub, so edits made to `t1t2/` inside
Colab are lost with the session.

## Reproducing the report

Every number, table and figure is computed by the notebooks and saved on Drive. The scripts in `report/` only
format them. Section numbers refer to notebook `04_evaluate`, with `RUN_TEST = True` unless noted.

| Report item | Computed by | Saved as (under `DRIVE_ROOT`) | Formatted by |
| --- | --- | --- | --- |
| Table 1: main comparison | 04 §4 (`experiments.main_rows`, `main_summary`; FISTA-TV rows from notebook 03) | `metrics/eval_main_summary_test.csv` | `report/make_tables.py` |
| Table 2: paired T1 gain | 04 §5 (`experiments.paired_table`) | `metrics/eval_paired_test.csv` | `report/make_tables.py` |
| Fig. 1: pipeline | — (diagram) | — | TikZ in `report/paper/main.tex` |
| Fig. 2: every method at R = 8 | 04 §11 (`report.qualitative_cases`; slice rule `experiments.pick_example_slice`) | `figures/report_qual_test/methods_median_R8.*`, `figures/poster_panels_test/panels.json` | `report/make_figures.py` |
| Fig. 3: SSIM vs R, gain per subject | 04 §4 and §6 (`experiments.gains`, `experiment_rows`) | `metrics/eval_main_summary_test.csv`, `metrics/eval_e3_test.csv` | `report/make_figures.py` |
| Fig. 4: error maps vs R | 04 §11 | `figures/report_qual_test/methods_median_R{4,8,12}.*` | `report/make_figures.py` |
| Fig. 5: robustness (E3–E5) | 04 §5–8 (`experiments.summarize_gains`) | `metrics/eval_gains_summary_test.csv` | `report/make_figures.py` |
| Fig. 6: perturbed guides at R = 8 | 04 §11 | `figures/report_qual_test/perturb_median_R8.*` | `report/make_figures.py` |
| Fig. 7: when T1 fails | notebook 01 §6 (per-slice shift spread); 04 §9 with `RUN_TEST = False` (validation gains); 04 §6 and §11 (test) | `meta/alignment.csv`, `metrics/eval_alignment_val.csv`, `metrics/eval_e3_test.csv`, `figures/report_qual_test/methods_worst_R8.*` | `report/make_figures.py` |
| Numbers in the text | the files above, plus notebook 01 (`meta/audit_summary.json`), 02 (`meta/preprocess_log.csv`), 03 (`metrics/classical_lambda.json`, `classical_convergence.csv`) and the MoDL runs (`runs/*/last.pt`, summarised by 04 §12) | `report_bundle.zip` (all of the above) | `report/report_numbers.py` → `report/numbers.txt` |

## Evaluation protocol

Every method is scored the same way. The rules live in code, not in the notebooks:

| Module | What it fixes |
| --- | --- |
| [`t1t2/evaluate.py`](t1t2/evaluate.py) | Input = one T2 repetition (repetition 0 for validation and test), undersampled by an equispaced mask. Reference (`target`) = magnitude mean of the SENSE-combined images (`t2_sense`) of 2 other repetitions; `target_all` = all other repetitions (5 on test; secondary). Zero-filled baseline = \|Aᴴy\|. `full_single_rep` = the fully sampled input repetition (a noise reference, not a method). Per-slice normalisation by the 99th percentile of the zero-filled RSS of the *undersampled input*. T1 aligned with the shift estimated from the input's 12 ACS lines. Random-mask seeds 999 (val) / 1234 (test). |
| [`t1t2/metrics.py`](t1t2/metrics.py) | SSIM / PSNR / NRMSE on magnitudes inside the head mask, per slice: 7×7 uniform SSIM window, K1 = 0.01, K2 = 0.03, data range = max of the reference in the mask. Slices → subject mean → mean ± std over subjects. |
| [`t1t2/recon.py`](t1t2/recon.py) | The 4-coil forward model `A = M F S` in PyTorch (`SenseOp`), zero-filled \|Aᴴy\|, FISTA-TV (monotone FISTA, 100 iterations, 10 inner TV steps). |
| [`t1t2/modl.py`](t1t2/modl.py) | MoDL with or without T1 (K = 5 unrolls of a shared residual U-Net and 6 CG steps, learned λ), training (L1 in the head mask, Adam 1e-4, cosine, 12 epochs, best epoch by validation SSIM) with resume. |
| [`t1t2/experiments.py`](t1t2/experiments.py) | Notebook 04: T1 perturbations (shift −2 to 4 px along FE or PE, rotation 1–4°, adjacent slice, blank, another subject's T1 with a fixed pairing, single-repetition T1), one cached pass of every frozen model per subject, main / paired / gain tables, Wilcoxon tests, bootstrap CIs, the example-slice rule, the alignment diagnostic, figures. |

Scoring any method on one subject:

```python
from t1t2 import evaluate

sub = evaluate.load_subject(path, rep=0)                  # read once
rows = []
for R in (4, 8, 12):
    case = evaluate.undersample(sub, R, kind="equi")      # case["kspace"], ["maps"], ["mask"], ["t1"], ["zf"], ...
    pred = model(case)                                    # [S, 256, 256] magnitude, in the same normalised units
    rows += evaluate.score(pred, case, method="my_method")  # one dict per slice
```

**Why SENSE references.** On the 30 validation subjects RSS was 23% brighter than the SENSE combination in the
darkest third of the head but only 2% in the brightest (noise bias, notebook 03b). Repetitions are also not
phase-stable (median phase difference about 90°), so references are magnitude means of SENSE images, never complex
means. Processed files from before code version 0.2 lack `t2_sense`; `t1t2/add_t2_sense.py` adds it in place. A
fresh run of notebook 02 writes it directly.

## Data split, test-set rules and Drive layout

**Split.** The official M4Raw split, which is also the one TGVN released: 128 training, 30 validation and 25 test
subjects (lists in [`t1t2/splits/`](t1t2/splits/)). Training and validation subjects have 3 T2 repetitions, test
subjects 6. Motion-corrupted subjects are excluded.

**No test leakage.** The test set was used once, after everything was frozen:

* λ of FISTA-TV is tuned on the first 10 validation subjects (SSIM); MoDL's best epoch is chosen by validation SSIM.
* Normalisation, coil maps and the test-time T1 shift use only the undersampled input (its 12 ACS lines). The
  fully sampled data enter only the reference.
* The only random choice at evaluation time, the wrong-subject pairing of E4, uses a fixed seed (1234), the same on
  validation and test. The example slices of the figures are picked by fixed rules, not by eye.

The code enforces this with defaults that never touch test data:

| Guard | Default | Final run |
| --- | --- | --- |
| `03_classical_baselines`: `EVAL_SPLITS` | `["val"]` | `["val", "test"]`, once, after the models were frozen (λ is not retuned) |
| `04_evaluate`: `RUN_TEST` | `False` (validation only; test files are not even copied) | `True`, once, after the validation run |
| `T2_only` / `T1_assisted`: `RUN_TEST` | `False` | not needed: the report's test numbers come from 04 |
| alignment diagnostic (`experiments.alignment_table`) | refuses any file whose split is not `val` | skipped automatically when `RUN_TEST = True` |
| `modl.prepare_data` | copies test files only if `"test"` is in `splits` | training never asks for them |

To make the final run, change only these settings, in the order of steps 6–7 above.

**Drive layout** (under `DRIVE_ROOT`, default `/content/drive/MyDrive/t1t2`):

```
t1t2/
├── raw_zips/          M4Raw zips cached from Zenodo (about 21 GB; can be deleted after notebook 02)
├── meta/              manifest.csv, splits.csv, alignment.csv, audit_summary.json, preprocess_log.csv, masks.npz
├── processed/         <split>/<scan_id>.h5, one per subject (about 35 GB in total)
├── runs/              <run_name>/last.pt, best.pt for the six MoDL runs
├── metrics/           per-slice and summary CSVs (classical_*, eval_*), eval_cache_<split>/
├── figures/           PNG / PDF figures, poster_panels_<split>/, report_qual_test/
├── report_bundle.zip  what report/ needs (written by notebook 04)
├── t1t2_mini/         small copy of processed/ and meta/ (3 train, 1 val, 1 test subject)
├── t1t2_mini.tar      the same as one file (about 1 GB), used by USE_MINI = True
└── smoke/             the same folders, for trial runs
```

To use the processed data in your own code, see the [data guide](t1t2/README.md).

## Authors and citation

Shenxiaozhu Xu and Jackie Tran, University of Toronto (CSC2529 Computational Imaging).

### Citation

If you use this code, please cite the dataset and the network it builds on:

```bibtex
@article{lyu2023m4raw,
  author  = {Lyu, Mengye and Mei, Lifeng and Huang, Shoujin and Liu, Sixing and Li, Yi and Yang, Kexin and
             Liu, Yilong and Dong, Yu and Dong, Linzheng and Wu, Ed X.},
  title   = {{M4Raw}: A Multi-Contrast, Multi-Repetition, Multi-Channel {MRI} k-Space Dataset for Low-Field {MRI} Research},
  journal = {Scientific Data},
  volume  = {10},
  number  = {1},
  pages   = {264},
  year    = {2023},
  doi     = {10.1038/s41597-023-02181-4}
}

@article{aggarwal2019modl,
  author  = {Aggarwal, Hemant K. and Mani, Merry P. and Jacob, Mathews},
  title   = {{MoDL}: Model-Based Deep Learning Architecture for Inverse Problems},
  journal = {IEEE Transactions on Medical Imaging},
  volume  = {38},
  number  = {2},
  pages   = {394--405},
  year    = {2019},
  doi     = {10.1109/TMI.2018.2865356}
}
```

Coil maps use ESPIRiT as implemented in [SigPy](https://github.com/mikgroup/sigpy). The other references are in
[`report/paper/main.bib`](report/paper/main.bib).
