# Report: tables, figures, numbers and LaTeX source

Everything in the report is generated from result files written by the notebooks, with no hand-typed numbers.
The three scripts here are command-line tools. They need only NumPy, pandas, SciPy and matplotlib: no GPU,
no PyTorch, and no `t1t2` import. Each one runs in seconds.

Their input (`--root`) is either

* the **report bundle**: `report_bundle.zip` from the [GitHub release](https://github.com/leo-oxu/eval-t1-guided-t2-rec/releases/download/v1.0/report_bundle.zip), unzipped. It is written by
  `t1t2.report.export_bundle` in the last section of notebook `04_evaluate` and holds every metric table, figure
  and dataset summary plus each run's training history (no weights, no raw data); or
* the **project folder** on Drive (`/content/drive/MyDrive/t1t2`) after the full pipeline has run.

```bash
# from the repo root, after unzipping report_bundle.zip to ./report_bundle/
python report/make_tables.py     --root report_bundle   # -> report/paper/tab/{main,paired}.tex
python report/make_figures.py    --root report_bundle   # -> report/paper/fig/fig_*.{pdf,png}
python report/report_numbers.py  --root report_bundle   # -> report/numbers.txt (and printed)
```

Each script takes `--out` to write somewhere else instead of overwriting the committed files.

## What makes what

| Report item | Made by | From (under `--root`) |
| --- | --- | --- |
| Fig. 1: pipeline diagram | TikZ code in `paper/main.tex` | (drawn in LaTeX) |
| Table 1: main comparison | `make_tables.py` → `paper/tab/main.tex` | `metrics/eval_main_summary_test.csv` |
| Table 2: paired T1 gain | `make_tables.py` → `paper/tab/paired.tex` | `metrics/eval_paired_test.csv` |
| Fig. 2: every method, R = 8 | `make_figures.py` → `fig_methods_R8` | `figures/report_qual_test/methods_median_R8.*`, zoom box from `figures/poster_panels_test/panels.json` |
| Fig. 3: SSIM vs R, gain per subject | `make_figures.py` → `fig_quant` | `metrics/eval_main_summary_test.csv`, `metrics/eval_e3_test.csv` |
| Fig. 4: error maps vs R | `make_figures.py` → `fig_err_vs_R` | `figures/report_qual_test/methods_median_R{4,8,12}.*` |
| Fig. 5: robustness of the gain | `make_figures.py` → `fig_robust` | `metrics/eval_gains_summary_test.csv` |
| Fig. 6: perturbed guides, R = 8 | `make_figures.py` → `fig_perturb_R8` | `figures/report_qual_test/perturb_median_R8.*` |
| Fig. 7: when T1 fails | `make_figures.py` → `fig_failure` | `meta/alignment.csv`, `metrics/eval_alignment_val.csv`, `metrics/eval_e3_test.csv`, `figures/report_qual_test/methods_worst_R8.*` |
| Numbers in the text | `report_numbers.py` → `numbers.txt` | the files above plus `meta/audit_summary.json`, `meta/preprocess_log.csv`, `metrics/classical_lambda.json`, `metrics/classical_convergence.csv`, `runs/runs_summary.csv` |

Each line of `numbers.txt` starts with the report section it supports (e.g. `[4.2]`, `[Fig. 7]`). The committed
`numbers.txt` is the output for the final results, so `git diff report/numbers.txt` after a run shows whether
anything changed.

Which notebook writes each of those inputs is listed in the [root README](../README.md#reproducing-the-report).

**Fonts.** The figure scripts ask matplotlib for "Liberation Serif" or "TeX Gyre Termes" (Times-like, as in the
paper) and fall back to DejaVu Serif if neither is installed. Only the look changes, not the content.

## Poster

`poster.pdf` is the course poster (version 5). It was made before the R = 12 models were trained, so it shows
R = 4 and 8 only; its numbers for those R match Table 1 and Table 2 of the report. It was assembled by hand in
PowerPoint (not by a script); the example images come from notebook 04's `figures/poster_panels_test/`.

## Rebuilding the PDF

`paper/` is the LaTeX source in the CVPR template: `main.tex` (text and the TikZ Fig. 1), `preamble.tex`,
`main.bib`, `cvpr.sty`, `ieeenat_fullname.bst`, the generated tables in `tab/` and figures in `fig/`, and the
compiled `main.pdf`. With a TeX Live installation:

```bash
cd report/paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

The auxiliary files (`*.aux`, `*.log`, `*.bbl`, ...) are ignored by git.
