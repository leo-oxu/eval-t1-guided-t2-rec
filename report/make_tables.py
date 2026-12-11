"""Report Tables 1 and 2 as LaTeX, generated from the metric CSVs (no hand-typed numbers).

Usage (from the repo root):
    python report/make_tables.py --root path/to/report_bundle          # unzipped report bundle
    python report/make_tables.py --root /content/drive/MyDrive/t1t2    # or the project folder

Reads ``metrics/eval_main_summary_test.csv`` and ``metrics/eval_paired_test.csv``
(notebook 04_evaluate with ``RUN_TEST = True``). Writes ``main.tex`` (Table 1)
and ``paired.tex`` (Table 2) to ``report/paper/tab/`` (``--out`` to change);
``report/paper/main.tex`` includes them with ``\\input``.
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R_VALUES = (4, 8, 12)
METHODS = ("zero_filled", "fista_tv", "modl_t2", "modl_t1", "full_single_rep")
NAME = dict(zero_filled="Zero-filled", fista_tv="FISTA-TV", modl_t2="MoDL (T2 only)",
            modl_t1="MoDL + T1 (ours)", full_single_rep="Fully sampled, 1 rep.$^\\dagger$")


def pm(m, sd, d=3):
    """'mean ± std' in LaTeX with ``d`` decimals."""
    return f"{m:.{d}f}\\,$\\pm$\\,{sd:.{d}f}"


def pfmt(x):
    """A p-value: two significant digits, or a x 10^k form below 0.01."""
    if x >= 0.01:
        return f"{x:.2g}"
    m, e = f"{x:.1e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


# ---------------- Table 1: main comparison (main reference, every method and R)
def table_main(s: pd.DataFrame) -> str:
    """Rows of ``eval_main_summary_test.csv`` -> Table 1. Bold = best mean at that R
    among the methods (the fully sampled single repetition is not a method)."""
    t = s[s.ref == "target"]
    lines = []
    for meth in METHODS:
        cells = [NAME[meth]]
        for R in R_VALUES:
            r = t[(t.method == meth) & (t.R == R)].iloc[0]
            sub = t[(t.R == R) & (t.method != "full_single_rep")]
            for k, hi in (("ssim", True), ("psnr", True), ("nrmse", False)):
                b = sub.loc[sub[f"{k}_mean"].idxmax() if hi else sub[f"{k}_mean"].idxmin(), "method"]
                v = pm(r[f"{k}_mean"], r[f"{k}_std"], 2 if k == "psnr" else 3)
                cells.append(f"\\textbf{{{v}}}" if (b == meth) else v)
        sec = t[t.method == meth].sec_per_slice.mean()               # averaged over R
        ms = "--" if pd.isna(sec) else (f"{1000 * sec:.1f}" if sec < 0.01 else f"{1000 * sec:.0f}")
        par = "--" if pd.isna(r.params) or r.params == 0 else f"{r.params / 1e3:.1f}k"
        if meth in ("zero_filled", "fista_tv"):
            par = "0"
        cells += [ms, par]
        lines.append(" & ".join(cells) + r" \\")
        if meth == "modl_t1":
            lines.append(r"\midrule")
    body = "\n".join(lines)
    return r"""\begin{table*}[t]
\centering
\caption{\textbf{Main comparison on the 25 test subjects} (mean\,$\pm$\,std over subjects of the per-subject mean over 18 slices; reference: SENSE magnitude averaged over two other repetitions). Bold: best method at each $R$. Time: milliseconds per slice on a T4 GPU, averaged over $R$, including host--device transfers; FISTA-TV runs 100 iterations on the GPU. $^\dagger$The input repetition fully sampled; not a method, but a measure of how noisy one repetition is relative to the reference.}
\label{tab:main}
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l ccc ccc ccc r r}
\toprule
 & \multicolumn{3}{c}{$R=4$ (49 of 195 lines)} & \multicolumn{3}{c}{$R=8$ (24 lines)} & \multicolumn{3}{c}{$R=12$ (16 lines)} & ms/ & \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Method & SSIM$\uparrow$ & PSNR (dB)$\uparrow$ & NRMSE$\downarrow$ & SSIM$\uparrow$ & PSNR (dB)$\uparrow$ & NRMSE$\downarrow$ & SSIM$\uparrow$ & PSNR (dB)$\uparrow$ & NRMSE$\downarrow$ & slice & Params \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""


# ---------------- Table 2: paired T1 gain (both references)
def table_paired(p: pd.DataFrame) -> str:
    """Rows of ``eval_paired_test.csv`` -> Table 2."""
    rows = []
    for ref, lab in (("target", "2-rep."), ("target_all", "5-rep.")):
        for R in R_VALUES:
            q = p[(p.ref == ref) & (p.R == R)].set_index("metric")
            a, b = q.loc["ssim"], q.loc["psnr"]
            c = q.loc["nrmse"]
            rows.append(f"{lab} & {R} & ${a.diff_mean:+.3f}$\\,$\\pm$\\,{a.diff_std:.3f} & {int(a.n_improved)}/25 & {pfmt(a.wilcoxon_p)}"
                        f" & ${b.diff_mean:+.2f}$ & {pfmt(b.wilcoxon_p)} & ${c.diff_mean:+.4f}$ \\\\")
        if ref == "target":
            rows.append(r"\midrule")
    return r"""\begin{table}[t]
\centering
\caption{\textbf{Gain from T1} (MoDL\,+\,T1 minus MoDL T2-only) per test subject, mean\,$\pm$\,std over 25 subjects, the number of subjects that improve, and the two-sided Wilcoxon signed-rank $p$. Rows ``5-rep.'' score against the average of all five other test repetitions instead of two (secondary reference).}
\label{tab:paired}
\setlength{\tabcolsep}{2.6pt}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lc ccc cc c}
\toprule
Ref. & $R$ & $\Delta$SSIM & $n_{+}$ & $p$ & $\Delta$PSNR & $p$ & $\Delta$NRMSE \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""


def main(root: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "main.tex").write_text(table_main(pd.read_csv(root / "metrics" / "eval_main_summary_test.csv")))
    (out / "paired.tex").write_text(table_paired(pd.read_csv(root / "metrics" / "eval_paired_test.csv")))
    print("tables written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Report Tables 1 and 2 (LaTeX)")
    ap.add_argument("--root", required=True, type=Path, help="project folder or unzipped report bundle")
    ap.add_argument("--out", type=Path, default=HERE / "paper" / "tab", help="output folder (default report/paper/tab)")
    a = ap.parse_args()
    main(a.root, a.out)
