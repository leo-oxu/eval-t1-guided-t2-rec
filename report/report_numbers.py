"""Recompute every number quoted in the text of the report (not the tables or figures).

Reads only the files written by the notebooks (or the report bundle made by
``t1t2.report.export_bundle``); trains or reconstructs nothing. Each printed line
starts with the report section it supports (e.g. ``[4.2]``), so a reader can
check any claim.

Usage (from the repo root):
    python report/report_numbers.py --root path/to/report_bundle          # unzipped bundle
    python report/report_numbers.py --root /content/drive/MyDrive/t1t2   # or the project folder

Prints the lines and writes them to ``report/numbers.txt`` (``--out`` to change).
The committed ``report/numbers.txt`` is the output for the final results.
Reads: ``metrics/eval_{main_summary,paired,gains_summary,e3}_test.csv``,
``metrics/eval_alignment_val.csv``, ``metrics/classical_lambda.json``,
``metrics/classical_convergence.csv``, ``meta/{alignment,preprocess_log}.csv``,
``meta/audit_summary.json``, ``runs/runs_summary.csv`` and two JSON files under
``figures/`` (all in the bundle).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
LINES: list[str] = []


def out(section: str, text: str) -> None:
    """Print one line ``[section] text`` and keep it for the output file."""
    line = f"[{section}] {text}"
    LINES.append(line)
    print(line)


def read(root: Path, rel: str, **kw) -> pd.DataFrame:
    """A CSV under ``root``, with scan IDs kept as strings."""
    return pd.read_csv(root / rel, dtype={"scan_id": str}, **kw)


def main(root: Path, out_path: Path = HERE / "numbers.txt") -> None:
    m = read(root, "metrics/eval_main_summary_test.csv")
    p = read(root, "metrics/eval_paired_test.csv")
    g = read(root, "metrics/eval_gains_summary_test.csv")
    g = g[g.ref == "target"]
    e3 = read(root, "metrics/eval_e3_test.csv")
    al = read(root, "meta/alignment.csv").set_index("scan_id")
    av = read(root, "metrics/eval_alignment_val.csv").set_index("scan_id")
    audit = json.loads((root / "meta/audit_summary.json").read_text())
    lam = json.loads((root / "metrics/classical_lambda.json").read_text())
    conv = read(root, "metrics/classical_convergence.csv")

    def ssim(meth, R, ref="target"):
        return float(m[(m.method == meth) & (m.R == R) & (m.ref == ref)].ssim_mean.iloc[0])

    def gain(setting, R, size=None, col="d_ssim_mean"):
        r = g[(g.setting == setting) & (g.R == R)]
        if size is not None:
            r = r[np.isclose(r["size"], size)]
        return float(r[col].iloc[0])

    # ---- Sec. 3: data, alignment, baselines, model --------------------------------
    out("3.1", f"min phase coherence between repetitions = {audit['rep_coherence_min']:.2f}")
    out("3.2", f"T1->T2 shift over {len(al)} subjects: FE {audit['shift_fe_mean']:.2f} +- {audit['shift_fe_std']:.2f} px, "
               f"PE {audit['shift_pe_mean']:.2f} +- {audit['shift_pe_std']:.2f} px")
    out("3.3", f"FISTA-TV mu per R = {lam['lam']}, tuned on {len(lam['tune_subjects'])} validation subjects "
               f"({lam['tune_metric']}); SSIM change when doubling iterations: max |.| = {conv.ssim_change.abs().max():.1e}")
    runs = root / "runs/runs_summary.csv"
    if runs.exists():
        rs = pd.read_csv(runs)
        for _, r in rs.sort_values("run").iterrows():
            out("3.2/4.2", f"{r.run}: parameters {r.n_weights:,}, learned lambda {r.lam_best:.3f}, "
                           f"best epoch {int(r.best_epoch) + 1}/{int(r.epochs_done)}, training {r.minutes_total / 60:.1f} h")
    else:
        out("3.2/4.2", "runs/runs_summary.csv missing: run t1t2.report.export_bundle first")

    # ---- Sec. 4.1 ---------------------------------------------------------------
    for meth in ("zero_filled", "fista_tv", "modl_t2", "modl_t1"):
        ms = 1000 * m[(m.method == meth) & (m.ref == "target")].sec_per_slice.mean()
        out("4.1", f"{meth}: {ms:.1f} ms/slice (mean over R)")
    out("4.1", f"R=4, 5-rep reference: MoDL T2-only SSIM {ssim('modl_t2', 4, 'target_all'):.3f} vs "
               f"fully sampled 1 rep {ssim('full_single_rep', 4, 'target_all'):.3f}")

    # ---- Sec. 4.2 ---------------------------------------------------------------
    for R in (4, 8, 12):
        q = p[(p.ref == "target") & (p.R == R)].set_index("metric")
        out("4.2", f"R={R}: dSSIM {q.loc['ssim'].diff_mean:+.4f} +- {q.loc['ssim'].diff_std:.3f} "
                   f"({int(q.loc['ssim'].n_improved)}/25 improve, p={q.loc['ssim'].wilcoxon_p:.2g}); "
                   f"dPSNR {q.loc['psnr'].diff_mean:+.2f} dB (p={q.loc['psnr'].wilcoxon_p:.2g})")
    gap = (ssim("modl_t1", 12) - ssim("modl_t2", 12)) / (ssim("full_single_rep", 12) - ssim("modl_t2", 12))
    out("4.2", f"R=12 gap to fully sampled single rep closed by T1: {100 * gap:.1f}%")

    # ---- Sec. 4.3 ---------------------------------------------------------------
    for R in (8, 12):
        base = gain("aligned_avg", R)
        txt = ", ".join(f"{s}{d:+g}px {gain(s, R, d):+.3f}" for s in ("shift_pe", "shift_fe") for d in (-2, -1, 1, 2))
        out("4.3", f"R={R}: aligned {base:+.4f}; {txt}")
        loss = {s: np.mean([base - gain(s, R, d) for d in (-2, -1, 1, 2)]) for s in ("shift_pe", "shift_fe")}
        out("4.3", f"R={R}: mean SSIM loss over +-1,+-2 px: PE {loss['shift_pe']:.4f}, FE {loss['shift_fe']:.4f}, "
                   f"ratio PE/FE {loss['shift_pe'] / loss['shift_fe']:.2f}")
        out("4.3", f"R={R}: FE +0.5 px gain {gain('shift_fe', R, 0.5):+.4f}; rotation 1 deg keeps "
                   f"{100 * gain('rotate', R, 1.0) / base:.0f}%; adjacent slice (+1) {gain('adjacent', R, 1.0):+.3f}")
    out("4.3", "rotation 4 deg: " + ", ".join(f"R={R} {gain('rotate', R, 4.0):+.3f}" for R in (4, 8, 12)))
    out("4.3", f"validation: ACS-minus-full FE shift {av.diff_fe.mean():+.2f} +- {av.diff_fe.std():.2f} px (n={len(av)})")
    out("4.3", f"FE +0.5 px bias cost at R=8: {gain('shift_fe', 8, 0.5) - gain('aligned_avg', 8):.4f} SSIM "
               f"({100 * (gain('shift_fe', 8, 0.5) - gain('aligned_avg', 8)) / gain('aligned_avg', 8):.0f}% of the gain)")

    # ---- Sec. 4.4 ---------------------------------------------------------------
    for st in ("blank", "other_subject"):
        out("4.4", f"{st}: " + ", ".join(f"R={R} {gain(st, R):+.3f} ({int(gain(st, R, col='ssim_improved'))}/25 improve)"
                                        for R in (4, 8, 12)))
    for R in (4, 8, 12):
        out("4.4", f"single-rep T1 R={R}: {gain('single_rep', R):+.4f} vs aligned {gain('aligned_avg', R):+.4f} "
                   f"-> {100 * gain('single_rep', R) / gain('aligned_avg', R):.1f}% of the gain")

    # ---- Sec. 4.5 (post hoc failure analysis) ------------------------------------
    spread = np.hypot(al.d_fe_slice_std, al.d_pe_slice_std)
    size = np.hypot(al.d_fe, al.d_pe)
    t = e3[(e3.setting == "aligned_avg") & (e3.ref == "target") & (e3.R == 8)].set_index("scan_id").d_ssim
    for name, gser in (("validation", av.ssim_gain_R8), ("test", t)):
        x = spread.reindex(gser.index)
        r1, p1 = stats.spearmanr(x, gser)
        r2, p2 = stats.spearmanr(size.reindex(gser.index), gser)
        out("4.5", f"{name} (n={len(gser)}): {(gser <= 0).sum()} with gain <= 0 at R=8; Spearman(gain, spread) "
                   f"rho={r1:.2f} p={p1:.1g}; Spearman(gain, shift size) rho={r2:.2f}; "
                   f"max gain with spread > 1 px = {gser[x > 1].max():+.3f}")
    pl = read(root, "meta/preprocess_log.csv").set_index("scan_id")
    worst = t.idxmin()
    acs = pl.loc[worst, [c for c in pl.columns if c.startswith("shift_acs_fe")]].iloc[0]
    out("4.5", f"worst test subject {worst}: spread {spread[worst]:.2f} px, gain {t[worst]:+.3f}, "
               f"ACS-minus-full FE shift {float(acs) - float(pl.loc[worst, 'shift_full_fe']):+.2f} px")

    # ---- figure captions ----------------------------------------------------------
    pan = root / "figures/poster_panels_test/panels.json"
    if pan.exists():
        j = json.loads(pan.read_text())
        out("Fig. 2", f"example slice: {j.get('scan_id')} slice {j.get('slice')}, gain {j['gain_ssim']:+.3f} (rule: {j['rule']})")
    qw = root / "figures/report_qual_test/methods_worst_R8.json"
    if qw.exists():
        j = json.loads(qw.read_text())
        out("Fig. 7", f"worst-subject slice SSIM: T2-only {j['metrics']['modl_t2']['ssim']:.3f}, "
                      f"+T1 {j['metrics']['modl_t1']['ssim']:.3f}")

    Path(out_path).write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, type=Path, help="project folder or unzipped report bundle")
    ap.add_argument("--out", type=Path, default=HERE / "numbers.txt", help="output file (default report/numbers.txt)")
    a = ap.parse_args()
    main(a.root, a.out)
