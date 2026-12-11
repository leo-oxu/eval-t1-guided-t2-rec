"""Figures of the report (Figs. 2-7), made only from files the notebooks wrote.

Usage (from the repo root):
    python report/make_figures.py --root path/to/report_bundle          # unzipped bundle
    python report/make_figures.py --root /content/drive/MyDrive/t1t2   # or the project folder

Needs ``metrics/`` and ``meta/`` from notebooks 01-04, ``figures/poster_panels_test/``
(notebook 04, for the zoom box) and ``figures/report_qual_test/`` (``t1t2.report.
qualitative_cases``); all are in the report bundle. Writes ``<name>.pdf`` and
``<name>.png`` to ``report/paper/fig/`` (``--out`` to change):

    Fig. 2  fig_methods_R8   every method on the median-gain test slice, R = 8
    Fig. 3  fig_quant        SSIM vs R, and the T1 gain per subject
    Fig. 4  fig_err_vs_R     error maps of the two MoDL models at R = 4, 8, 12
    Fig. 5  fig_robust       T1 gain under shifts, rotation and wrong / degraded guides
    Fig. 6  fig_perturb_R8   MoDL + T1 given each perturbed guide, R = 8
    Fig. 7  fig_failure      T1 gain vs the slice-to-slice spread of the T1-T2 shift

Fig. 1 (the pipeline diagram) is drawn in LaTeX (TikZ) in ``report/paper/main.tex``.
Fonts: matplotlib uses "Liberation Serif" or "TeX Gyre Termes" (Times-like, as in
the paper) if installed, otherwise falls back to DejaVu Serif; only the look changes.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats

HERE = Path(__file__).resolve().parent
B = Q = OUT = None          # set in main(): results root, qualitative cases, output folder

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "savefig.dpi": 300, "pdf.fonttype": 42})
TEXT, GRID = "#333333", "#d9d9d9"
# categorical (validated: dataviz validator, light mode, all checks pass)
C = dict(modl_t1="#257de0", modl_t2="#f47230", fista_tv="#00b894", zero_filled="#f2a600")
MK = dict(modl_t1="o", modl_t2="s", fista_tv="^", zero_filled="v")
NAME = dict(zero_filled="Zero-filled", fista_tv="FISTA-TV", modl_t2="MoDL (T2 only)",
            modl_t1="MoDL + T1", reference="Reference", t1="T1 guide")
# ordinal ramp for R (one hue, light -> dark)
CR = {4: "#6aabf1", 8: "#257de0", 12: "#1757ac"}
MR = {4: "o", 8: "s", 12: "D"}
COLW, TEXTW = 3.25, 6.875     # CVPR column / text width (inches)

ZS = None                   # zoom box of figure (a), read from poster_panels_test/panels.json in main()


def load(name):
    """Arrays (dict) and metadata (dict) of one case saved by ``t1t2.report.qualitative_cases``."""
    d = np.load(Q / f"{name}.npz")
    return {k: d[k] for k in d.files}, json.load(open(Q / f"{name}.json"))


def crop_box(hm, pad=6):
    """Square crop (row slice, column slice) around the head mask ``hm`` [256, 256], ``pad`` px margin."""
    r = np.flatnonzero(hm.any(1)); c = np.flatnonzero(hm.any(0))
    r0, r1 = max(r[0] - pad, 0), min(r[-1] + pad + 1, hm.shape[0])
    c0, c1 = max(c[0] - pad, 0), min(c[-1] + pad + 1, hm.shape[1])
    # square crop centred on the head
    h, w = r1 - r0, c1 - c0
    s = max(h, w); rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
    r0 = int(np.clip(rc - s // 2, 0, 256 - s)); c0 = int(np.clip(cc - s // 2, 0, 256 - s))
    return slice(r0, r0 + s), slice(c0, c0 + s)


def show(ax, img, cmap="gray", vmin=0, vmax=1, label=None, lc="white"):
    """One image panel without ticks or frame; ``label`` is written in the lower-left corner."""
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if label:
        ax.text(0.03, 0.03, label, transform=ax.transAxes, color=lc, fontsize=6, va="bottom", ha="left",
                bbox=dict(facecolor="black", alpha=0.55, pad=1.2, edgecolor="none"))


def save(fig, name):
    """Write ``<OUT>/<name>.pdf`` and ``.png`` and close the figure."""
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.01, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig. 2: all methods on the median-gain test slice, R = 8
# --------------------------------------------------------------------------
def fig_methods():
    d, meta = load("methods_median_R8")
    tgt, hm = d["target"], d["head_mask"]
    vmax = np.percentile(tgt[hm], 99.5)
    emax = np.percentile(np.abs(d["zero_filled"] - tgt)[hm], 99)
    diff = np.abs(d["modl_t2"] - tgt) - np.abs(d["modl_t1"] - tgt)
    dmax = np.percentile(np.abs(diff[hm]), 99)
    cr = crop_box(hm)
    cols = ["reference", "t1", "zero_filled", "fista_tv", "modl_t2", "modl_t1"]
    fig, axs = plt.subplots(3, 6, figsize=(TEXTW, 3.55), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for j, k in enumerate(cols):
        img = tgt if k == "reference" else d[k]
        vm = 1.0 if k == "t1" else vmax
        m = meta["metrics"].get(k)
        lab = f"{m['ssim']:.3f} / {m['psnr']:.2f} dB" if m else None
        show(axs[0, j], img[cr], vmax=vm, label=lab)
        axs[0, j].set_title(NAME[k], fontsize=7.5, pad=2)
        show(axs[1, j], img[ZS], vmax=vm)
        if k == "reference":
            axs[0, j].add_patch(Rectangle((ZS[1].start - cr[1].start, ZS[0].start - cr[0].start),
                                          ZS[1].stop - ZS[1].start, ZS[0].stop - ZS[0].start,
                                          fill=False, ec="#f2a600", lw=0.9))
        if k in ("zero_filled", "fista_tv", "modl_t2", "modl_t1"):
            show(axs[2, j], np.abs(img - tgt)[cr], cmap="magma", vmax=emax)
    show(axs[2, 0], diff[cr], cmap="RdBu", vmin=-dmax, vmax=dmax)
    axs[2, 0].text(0.5, 0.98, r"$|e_{\mathrm{T2}}|-|e_{\mathrm{T1}}|$", transform=axs[2, 0].transAxes, ha="center",
                   va="top", fontsize=6.5, color="black")
    axs[2, 1].axis("off")
    # colour bars inside the empty panel
    cax1 = axs[2, 1].inset_axes([0.08, 0.62, 0.84, 0.09])
    cax2 = axs[2, 1].inset_axes([0.08, 0.20, 0.84, 0.09])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, emax), "magma"), cax=cax1, orientation="horizontal")
    cb2 = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-dmax, dmax), "RdBu"), cax=cax2, orientation="horizontal")
    for cb, t in ((cb1, "|error|"), (cb2, "blue: T1 better")):
        cb.ax.tick_params(labelsize=5.5, length=2, pad=1); cb.outline.set_linewidth(0.4)
        cb.ax.set_title(t, fontsize=6, pad=2)
    for i, t in enumerate(("image", "zoom", "|error|")):
        axs[i, 0].set_ylabel(t, fontsize=7, labelpad=2)
    for a in axs[2, :]:
        a.set_ylabel("") if a is not axs[2, 0] else None
    save(fig, "fig_methods_R8")
    return meta, dict(vmax=vmax, emax=emax, dmax=dmax)


# --------------------------------------------------------------------------
# Fig. 4: error maps of the two MoDL models at R = 4, 8, 12 (same slice)
# --------------------------------------------------------------------------
def fig_err_vs_R():
    fig, axs = plt.subplots(3, 4, figsize=(COLW, 2.62), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    d4, _ = load("methods_median_R4")
    hm = d4["head_mask"]; tgt = d4["target"]
    emax = np.percentile(np.abs(load("methods_median_R12")[0]["modl_t2"] - tgt)[hm], 99)
    dmax = 0.0
    rows = []
    for R in (4, 8, 12):
        d, meta = load(f"methods_median_R{R}")
        e2, e1 = np.abs(d["modl_t2"] - tgt), np.abs(d["modl_t1"] - tgt)
        rows.append((R, d, meta, e2, e1))
        dmax = max(dmax, np.percentile(np.abs((e2 - e1)[hm]), 99))
    for i, (R, d, meta, e2, e1) in enumerate(rows):
        m = meta["metrics"]
        show(axs[i, 0], d["modl_t2"][ZS], vmax=np.percentile(tgt[hm], 99.5), label=f"{m['modl_t2']['ssim']:.3f}")
        show(axs[i, 1], d["modl_t1"][ZS], vmax=np.percentile(tgt[hm], 99.5), label=f"{m['modl_t1']['ssim']:.3f}")
        show(axs[i, 2], (e2 - e1)[ZS], cmap="RdBu", vmin=-dmax, vmax=dmax)
        if i == 0:
            show(axs[i, 3], tgt[ZS], vmax=np.percentile(tgt[hm], 99.5))
        elif i == 2:
            show(axs[i, 3], d["t1"][ZS], vmax=1.0, label="T1 guide")
        else:
            axs[i, 3].axis("off")
        axs[i, 0].set_ylabel(f"R = {R}", fontsize=7.5, labelpad=2)
    for j, t in enumerate(["T2 only", "+ T1", r"$|e_{\mathrm{T2}}|-|e_{\mathrm{T1}}|$", "reference"]):
        axs[0, j].set_title(t, fontsize=7, pad=2)
    cax = axs[1, 3].inset_axes([0.1, 0.45, 0.8, 0.1])
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-dmax, dmax), "RdBu"), cax=cax, orientation="horizontal")
    cb.set_ticks([-0.2, 0, 0.2]); cb.ax.tick_params(labelsize=5.5, length=2, pad=1); cb.outline.set_linewidth(0.4)
    cb.ax.set_title("blue: T1 better", fontsize=6, pad=2)
    save(fig, "fig_err_vs_R")


# --------------------------------------------------------------------------
# Fig. 3: metrics vs R and per-subject gains
# --------------------------------------------------------------------------
def fig_quant():
    s = pd.read_csv(B / "metrics/eval_main_summary_test.csv")
    s = s[s.ref == "target"]
    e = pd.read_csv(B / "metrics/eval_e3_test.csv", dtype={"scan_id": str})
    g = e[(e.setting == "aligned_avg") & (e.ref == "target")]
    fig, axs = plt.subplots(1, 2, figsize=(COLW, 1.95), gridspec_kw=dict(wspace=0.55))
    ax = axs[0]
    fsr = s[s.method == "full_single_rep"].ssim_mean.iloc[0]
    ax.axhline(fsr, color="#888888", lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(12.6, fsr + 0.006, "fully sampled, 1 rep.", fontsize=5.5, color=TEXT, ha="right", va="bottom")
    for m in ("zero_filled", "fista_tv", "modl_t2", "modl_t1"):
        r = s[s.method == m].sort_values("R")
        ax.errorbar(r.R, r.ssim_mean, yerr=r.ssim_std, color=C[m], marker=MK[m], ms=3.6, lw=1.4,
                    capsize=1.5, elinewidth=0.7, label=NAME[m], mec="white", mew=0.5)
    ax.set(xticks=[4, 8, 12], xlabel="acceleration $R$", ylabel="SSIM", ylim=(0.3, 0.82), xlim=(3, 13))
    ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, handlelength=1.4,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.07))
    ax.set_title("(a) SSIM vs $R$", loc="left", fontsize=7.5)
    ax = axs[1]
    rng = np.random.default_rng(0)
    ax.axhline(0, color="#888888", lw=0.7)
    for R in (4, 8, 12):
        v = g[g.R == R].d_ssim.to_numpy()
        x = R + rng.uniform(-0.7, 0.7, len(v))
        ax.scatter(x, v, s=7, color=CR[R], alpha=0.75, edgecolor="white", linewidth=0.3, zorder=3)
        ax.hlines(v.mean(), R - 1.1, R + 1.1, color=TEXT, lw=1.3, zorder=4)
        ax.text(R, v.max() + 0.012, f"{(v > 0).sum()}/25", ha="center", fontsize=5.8, color=TEXT)
    ax.set(xticks=[4, 8, 12], xlabel="acceleration $R$", ylabel=r"$\Delta$SSIM (T1 $-$ T2 only)", xlim=(2.5, 13.5))
    ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
    ax.set_title("(b) T1 gain per subject", loc="left", fontsize=7.5)
    save(fig, "fig_quant")


# --------------------------------------------------------------------------
# Fig. 5: robustness of the gain (E3 sweeps + E4/E5)
# --------------------------------------------------------------------------
def fig_robust():
    gs = pd.read_csv(B / "metrics/eval_gains_summary_test.csv")
    gs = gs[gs.ref == "target"]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 1.62), gridspec_kw=dict(wspace=0.33, width_ratios=[1, 1, 0.75, 1.15]))
    base = gs[gs.setting == "aligned_avg"].set_index("R").d_ssim_mean
    for ax, setting, xl, ttl in ((axs[0], "shift_fe", "added shift along FE (px)", "(a) shift, frequency encoding"),
                                 (axs[1], "shift_pe", "added shift along PE (px)", "(b) shift, phase encoding"),
                                 (axs[2], "rotate", "added rotation (deg)", "(c) rotation")):
        for R in (4, 8, 12):
            r = gs[(gs.setting == setting) & (gs.R == R)][["size", "d_ssim_mean", "d_ssim_std"]]
            if setting == "rotate":
                r = pd.concat([pd.DataFrame(dict(size=[0.0], d_ssim_mean=[base[R]],
                                                 d_ssim_std=[gs[(gs.setting == "aligned_avg") & (gs.R == R)].d_ssim_std.iloc[0]])), r])
            r = r.sort_values("size")
            ax.fill_between(r["size"], r.d_ssim_mean - r.d_ssim_std, r.d_ssim_mean + r.d_ssim_std,
                            color=CR[R], alpha=0.09, lw=0)
            ax.plot(r["size"], r.d_ssim_mean, color=CR[R], marker=MR[R], ms=2.8, label=f"R = {R}",
                    mec="white", mew=0.4)
        ax.axhline(0, color="#888888", lw=0.7)
        ax.set(xlabel=xl); ax.set_title(ttl, loc="left", fontsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
        ax.set_ylim(-0.25, 0.2)
    axs[0].set_ylabel(r"$\Delta$SSIM vs T2-only")
    axs[0].legend(loc="lower center", frameon=False, handlelength=1.4, labelspacing=0.2)
    ax = axs[3]
    cases = [("aligned_avg", "aligned T1"), ("single_rep", "1-rep. T1"), ("adjacent", "adjacent slice"),
             ("other_subject", "other subject"), ("blank", "blank T1")]
    w = 0.26
    for i, R in enumerate((4, 8, 12)):
        vals, errs = [], []
        for st, _ in cases:
            r = gs[(gs.setting == st) & (gs.R == R)]
            if st == "adjacent":
                r = r[r["size"] == 1.0]
            vals.append(r.d_ssim_mean.iloc[0]); errs.append(r.d_ssim_std.iloc[0])
        x = np.arange(len(cases)) + (i - 1) * (w + 0.02)
        ax.bar(x, vals, width=w, color=CR[R], label=f"R = {R}", yerr=errs, error_kw=dict(lw=0.5, capsize=0.8))
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xticks(np.arange(len(cases)), [c[1] for c in cases], rotation=25, ha="right", fontsize=6.3)
    ax.set_title("(d) wrong or degraded guide", loc="left", fontsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, handlelength=1.0, labelspacing=0.2)
    save(fig, "fig_robust")


# --------------------------------------------------------------------------
# Fig. 6: MoDL + T1 given each perturbed guide (same slice, R = 8)
# --------------------------------------------------------------------------
def fig_perturb():
    d, meta = load("perturb_median_R8")
    tgt, hm = d["target"], d["head_mask"]
    vmax = np.percentile(tgt[hm], 99.5)
    emax = np.percentile(np.abs(d["modl_t2"] - tgt)[hm], 99.5)
    cols = [("modl_t2", None, "T2 only"), ("t1_aligned_avg", "guide_aligned_avg", "aligned T1"),
            ("t1_shift_pe_1", "guide_shift_pe_1", "PE +1 px"), ("t1_shift_pe_2", "guide_shift_pe_2", "PE +2 px"),
            ("t1_adjacent_1", "guide_adjacent_1", "adjacent slice"), ("t1_single_rep", "guide_single_rep", "1-rep. T1"),
            ("t1_other_subject", "guide_other_subject", "other subject"), ("t1_blank", "guide_blank", "blank T1")]
    cr = crop_box(hm)
    fig, axs = plt.subplots(3, len(cols), figsize=(TEXTW, 2.75), gridspec_kw=dict(wspace=0.03, hspace=0.04))
    for j, (k, gk, t) in enumerate(cols):
        m = meta["metrics"][k]
        if gk is None:
            axs[0, j].axis("off")
            axs[0, j].text(0.5, 0.5, "no T1\ninput", ha="center", va="center", fontsize=7, color=TEXT,
                           transform=axs[0, j].transAxes)
        else:
            show(axs[0, j], d[gk][cr], vmax=1.0)
        show(axs[1, j], d[k][cr], vmax=vmax, label=f"{m['ssim']:.3f}")
        show(axs[2, j], np.abs(d[k] - tgt)[cr], cmap="magma", vmax=emax)
        axs[0, j].set_title(t, fontsize=7, pad=2)
    axs[0, 1].set_ylabel("T1 given", fontsize=7, labelpad=2); axs[1, 0].set_ylabel("output", fontsize=7)
    axs[2, 0].set_ylabel("|error|", fontsize=7)
    save(fig, "fig_perturb_R8")


# --------------------------------------------------------------------------
# Fig. 7: when T1 fails: gain vs slice-to-slice spread of the T1-T2 shift
# --------------------------------------------------------------------------
def fig_failure():
    al = pd.read_csv(B / "meta/alignment.csv", dtype={"scan_id": str}).set_index("scan_id")
    spread = np.hypot(al.d_fe_slice_std, al.d_pe_slice_std)
    v = pd.read_csv(B / "metrics/eval_alignment_val.csv", dtype={"scan_id": str}).set_index("scan_id")
    e = pd.read_csv(B / "metrics/eval_e3_test.csv", dtype={"scan_id": str})
    t = e[(e.setting == "aligned_avg") & (e.ref == "target") & (e.R == 8)].set_index("scan_id").d_ssim
    out = {}
    fig = plt.figure(figsize=(COLW, 2.8))
    ax = fig.add_axes([0.13, 0.47, 0.84, 0.48])
    for name, gain, col, mk in (("validation (30)", v.ssim_gain_R8, "#f47230", "s"), ("test (25)", t, "#257de0", "o")):
        x = spread.reindex(gain.index)
        rho, p = stats.spearmanr(x, gain)
        out[name] = (rho, p)
        ax.scatter(x, gain, s=11, color=col, marker=mk, edgecolor="white", linewidth=0.4,
                   label=f"{name}: Spearman $\\rho$ = {rho:.2f}", zorder=3)
    ax.axhline(0, color="#888888", lw=0.7)
    ax.set_xscale("log")
    ax.set(xlabel="spread of the per-slice T1$\\to$T2 shift (px, std over 18 slices)", ylabel=r"$\Delta$SSIM at $R=8$")
    ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, handlelength=1, borderaxespad=0.1, markerscale=1.6)
    d, meta = load("methods_worst_R8")
    worst = meta["scan_id"]             # the subject of panel (b): lowest R = 8 gain on test (2022101102)
    ax.annotate("subject in (b)", (spread[worst], t[worst]), xytext=(1.6, -0.115), fontsize=6, color=TEXT,
                arrowprops=dict(arrowstyle="-", lw=0.5, color=TEXT))
    ax.set_title("(a)", loc="left", fontsize=7.5)
    tgt, hm = d["target"], d["head_mask"]
    cr = crop_box(hm); vmax = np.percentile(tgt[hm], 99.5)
    diff = np.abs(d["modl_t2"] - tgt) - np.abs(d["modl_t1"] - tgt)
    dmax = np.percentile(np.abs(diff[hm]), 99)
    mm = meta["metrics"]
    panels = (("reference", tgt, "gray", 0, vmax, None), ("T1 guide", d["t1"], "gray", 0, 1.0, None),
              ("MoDL + T1", d["modl_t1"], "gray", 0, vmax, f"{mm['modl_t1']['ssim']:.3f}"),
              (r"$|e_{\mathrm{T2}}|-|e_{\mathrm{T1}}|$", diff, "RdBu", -dmax, dmax, "red: T1 worse"))
    W = 0.235
    for j, (ttl, img, cmap, lo, hi, lab) in enumerate(panels):
        a = fig.add_axes([0.02 + j * 0.245, 0.0, W, W * COLW / 2.8])
        show(a, img[cr], cmap=cmap, vmin=lo, vmax=hi, label=lab)
        a.set_title(ttl, fontsize=6.5, pad=1.5)
    fig.text(0.0, 0.282, "(b)", fontsize=7.5)
    save(fig, "fig_failure")
    return out


def main(root: Path, out: Path) -> None:
    """Make Figs. 2-7 from the results under ``root`` into ``out``."""
    global B, Q, OUT, ZS
    B, Q, OUT = root, root / "figures" / "report_qual_test", out
    OUT.mkdir(parents=True, exist_ok=True)
    zb = json.load(open(B / "figures/poster_panels_test/panels.json"))["zoom_box"]
    ZS = (slice(zb["rows"][0], zb["rows"][1]), slice(zb["cols"][0], zb["cols"][1]))
    fig_methods()                       # Fig. 2
    fig_err_vs_R()                      # Fig. 4
    fig_quant()                         # Fig. 3
    fig_robust()                        # Fig. 5
    fig_perturb()                       # Fig. 6
    print("Fig. 7 Spearman (rho, p):", fig_failure())
    print("figures written to", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Report figures 2-7")
    ap.add_argument("--root", required=True, type=Path, help="project folder or unzipped report bundle")
    ap.add_argument("--out", type=Path, default=HERE / "paper" / "fig", help="output folder (default report/paper/fig)")
    a = ap.parse_args()
    main(a.root, a.out)
