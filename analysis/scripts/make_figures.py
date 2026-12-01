"""Builds every figure of the paper from data/ (run extract_results.py first).

Figures are vector PDFs sized for a single-column A4 page (text width 6.3 in), with a PNG preview
next to each one. Colours: a validated colour-blind-safe categorical palette (three slots, all
pairs pass), recessive grey axes, text in ink colours only.

Run from the folder that contains scripts/ and data/:  python scripts/make_figures.py
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PAPER = Path(__file__).resolve().parent.parent
DATA, FIG = PAPER / "data", PAPER / "figures"
# executed notebooks: repository layout first, then the original project layout
RUN = next((c for c in (PAPER.parent / "results" / "colab_v2",
                        PAPER.parent / "MRI_Fuzzy_Fusion" / "results" / "colab_v2") if c.exists()),
           PAPER.parent / "results" / "colab_v2")

# --- style -------------------------------------------------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, GREY = "#e1e0d9", "#c3c2b7", "#b4b2aa"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3 (all pairs pass)
BLUES = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TEXT_W = 6.3  # inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42, "lines.solid_capstyle": "round",
})

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_LABEL = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary"}
MODELS = ["resnet50", "vit_b16", "convnext_tiny"]
MODEL_LABEL = {"resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "convnext_tiny": "ConvNeXt-T"}
MODEL_COLOR = {"resnet50": S2, "vit_b16": S1, "convnext_tiny": S3}
PROPOSED = "Proposed: fuzzy rule-based stacking (TSK-1)"
METHOD_LABEL = {
    "resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "convnext_tiny": "ConvNeXt-T",
    "Mean (soft voting)": "Soft voting (mean)", "Majority vote": "Majority vote",
    "Weighted mean": "Weighted mean", "Most confident model": "Most-confident model",
    "Stacking (LogReg)": "Stacking (LR)", "Stacking (LogReg + quality)": "Stacking (LR + quality)",
    "Choquet fuzzy integral": "Choquet integral", "Sugeno fuzzy integral": "Sugeno integral",
    "Fuzzy TSK weighting (zero-order)": "Zero-order TSK weighting", PROPOSED: "FRS (first-order TSK)",
}
CORRUPTIONS = ["gaussian_noise", "gaussian_blur", "jpeg", "low_contrast", "bias_field"]
CORR_LABEL = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "jpeg": "JPEG",
              "low_contrast": "Low contrast", "bias_field": "Bias field"}
SEEN = {"gaussian_noise", "gaussian_blur"}
GROUPS = ["clean", "seen corruptions", "unseen corruptions"]
GROUP_LABEL = {"clean": "Clean", "seen corruptions": "Seen corruptions\n(noise, blur)",
               "unseen corruptions": "Unseen corruptions\n(JPEG, contrast, bias field)"}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("figure:", name)


def pct(x):
    return 100 * np.asarray(x, dtype=float)


# --- diagrams ----------------------------------------------------------------------------------
def _box(ax, x, y, w, h, lines, title=None, fc="#ffffff", ec=AXIS, lw=0.8, size=6.9):
    """Rounded box in inch coordinates with an optional bold title line."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw))
    text = "\n".join(lines)
    if title:
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="center", fontsize=size + 0.3,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, y + (h - 0.2) / 2, text, ha="center", va="center", fontsize=size,
                color=INK2, linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
                linespacing=1.3)


def _arrow(ax, x0, y0, x1, y1, color=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color=color, shrinkA=0, shrinkB=0))


def _canvas(height):
    """Axes whose data units are inches, so text can be sized against box widths."""
    fig = plt.figure(figsize=(TEXT_W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_W)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def fig_study_design(report):
    fig, ax = _canvas(2.55)
    w, gap = 0.96, (TEXT_W - 6 * 0.96) / 5
    xs = [i * (w + gap) for i in range(6)]
    y, h = 1.42, 0.98
    steps = [
        ("Public corpus", ["Nickparvar (Kaggle)", f"{report['train_before'] + report['test_before']:,} slices",
                           "4 classes"]),
        ("De-duplication", ["MD5 + 32×32", "thumbnail", "RMSE ≤ 0.03"]),
        ("Split", [f"train {report['train']:,}", f"val {report['val']:,}", f"test {report['test']:,}"]),
        ("Fine-tuning", ["ResNet-50", "ViT-B/16", "ConvNeXt-T"]),
        ("Fusion fit", ["validation only:", "clean + noise,", "blur"]),
        ("Test, once", ["clean (1)", "seen (6)", "unseen (9)"]),
    ]
    for i, (x, (title, lines)) in enumerate(zip(xs, steps)):
        _box(ax, x, y, w, h, lines, title=title, ec=S1 if i == 4 else AXIS, lw=1.2 if i == 4 else 0.8)
        ax.text(x + 0.06, y + h + 0.06, f"{i + 1}", color=MUTED, fontsize=7, fontweight="bold")
        if i < 5:
            _arrow(ax, x + w + 0.02, y + h / 2, xs[i + 1] - 0.02, y + h / 2)
    ax.text(0, 1.2, "Methods compared on the same predictions", fontsize=7.2, color=MUTED, va="center")
    fams = [
        ("Single", ["each backbone", "alone"]),
        ("Fixed", ["soft voting", "majority vote", "most confident"]),
        ("Fuzzy integral", ["Choquet", "Sugeno"]),
        ("Learned", ["weighted mean", "stacking (LR)", "LR + quality"]),
        ("Fuzzy inference", ["zero-order TSK", "FRS (16 rules)"]),
        ("Abstention", ["1 − max p", "Mamdani risk"]),
    ]
    for i, (x, (title, lines)) in enumerate(zip(xs, fams)):
        _box(ax, x, 0.02, w, 1.0, lines, title=title, fc="#eef4fc" if i == 4 else "#f6f6f4", ec=GRID)
    save(fig, "fig1_study_design")


def fig_frs_schematic():
    fig, ax = _canvas(2.15)
    # column 1: input
    _box(ax, 0.0, 0.83, 0.62, 0.5, ["MRI slice", "$x$"])
    # column 2: backbones and quality features
    _box(ax, 0.86, 1.3, 1.28, 0.78, ["3 backbones", "+ temperature", "scaling", "$p_1, p_2, p_3$"])
    _box(ax, 0.86, 0.06, 1.28, 0.78, ["quality features", "sharpness $s$", "noise $n$", "contrast $k$"])
    _arrow(ax, 0.62, 1.16, 0.84, 1.55)
    _arrow(ax, 0.62, 1.0, 0.84, 0.6)
    # column 3: stacking features, consensus, gating
    _box(ax, 2.38, 1.5, 1.3, 0.58, ["stacking features", "$f=[\\log p_{1..3},\\, q]$"])
    _box(ax, 2.38, 0.79, 1.3, 0.5, ["consensus $c$", "(1 − JS divergence)"])
    _box(ax, 2.38, 0.06, 1.3, 0.5, ["gating variables", "$g=(s,n,k,c)$"])
    _arrow(ax, 2.14, 1.79, 2.36, 1.79)
    _arrow(ax, 2.14, 1.5, 2.36, 1.1)
    _arrow(ax, 2.14, 0.4, 2.36, 0.33)
    _arrow(ax, 3.03, 0.79, 3.03, 0.58)
    # column 4: fuzzy partition and rule consequents
    _box(ax, 3.92, 1.36, 1.3, 0.72, ["rule consequents", "$z_r = W_r f + b_r$", "$W_r = W_0 + \\Delta W_r$"],
         ec=S1, lw=1.2)
    _box(ax, 3.92, 0.06, 1.3, 0.72, ["fuzzy partition", "2 Gaussian terms", "per variable → 16", "rules, $\\bar w_r(g)$"],
         ec=S1, lw=1.2)
    _arrow(ax, 3.68, 1.79, 3.9, 1.72)
    _arrow(ax, 3.68, 0.31, 3.9, 0.42)
    # column 5: output
    _box(ax, 5.46, 0.8, 0.84, 0.56, ["output", "$\\mathrm{softmax}\\!\\left(\\sum_r \\bar w_r z_r\\right)$"],
         size=6.6)
    _arrow(ax, 5.22, 1.6, 5.44, 1.2)
    _arrow(ax, 5.22, 0.5, 5.44, 0.95)
    ax.text(5.46, 0.6, "1 rule = plain\nstacking", fontsize=6.4, color=MUTED, va="top")
    save(fig, "fig3_frs_schematic")


# --- data figures -------------------------------------------------------------------------------
def fig_backbones(cond):
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 3.9))
    axes = axes.ravel()
    # (a) validation vs test, clean
    ax = axes[0]
    clean = cond[cond.condition == "clean"].pivot(index="model", columns="split", values="accuracy")
    for i, m in enumerate(MODELS):
        v, t = clean.loc[m, "val"], clean.loc[m, "test"]
        ax.plot([pct(t), pct(v)], [i, i], color=GREY, lw=2, zorder=1)
        ax.scatter([pct(v)], [i], s=34, color="#ffffff", edgecolor=MODEL_COLOR[m], lw=1.6, zorder=3)
        ax.scatter([pct(t)], [i], s=34, color=MODEL_COLOR[m], edgecolor="#ffffff", lw=1.0, zorder=3)
        ax.text(pct(v) + 0.35, i, f"+{pct(v) - pct(t):.1f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(3), [MODEL_LABEL[m] for m in MODELS])
    ax.set_ylim(-0.6, 2.6)
    ax.invert_yaxis()
    ax.set_xlim(90.5, 100.5)
    ax.set_xlabel("Clean accuracy (%)")
    ax.set_title("(a) Validation (○) vs. test (●)", loc="left")
    ax.grid(axis="x")
    # (b-f) accuracy vs severity on the test set
    test = cond[cond.split == "test"]
    for k, c in enumerate(CORRUPTIONS):
        ax = axes[k + 1]
        for m in MODELS:
            acc = [test.query("condition == 'clean' and model == @m")["accuracy"].item()]
            acc += [test.query("condition == @c + '_' + @s and model == @m")["accuracy"].item()
                    for s in ["1", "2", "3"]]
            ax.plot(range(4), pct(acc), color=MODEL_COLOR[m], lw=1.6, marker="o", ms=3.6,
                    mec="#ffffff", mew=0.8, label=MODEL_LABEL[m])
        ax.axhline(25, color=MUTED, lw=0.6)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(4), ["clean", "1", "2", "3"])
        ax.set_xlabel("Severity")
        tag = "seen" if c in SEEN else "unseen"
        ax.set_title(f"({'bcdef'[k]}) {CORR_LABEL[c]} [{tag}]", loc="left")
        ax.grid(axis="y")
        if k in (0, 2):  # (b) and (d) carry the y axis of their row
            ax.set_ylabel("Test accuracy (%)")
        else:
            ax.tick_params(labelleft=False)
    axes[1].text(3.05, 27, "chance", fontsize=6.5, color=MUTED, ha="right", va="bottom")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.035))
    fig.tight_layout(h_pad=1.4, w_pad=0.8)
    fig.subplots_adjust(bottom=0.15)
    save(fig, "fig4_backbones")


def fig_main(summary, ci):
    methods = list(summary.index)
    order = methods  # keep the table order: single models, fixed, learned, fuzzy, proposed
    emph = {PROPOSED: S1, "Stacking (LogReg + quality)": S2,
            "Choquet fuzzy integral": S3, "Sugeno fuzzy integral": S3}
    ci = ci.set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 3.5), sharey=True)
    # the right end of each axis is left empty for a column of direct labels
    xl = {"clean": (90.5, 98.3), "seen corruptions": (48, 104), "unseen corruptions": (76, 97)}
    ticks = {"clean": [92, 94, 96], "seen corruptions": [50, 60, 70, 80, 90],
             "unseen corruptions": [80, 85, 90]}
    labelled = set(emph) | {"vit_b16"}  # selective direct labels; every value is in Table 3
    for j, g in enumerate(GROUPS):
        ax = axes[j]
        vit = pct(summary.loc["vit_b16", f"accuracy | {g}"])
        ax.axvline(vit, color=GREY, lw=0.8, zorder=0)
        for i, m in enumerate(order):
            a = pct(summary.loc[m, f"accuracy | {g}"])
            col = emph.get(m, GREY)
            if g == "clean":
                lo, hi = pct(ci.loc[m, "ci_low"]), pct(ci.loc[m, "ci_high"])
                ax.plot([lo, hi], [i, i], color=col, lw=1.0, zorder=1)
            ax.scatter([a], [i], s=30 if m in emph else 20, color=col, edgecolor="#ffffff", lw=0.8, zorder=3)
            if m in labelled:  # value column at the (empty) right end of the axis
                ax.text(xl[g][1], i, f"{a:.1f}", va="center", ha="right", fontsize=6.8,
                        color=INK if m in emph else MUTED)
        ax.set_xlim(*xl[g])
        ax.set_xticks(ticks[g])
        ax.set_title(GROUP_LABEL[g], loc="left")
        ax.grid(axis="x")
        ax.set_xlabel("Accuracy (%)")
        if j == 0:
            ax.set_yticks(range(len(order)), [METHOD_LABEL[m] for m in order])
        ax.text(vit, -0.95, "ViT-B/16 alone", fontsize=6.3, color=MUTED, ha="center", va="bottom")
    axes[0].set_ylim(len(order) - 0.4, -1.4)
    for sep in (2.5, 5.5, 8.5, 11.5):
        for ax in axes:
            ax.axhline(sep, color=GRID, lw=0.6, zorder=0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig5_main_comparison")


def fig_confusion(cm, counts):
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.95))
    panels = [("Mean (soft voting)", "clean"), (PROPOSED, "clean"),
              ("Mean (soft voting)", "gaussian_noise_3"), (PROPOSED, "gaussian_noise_3")]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    for ax, (m, c) in zip(axes, panels):
        M = cm[(cm.method == m) & (cm.condition == c)].set_index("true").loc[CLASSES, CLASSES].to_numpy()
        R = M / M.sum(1, keepdims=True)
        ax.imshow(R, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for k in range(4):
                ax.text(k, i, f"{M[i, k]}", ha="center", va="center", fontsize=6.6,
                        color="#ffffff" if R[i, k] > 0.55 else INK)
        missed = M[[0, 1, 3], 2].sum()
        tumours = M[[0, 1, 3]].sum()
        name = "Soft voting" if m.startswith("Mean") else "FRS"
        cond_name = "clean" if c == "clean" else "noise sev. 3"
        ax.set_title(f"{name}, {cond_name}\nmissed {missed} ({100 * missed / tumours:.1f}%)",
                     fontsize=7, loc="left")
        ax.set_xticks(range(4), ["G", "M", "N", "P"])
        ax.set_yticks(range(4), ["G", "M", "N", "P"] if ax is axes[0] else [""] * 4)
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # rectangle around the 'predicted no tumour' cells of tumour classes
        ax.add_patch(plt.Rectangle((1.5, -0.5), 1, 4, fill=False, ec=S2, lw=1.0))
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig7_confusion")


def fig_membership(mf):
    variables = ["sharpness", "noise", "contrast", "consensus"]
    x = np.linspace(0, 1, 301)
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 1.55), sharey=True)
    for ax, v in zip(axes, variables):
        sub = mf[mf.variable == v].set_index("term")
        for term in ["low", "high"]:
            c, s, c0 = sub.loc[term, "center"], sub.loc[term, "sigma"], sub.loc[term, "initial center"]
            ax.plot(x, np.exp(-0.5 * ((x - c0) / 0.3) ** 2), color=GREY, lw=1.0)
            ax.plot(x, np.exp(-0.5 * ((x - c) / s) ** 2), color=S1, lw=1.6)
            ax.text(c, 1.04, term, ha="center", fontsize=6.8, color=INK2)
        ax.set_title(v.capitalize(), loc="left", pad=9)
        ax.set_ylim(0, 1.15)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel("Normalised value")
        ax.grid(axis="y")
    axes[0].set_ylabel("Membership")
    axes[0].set_yticks([0, 0.5, 1])
    handles = [plt.Line2D([], [], color=S1, lw=1.6), plt.Line2D([], [], color=GREY, lw=1.0)]
    fig.legend(handles, ["learned", "initial"], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08),
               handlelength=1.6)
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(bottom=0.3)
    save(fig, "fig8a_membership")


def fig_ablation(abl):
    rows = [r for r in abl.index if r.startswith("Ablation")]
    label = {"Ablation: single rule (no fuzzy partition)": "Single rule (no fuzzy partition)",
             "Ablation: quality only (no consensus)": "Quality inputs only",
             "Ablation: consensus only (no quality)": "Consensus input only",
             "Ablation: fixed membership functions": "Fixed membership functions",
             "Ablation: no temperature scaling": "No temperature scaling"}
    short = {"clean": "Clean", "seen corruptions": "Seen corruptions",
             "unseen corruptions": "Unseen corruptions"}
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 1.85), sharey=True)
    for ax, g in zip(axes, GROUPS):
        full = abl.loc[PROPOSED, f"accuracy | {g}"]
        d = [pct(abl.loc[r, f"accuracy | {g}"] - full) for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, d, height=0.5, color=S1)
        ax.axvline(0, color=INK2, lw=0.7)
        for yi, v in zip(y, d):
            ax.text(v + (0.07 if v >= 0 else -0.07), yi, f"{v:+.2f}".replace("-", "−"), va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.6, color=INK2)
        ax.set_xlim(-1.1, 1.75)
        ax.set_xticks([-1, 0, 1])
        ax.set_title(short[g], loc="left", fontsize=7.8)
        ax.grid(axis="x")
    axes[0].set_yticks(range(len(rows)), [label[r] for r in rows])
    axes[0].invert_yaxis()
    fig.supxlabel("Accuracy of the simplified variant minus accuracy of full FRS (percentage points)",
                  fontsize=7.5, color=INK2, y=0.02)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig9_ablation")


def fig_severity(metrics):
    """Accuracy per corruption and severity for the backbone ViT-B/16 and the key fusion methods (reported run)."""
    shown = [("vit_b16", "ViT-B/16 alone", GREY, (0, (3, 2))), ("Mean (soft voting)", "Soft voting", "#eda100", "-"),
             ("Choquet fuzzy integral", "Choquet integral", S3, "-"),
             ("Stacking (LogReg + quality)", "Stacking (LR + quality)", S2, "-"), (PROPOSED, "FRS", S1, "-")]
    fig, axes = plt.subplots(1, 5, figsize=(TEXT_W, 2.05), sharey=True)
    for ax, c in zip(axes, CORRUPTIONS):
        for m, lab, col, ls in shown:
            sub = metrics[metrics.method == m].set_index("condition")["accuracy"]
            ys = pct([sub["clean"]] + [sub[f"{c}_{s}"] for s in (1, 2, 3)])
            ax.plot(range(4), ys, color=col, lw=1.6 if m == PROPOSED else 1.3, ls=ls, marker="o",
                    ms=3.2 if m == PROPOSED else 2.6, mec="#ffffff", mew=0.6, label=lab, zorder=3 if m == PROPOSED else 2)
        ax.set_title(f"{CORR_LABEL[c]}\n[{'seen' if c in SEEN else 'unseen'}]", loc="left", fontsize=7.5)
        ax.set_xticks(range(4), ["0", "1", "2", "3"])
        ax.set_xlabel("Severity")
        ax.set_ylim(55, 97)
        ax.grid(axis="y")
    axes[0].set_ylabel("Test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), handlelength=2.2)
    fig.tight_layout(w_pad=0.5)
    fig.subplots_adjust(bottom=0.3)
    save(fig, "fig6_fusion_vs_severity")


def fig_shares(shares):
    """Mean share of each backbone in FRS per test condition, mean and range over the five re-fits."""
    conds = ["clean"] + [f"{c}_{s}" for c in CORRUPTIONS for s in (1, 2, 3)]
    short = {"gaussian_noise": "N", "gaussian_blur": "B", "jpeg": "J", "low_contrast": "C", "bias_field": "F"}
    labels = ["clean"] + [f"{short[c.rsplit('_', 1)[0]]}{c.rsplit('_', 1)[1]}" for c in conds[1:]]
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.9))
    x = np.arange(len(conds))
    for m in MODELS:
        sub = shares[shares.model == m].groupby("condition")["share"]
        mean, lo, hi = [sub.agg(f).reindex(conds).to_numpy() for f in ("mean", "min", "max")]
        ax.fill_between(x, lo, hi, color=MODEL_COLOR[m], alpha=0.12, lw=0)
        ax.plot(x, mean, color=MODEL_COLOR[m], lw=1.6, marker="o", ms=3, mec="#ffffff", mew=0.6, label=MODEL_LABEL[m])
    for b in (0.5, 3.5, 6.5, 9.5, 12.5):
        ax.axvline(b, color=GRID, lw=0.6, zorder=0)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_ylim(0.15, 0.52)
    ax.set_ylabel("Share in FRS")
    ax.set_xlabel("Test condition (N noise, B blur, J JPEG, C low contrast, F bias field; 1-3 severity)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    save(fig, "fig8b_model_importance")


def fig_refits(cl):
    """Image-clustered differences of FRS with its single-rule version and with stacking, per re-fit seed."""
    comps = [("FRS single rule", "FRS minus its single-rule version\n(effect of the fuzzy partition)"),
             ("Stacking (LogReg + quality)", "FRS minus stacking (LR + quality)")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.1), sharey=True)
    offs = {0: -0.24, 1: -0.12, 2: 0.0, 3: 0.12, 4: 0.24}
    for ax, (b, title) in zip(axes, comps):
        sub = cl[(cl.a == "FRS") & (cl.b == b)]
        for k, g in enumerate(GROUPS):
            for _, r in sub[sub.group == g].iterrows():
                y = k + offs[int(r.seed)]
                sig = r.ci_low_pp > 0 or r.ci_high_pp < 0
                ax.plot([r.ci_low_pp, r.ci_high_pp], [y, y], color=S1 if sig else GREY, lw=1.1)
                ax.scatter([r.delta_pp], [y], s=16, color=S1 if sig else GREY, edgecolor="#ffffff", lw=0.6, zorder=3)
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_title(title, loc="left", fontsize=7.5)
        ax.grid(axis="x")
    axes[0].set_yticks(range(3), ["Clean", "Seen", "Unseen"])
    axes[0].invert_yaxis()
    fig.supxlabel("Accuracy difference (percentage points) with 95% image-clustered bootstrap interval; one row per re-fit",
                  fontsize=7.5, color=INK2, y=0.02)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig10_refits")


def copy_notebook_figures():
    """Figures that need the images; copied from the executed notebooks."""
    import base64
    import json

    wanted = {(RUN / "01_train_and_extract.ipynb", 8, 0): "fig2_corruption_examples",
              (RUN / "02_fusion_experiments.ipynb", 18, 1): "figS_risk_coverage_noise3"}
    for (nb, cell, k), name in wanted.items():
        cells = json.loads(nb.read_text())["cells"]
        pngs = [o["data"]["image/png"] for o in cells[cell]["outputs"] if "image/png" in o.get("data", {})]
        (FIG / f"{name}.png").write_bytes(base64.b64decode(pngs[k]))
        print("figure (from notebook):", name)


def main():
    import json

    report = json.loads((DATA / "dedup_report.json").read_text())
    cond = pd.read_csv(DATA / "single_model_accuracy_by_condition.csv")
    summary = pd.read_csv(DATA / "summary_by_group.csv", index_col=0)
    ci = pd.read_csv(DATA / "clean_accuracy_ci.csv")
    abl = pd.read_csv(DATA / "ablation.csv", index_col=0)
    mf = pd.read_csv(DATA / "membership_functions.csv")
    cm = pd.read_csv(DATA / "confusion_matrices.csv")
    counts = pd.read_csv(DATA / "class_counts.csv", index_col=0)

    # the transcribed confusion matrices must reproduce the class counts and the reported accuracies
    for (m, c), sub in cm.groupby(["method", "condition"]):
        M = sub.set_index("true").loc[CLASSES, CLASSES].to_numpy()
        assert (M.sum(1) == counts.loc["test", CLASSES].to_numpy()).all(), (m, c)
        if c == "clean":
            assert abs(np.trace(M) / M.sum() - summary.loc[m, "accuracy | clean"]) < 1e-4, (m, c)

    fig_study_design(report)
    fig_frs_schematic()
    fig_backbones(cond)
    fig_main(summary, ci)
    fig_confusion(cm, counts)
    fig_membership(mf)
    fig_ablation(abl)
    if (DATA / "metrics_all_conditions.csv").exists():  # written by refit_fusion.py from the saved run
        fig_severity(pd.read_csv(DATA / "metrics_all_conditions.csv"))
    if (DATA / "refit_model_shares.csv").exists():
        fig_shares(pd.read_csv(DATA / "refit_model_shares.csv"))
        fig_refits(pd.read_csv(DATA / "refit_clustered_differences.csv"))
    copy_notebook_figures()


if __name__ == "__main__":
    main()
