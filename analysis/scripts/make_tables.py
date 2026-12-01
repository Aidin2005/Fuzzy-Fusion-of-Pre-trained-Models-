"""Builds every LaTeX table of the paper and tables/numbers.tex (macros for every number in the text).

All values come from data/ (written by extract_results.py), so the text, the tables and the figures
cannot disagree. Run from the folder that contains scripts/ and data/:  python scripts/make_tables.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent.parent
DATA, TAB = PAPER / "data", PAPER / "tables"

PROPOSED = "Proposed: fuzzy rule-based stacking (TSK-1)"
STACKQ = "Stacking (LogReg + quality)"
GROUPS = ["clean", "seen corruptions", "unseen corruptions"]
G_SHORT = {"clean": "Clean", "seen corruptions": "Seen", "unseen corruptions": "Unseen"}
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TEX = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary"}
METHOD_TEX = {
    "resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "convnext_tiny": "ConvNeXt-T",
    "Mean (soft voting)": "Soft voting (mean)", "Majority vote": "Majority vote",
    "Weighted mean": "Weighted mean", "Most confident model": "Most-confident model",
    "Stacking (LogReg)": "Stacking (LR)", STACKQ: "Stacking (LR + quality)",
    "Choquet fuzzy integral": "Choquet integral", "Sugeno fuzzy integral": "Sugeno integral",
    "Fuzzy TSK weighting (zero-order)": "Zero-order TSK weighting", PROPOSED: "FRS (first-order TSK)",
}
FAMILY = {"resnet50": "Single backbone", "vit_b16": "Single backbone", "convnext_tiny": "Single backbone",
          "Mean (soft voting)": "Fixed fusion", "Majority vote": "Fixed fusion",
          "Most confident model": "Fixed fusion", "Weighted mean": "Learned fusion",
          "Stacking (LogReg)": "Learned fusion", STACKQ: "Learned fusion",
          "Choquet fuzzy integral": "Fuzzy integral", "Sugeno fuzzy integral": "Fuzzy integral",
          "Fuzzy TSK weighting (zero-order)": "Fuzzy inference", PROPOSED: "Fuzzy inference"}
ORDER = ["resnet50", "vit_b16", "convnext_tiny", "Mean (soft voting)", "Majority vote",
         "Most confident model", "Weighted mean", "Stacking (LogReg)", STACKQ,
         "Choquet fuzzy integral", "Sugeno fuzzy integral", "Fuzzy TSK weighting (zero-order)", PROPOSED]


def p1(x):
    return f"{100 * x:.1f}"


def p2(x):
    return f"{100 * x:.2f}"


def write(name, text):
    TAB.mkdir(exist_ok=True)
    (TAB / f"{name}.tex").write_text(text)
    print("table:", name)


def best_mask(col, higher=True):
    v = col.round(4)
    return v == (v.max() if higher else v.min())


def fmt_cell(value, is_best, fmt):
    s = fmt(value)
    return f"\\textbf{{{s}}}" if is_best else s


def family_rows(df_fmt):
    """Inserts a thin rule between method families."""
    lines, prev = [], None
    for m in ORDER:
        fam = FAMILY[m]
        if prev is not None and fam != prev:
            lines.append("\\addlinespace[2pt]")
        lines.append(df_fmt[m])
        prev = fam
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def table_data(report, counts):
    rows = [
        ("Official training / test images", f"{report['train_before']:,} / {report['test_before']:,}"),
        ("Images with at least one exact or near copy", f"{report['images_with_a_copy']:,}"),
        ("Largest group of copies", f"{report['largest_group']}"),
        ("Images in groups with conflicting labels (removed)", f"{report['label_conflict_images']}"),
        ("Duplicates within the test set (removed)", f"{report['test_duplicates_removed']}"),
        ("Training images that copy a test image (removed)", f"{report['train_removed_as_test_leak']}"),
        ("Duplicates within the training set (removed)", f"{report['train_duplicates_removed']}"),
        ("Final training / validation / test images", f"{report['train']:,} / {report['val']:,} / {report['test']:,}"),
    ]
    body = "\n".join(f"{a} & {b} \\\\" for a, b in rows)
    cls = " & ".join(CLASS_TEX[c] for c in CLASSES)
    split_rows = []
    for s, name in [("train", "Training"), ("val", "Validation"), ("test", "Test")]:
        r = counts.loc[s, CLASSES].astype(int)
        split_rows.append(f"{name} & " + " & ".join(f"{v:,}" for v in r) + f" & {r.sum():,} \\\\")
    text = f"""\\begin{{tabular}}{{@{{}}lr@{{}}}}
\\toprule
Step & Images \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}

\\vspace{{6pt}}
\\begin{{tabular}}{{@{{}}lrrrrr@{{}}}}
\\toprule
Split & {cls} & Total \\\\
\\midrule
{chr(10).join(split_rows)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_data", text)


def table_main(summary, ci):
    ci = ci.set_index("method")
    acc_best = {g: best_mask(summary[f"accuracy | {g}"]) for g in GROUPS}
    f1_best = {g: best_mask(summary[f"macro_f1 | {g}"]) for g in GROUPS}
    fmt = {}
    for m in ORDER:
        cells = [METHOD_TEX[m] + (" (ours)" if m == PROPOSED else "")]
        cells.append(f"{p1(summary.loc[m, 'accuracy | clean'])} \\,{{\\scriptsize [{p1(ci.loc[m, 'ci_low'])}, "
                     f"{p1(ci.loc[m, 'ci_high'])}]}}")
        if acc_best["clean"][m]:
            cells[-1] = "\\textbf{" + p1(summary.loc[m, "accuracy | clean"]) + "}" + cells[-1][len(p1(summary.loc[m, 'accuracy | clean'])):]
        for g in GROUPS[1:]:
            cells.append(fmt_cell(summary.loc[m, f"accuracy | {g}"], acc_best[g][m], p1))
        for g in GROUPS:
            cells.append(fmt_cell(summary.loc[m, f"macro_f1 | {g}"], f1_best[g][m], p1))
        fmt[m] = " & ".join(cells) + " \\\\"
    text = f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Accuracy (\\%)}} & \\multicolumn{{3}}{{c}}{{Macro-F1 (\\%)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Method & Clean [95\\% CI] & Seen & Unseen & Clean & Seen & Unseen \\\\
\\midrule
{family_rows(fmt)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_main", text)


def table_calibration(summary):
    cols = [("ece", False, p2), ("aurc", False, p2)]
    best = {(k, g): best_mask(summary[f"{k} | {g}"], higher=h) for k, h, _ in cols for g in GROUPS}
    fmt = {}
    for m in ORDER:
        cells = [METHOD_TEX[m] + (" (ours)" if m == PROPOSED else "")]
        for k, _, f in cols:
            for g in GROUPS:
                cells.append(fmt_cell(summary.loc[m, f"{k} | {g}"], best[(k, g)][m], f))
        fmt[m] = " & ".join(cells) + " \\\\"
    text = f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{ECE ($\\times 100$)}} & \\multicolumn{{3}}{{c}}{{AURC ($\\times 100$)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Method & Clean & Seen & Unseen & Clean & Seen & Unseen \\\\
\\midrule
{family_rows(fmt)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_calibration", text)


def table_nll(summary):
    cols = [("nll", False, lambda v: f"{v:.3f}"), ("acc@90%", True, p1)]
    best = {(k, g): best_mask(summary[f"{k} | {g}"], higher=h) for k, h, _ in cols for g in GROUPS}
    fmt = {}
    for m in ORDER:
        cells = [METHOD_TEX[m] + (" (ours)" if m == PROPOSED else "")]
        for k, _, f in cols:
            for g in GROUPS:
                cells.append(fmt_cell(summary.loc[m, f"{k} | {g}"], best[(k, g)][m], f))
        fmt[m] = " & ".join(cells) + " \\\\"
    text = f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Negative log-likelihood}} & \\multicolumn{{3}}{{c}}{{Accuracy at 90\\% coverage (\\%)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Method & Clean & Seen & Unseen & Clean & Seen & Unseen \\\\
\\midrule
{family_rows(fmt)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_nll", text)


def _p(v):
    if v == 0:
        return "$<10^{-300}$"
    if v < 1e-3:
        e = int(np.floor(np.log10(v)))
        return f"${v / 10 ** e:.1f}\\times10^{{{e}}}$"
    return f"{v:.3f}"


def table_significance(sig, comparators, name):
    lines = []
    for g in GROUPS:
        lines.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{G_SHORT[g]} {'images' if g == 'clean' else 'conditions'}}}}} \\\\")
        sub = sig[sig.group == g].set_index("compared with")
        for c in comparators:
            r = sub.loc[c]
            lines.append(f"\\quad {METHOD_TEX[c]} & ${100 * r['delta accuracy']:+.2f}$ & "
                         f"[${100 * r['ci_low']:+.2f}$, ${100 * r['ci_high']:+.2f}$] & "
                         f"{int(r['better'])} / {int(r['worse'])} & {_p(r['p-value (McNemar)'])} \\\\")
        if g != GROUPS[-1]:
            lines.append("\\addlinespace[3pt]")
    text = f"""\\begin{{tabular}}{{@{{}}lrcrr@{{}}}}
\\toprule
FRS compared with & $\\Delta$ acc. (pp) & 95\\% CI (pp) & FRS better / worse & $p$ (McNemar) \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
"""
    write(name, text)


def table_ablation(abl):
    names = {PROPOSED: "Full FRS (16 rules, learned MFs)",
             "Ablation: single rule (no fuzzy partition)": "Single rule (no fuzzy partition)",
             "Ablation: quality only (no consensus)": "Quality variables only (8 rules)",
             "Ablation: consensus only (no quality)": "Consensus variable only (2 rules)",
             "Ablation: fixed membership functions": "Fixed membership functions",
             "Ablation: no temperature scaling": "No temperature scaling"}
    lines = []
    for m in abl.index:
        cells = [names[m]]
        for g in GROUPS:
            v = abl.loc[m, f"accuracy | {g}"]
            d = "" if m == PROPOSED else f" {{\\scriptsize (${100 * (v - abl.loc[PROPOSED, f'accuracy | {g}']):+.2f}$)}}"
            cells.append(p2(v) + d)
        for g in GROUPS:
            cells.append(f"{abl.loc[m, f'nll | {g}']:.3f}")
        lines.append(" & ".join(cells) + " \\\\")
        if m == PROPOSED:
            lines.append("\\midrule")
    text = f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Accuracy (\\%) (difference to full FRS, pp)}} & \\multicolumn{{3}}{{c}}{{NLL}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Variant & Clean & Seen & Unseen & Clean & Seen & Unseen \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_ablation", text)


def table_abstention(abst):
    names = {"Mean + (1 - max p)": "Soft voting, $1-\\max p$",
             "Proposed + (1 - max p)": "FRS, $1-\\max p$",
             "Proposed + Mamdani risk": "FRS, Mamdani risk"}
    metrics = [("AURC", "AURC ($\\times100$)", lambda v: f"{100 * v:.2f}"),
               ("coverage", "Coverage (\\%)", p1),
               ("accuracy on accepted", "Accuracy on accepted (\\%)", p1),
               ("share of errors referred", "Errors referred (\\%)", p1)]
    lines = []
    for k, label, f in metrics:
        lines.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
        for r in abst.index:
            lines.append(f"\\quad {names[r]} & " + " & ".join(f(abst.loc[r, f'{k} | {g}']) for g in GROUPS) + " \\\\")
        if k != metrics[-1][0]:
            lines.append("\\addlinespace[3pt]")
    text = f"""\\begin{{tabular}}{{@{{}}lccc@{{}}}}
\\toprule
Risk score & Clean & Seen & Unseen \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_abstention", text)


def table_rules(rules):
    lines = []
    for r, row in rules.iterrows():
        cond = row["IF"].replace(" AND ", " $\\wedge$ ").replace(" is ", "=")
        imp = " / ".join(f"{row[f'importance {m}']:.2f}" for m in ["resnet50", "vit_b16", "convnext_tiny"])
        bias = " & ".join(f"${row[f'bias {c}']:+.2f}$" for c in CLASSES)
        lines.append(f"{int(r) + 1} & {cond} & {imp} & {bias} \\\\")
    text = f"""\\begin{{tabular}}{{@{{}}rp{{5.2cm}}crrrr@{{}}}}
\\toprule
Rule & IF (sharpness, noise, contrast, consensus) & Model share & \\multicolumn{{4}}{{c}}{{Class offset $b_r$}} \\\\
 & & R50 / ViT / CNX & G & M & N & P \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_rules", text)


def table_conditions(cond):
    conds = ["clean"] + [f"{c}_{s}" for c in ["gaussian_noise", "gaussian_blur", "jpeg", "low_contrast", "bias_field"]
                         for s in (1, 2, 3)]
    nice = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "jpeg": "JPEG",
            "low_contrast": "Low contrast", "bias_field": "Bias field"}
    lines = []
    for c in conds:
        name = "Clean" if c == "clean" else f"{nice[c.rsplit('_', 1)[0]]}, severity {c.rsplit('_', 1)[1]}"
        cells = [name]
        for split in ["val", "test"]:
            for m in ["resnet50", "vit_b16", "convnext_tiny"]:
                v = cond.query("split == @split and condition == @c and model == @m")["accuracy"]
                cells.append(p1(v.item()) if len(v) else "--")
        lines.append(" & ".join(cells) + " \\\\")
    text = f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Validation (\\%)}} & \\multicolumn{{3}}{{c}}{{Test (\\%)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Condition & ResNet-50 & ViT-B/16 & ConvNeXt-T & ResNet-50 & ViT-B/16 & ConvNeXt-T \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
"""
    write("tab_conditions", text)


# ---------------------------------------------------------------------------
def refit_tables_and_numbers(summary, abl):
    """Tables and macros from refit_fusion.py (image-clustered intervals, five re-fits of the fusion stage)."""
    n = {}
    acc = pd.read_csv(DATA / "refit_group_accuracy.csv")
    cl = pd.read_csv(DATA / "refit_clustered_differences.csv")
    met = pd.read_csv(DATA / "metrics_all_conditions.csv")
    shares = pd.read_csv(DATA / "refit_model_shares.csv")
    gk = {"clean": "Clean", "seen corruptions": "Seen", "unseen corruptions": "Unseen"}

    # deterministic comparisons with ViT-B/16 (identical in the reported run and in the re-run)
    det = {"StackQ": STACKQ, "Choquet": "Choquet fuzzy integral", "Sugeno": "Sugeno fuzzy integral", "Mean": "Mean (soft voting)"}
    lines = []
    for k, m in det.items():
        cells = [METHOD_TEX[m]]
        for g, gs in gk.items():
            r = cl[(cl.a == m) & (cl.b == "vit_b16") & (cl.group == g)].iloc[0]
            cells.append(f"${r.delta_pp:+.2f}$ {{\\scriptsize [${r.ci_low_pp:+.2f}$, ${r.ci_high_pp:+.2f}$]}}")
            n[f"c{k}{gs}"], n[f"cLo{k}{gs}"], n[f"cHi{k}{gs}"] = (f"{r.delta_pp:+.2f}", f"{r.ci_low_pp:+.2f}",
                                                                  f"{r.ci_high_pp:+.2f}")
        lines.append(" & ".join(cells) + " \\\\")
    write("tab_clustered", f"""\\begin{{tabular}}{{@{{}}lccc@{{}}}}
\\toprule
Method minus ViT-B/16 & Clean & Seen & Unseen \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
""")

    # five re-fits: accuracy of the learned fuzzy methods, reported run vs re-fits
    rows = [("ViT-B/16", "vit_b16", "vit_b16", None), ("Stacking (LR + quality)", STACKQ, STACKQ, None),
            ("FRS", PROPOSED, "FRS", None), ("FRS, single rule", None, "FRS single rule",
                                              "Ablation: single rule (no fuzzy partition)"),
            ("Zero-order TSK weighting", "Fuzzy TSK weighting (zero-order)", "Zero-order TSK", None)]
    lines = []
    for lab, rep, ref, ablname in rows:
        cells = [lab]
        for g in GROUPS:
            v = abl.loc[ablname, f"accuracy | {g}"] if ablname else summary.loc[rep, f"accuracy | {g}"]
            cells.append(p1(v))
        for g in GROUPS:
            a = 100 * acc[(acc.method == ref) & (acc.group == g)]["accuracy"]
            cells.append(f"{a.iloc[0]:.1f}" if len(a) == 1 else f"{a.mean():.1f} {{\\scriptsize ({a.min():.1f}--{a.max():.1f})}}")
        lines.append(" & ".join(cells) + " \\\\")
    write("tab_refit", f"""\\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{Reported run (Colab)}} & \\multicolumn{{3}}{{c}}{{Five re-fits: mean (min--max)}} \\\\
\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}
Method & Clean & Seen & Unseen & Clean & Seen & Unseen \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
""")

    # macros summarising the re-fits
    def summ(b, g):
        s = cl[(cl.a == "FRS") & (cl.b == b) & (cl.group == g)]
        return s, int((s.ci_high_pp < 0).sum()), int((s.ci_low_pp > 0).sum()), int((s.delta_pp < 0).sum())
    for key, b in [("Part", "FRS single rule"), ("Stack", STACKQ), ("Vit", "vit_b16")]:
        for g, gs in gk.items():
            s, sig_neg, sig_pos, neg = summ(b, g)
            n[f"rf{key}{gs}Min"], n[f"rf{key}{gs}Max"] = f"{s.delta_pp.min():+.2f}", f"{s.delta_pp.max():+.2f}"
            n[f"rf{key}{gs}SigNeg"], n[f"rf{key}{gs}SigPos"], n[f"rf{key}{gs}Neg"] = str(sig_neg), str(sig_pos), str(neg)
    n["rfN"] = str(acc.seed[acc.seed != "-"].nunique())
    for ref, k in [("FRS", "FRS"), ("FRS single rule", "Single"), ("Zero-order TSK", "TSKzero")]:
        for g, gs in gk.items():
            a = 100 * acc[(acc.method == ref) & (acc.group == g)]["accuracy"]
            n[f"rf{k}{gs}Lo"], n[f"rf{k}{gs}Hi"] = f"{a.min():.1f}", f"{a.max():.1f}"
    w = shares.pivot_table(index=["seed", "condition"], columns="model", values="share")
    n["rfVitLargest"], n["rfVitCells"] = str(int((w.idxmax(axis=1) == "vit_b16").sum())), str(len(w))
    mean = shares.groupby(["condition", "model"])["share"].mean().unstack()
    n["rfVitShareLo"], n["rfVitShareHi"] = f"{mean.vit_b16.min():.2f}", f"{mean.vit_b16.max():.2f}"
    n["rfVitShareAllLo"], n["rfVitShareAllHi"] = f"{shares[shares.model == 'vit_b16'].share.min():.2f}", \
        f"{shares[shares.model == 'vit_b16'].share.max():.2f}"
    # per-condition accuracies of the reported run at the highest severity
    t = met.set_index(["method", "condition"])["accuracy"]
    for c, k in [("gaussian_noise_3", "NoiseThree"), ("gaussian_blur_3", "BlurThree"), ("jpeg_3", "JpegThree"),
                 ("low_contrast_3", "ContrastThree"), ("bias_field_3", "BiasThree")]:
        n[f"accFRS{k}"] = p1(t[(PROPOSED, c)])
        n[f"accStackQ{k}"] = p1(t[(STACKQ, c)])
    return n


# ---------------------------------------------------------------------------
def n_missed(cm, method, condition="gaussian_noise_3"):
    """Tumour images (glioma, meningioma, pituitary) predicted as 'no tumour'."""
    sub = cm[(cm.method == method) & (cm.condition == condition)].set_index("true")
    return int(sub.loc[["glioma", "meningioma", "pituitary"], "notumor"].sum())


def numbers(report, counts, summary, ci, sig, abl, abst, mf, rules, cond, cm, meta, hist):
    """Macros for every number quoted in the text: \\N{name}."""
    n = {}
    S = lambda m, k, g: summary.loc[m, f"{k} | {g}"]  # noqa: E731
    total = report["train_before"] + report["test_before"]
    n.update({
        "nTotal": f"{total:,}", "nTrainBefore": f"{report['train_before']:,}",
        "nTestBefore": f"{report['test_before']:,}", "nWithCopy": f"{report['images_with_a_copy']:,}",
        "pctWithCopy": f"{100 * report['images_with_a_copy'] / total:.1f}",
        "nLargestGroup": str(report["largest_group"]), "nConflict": str(report["label_conflict_images"]),
        "nTestDup": str(report["test_duplicates_removed"]),
        "pctTestDup": f"{100 * report['test_duplicates_removed'] / report['test_before']:.1f}",
        "nTrainLeak": str(report["train_removed_as_test_leak"]),
        "pctTrainLeak": f"{100 * report['train_removed_as_test_leak'] / report['train_before']:.1f}",
        "nTrainDup": str(report["train_duplicates_removed"]), "nTrainAfter": f"{report['train_after']:,}",
        "nTrain": f"{report['train']:,}", "nVal": f"{report['val']:,}", "nTest": f"{report['test']:,}",
        "nTestTumour": f"{int(counts.loc['test', ['glioma', 'meningioma', 'pituitary']].sum()):,}",
        "nTestNoTumour": str(int(counts.loc["test", "notumor"])),
        "pctTestNoTumour": f"{100 * counts.loc['test', 'notumor'] / counts.loc['test', CLASSES].sum():.1f}",
        "nTrainNoTumour": str(int(counts.loc["train", "notumor"])),
        "pctTrainNoTumour": f"{100 * counts.loc['train', 'notumor'] / counts.loc['train', CLASSES].sum():.1f}",
        "nValPooled": f"{7 * report['val']:,}", "nTestConditions": f"{16 * report['test']:,}",
    })
    short = {"resnet50": "ResNet", "vit_b16": "ViT", "convnext_tiny": "ConvNeXt"}
    for m, s in short.items():
        v = cond.query("split == 'val' and condition == 'clean' and model == @m")["accuracy"].item()
        t = summary.loc[m, "accuracy | clean"]
        n[f"val{s}"] = p1(v)
        n[f"gap{s}"] = f"{100 * v - float(p1(t)):.1f}"
        b = hist[hist.model == m].sort_values("val_loss").iloc[0]
        n[f"bestEpoch{s}"] = str(int(b["epoch"]))
        n[f"temp{s}"] = f"{meta['temperatures'][m]:.2f}"
    key = {"ResNet": "resnet50", "ViT": "vit_b16", "ConvNeXt": "convnext_tiny", "Mean": "Mean (soft voting)",
           "Majority": "Majority vote", "Weighted": "Weighted mean", "MaxConf": "Most confident model",
           "Stack": "Stacking (LogReg)", "StackQ": STACKQ, "Choquet": "Choquet fuzzy integral",
           "Sugeno": "Sugeno fuzzy integral", "TSKzero": "Fuzzy TSK weighting (zero-order)", "FRS": PROPOSED}
    gk = {"clean": "Clean", "seen corruptions": "Seen", "unseen corruptions": "Unseen"}
    cidx = ci.set_index("method")
    for k, m in key.items():
        for g, gs in gk.items():
            n[f"acc{k}{gs}"] = p1(S(m, "accuracy", g))
            n[f"ece{k}{gs}"] = p2(S(m, "ece", g))
            n[f"nll{k}{gs}"] = f"{S(m, 'nll', g):.3f}"
            n[f"aurc{k}{gs}"] = p2(S(m, "aurc", g))
            n[f"fone{k}{gs}"] = p1(S(m, "macro_f1", g))
        n[f"ciLo{k}"] = p1(cidx.loc[m, "ci_low"])
        n[f"ciHi{k}"] = p1(cidx.loc[m, "ci_high"])
    # paired comparisons of FRS
    sk = {"ViT": "vit_b16", "Mean": "Mean (soft voting)", "StackQ": STACKQ, "Choquet": "Choquet fuzzy integral",
          "TSKzero": "Fuzzy TSK weighting (zero-order)", "ConvNeXt": "convnext_tiny", "ResNet": "resnet50",
          "Weighted": "Weighted mean"}
    for k, c in sk.items():
        for g, gs in gk.items():
            r = sig[(sig.group == g) & (sig["compared with"] == c)].iloc[0]
            n[f"d{k}{gs}"] = f"{100 * r['delta accuracy']:+.2f}"
            n[f"b{k}{gs}"] = str(int(r["better"]))
            n[f"w{k}{gs}"] = str(int(r["worse"]))
            n[f"p{k}{gs}"] = _p(float(r["p-value (McNemar)"])).replace("$", "")
            n[f"lo{k}{gs}"] = f"{100 * r['ci_low']:+.2f}"
            n[f"hi{k}{gs}"] = f"{100 * r['ci_high']:+.2f}"
    # ablations
    ak = {"Single": "Ablation: single rule (no fuzzy partition)", "Quality": "Ablation: quality only (no consensus)",
          "Consensus": "Ablation: consensus only (no quality)", "FixedMF": "Ablation: fixed membership functions",
          "NoTemp": "Ablation: no temperature scaling"}
    for k, a in ak.items():
        for g, gs in gk.items():
            n[f"abl{k}{gs}"] = p1(abl.loc[a, f"accuracy | {g}"])
            n[f"dabl{k}{gs}"] = f"{100 * (abl.loc[a, f'accuracy | {g}'] - abl.loc[PROPOSED, f'accuracy | {g}']):+.2f}"
    # abstention
    rk = {"MeanMaxp": "Mean + (1 - max p)", "FRSMaxp": "Proposed + (1 - max p)", "FRSMamdani": "Proposed + Mamdani risk"}
    for k, r in rk.items():
        for g, gs in gk.items():
            n[f"ab{k}Aurc{gs}"] = p2(abst.loc[r, f"AURC | {g}"])
            n[f"ab{k}Cov{gs}"] = p1(abst.loc[r, f"coverage | {g}"])
            n[f"ab{k}Acc{gs}"] = p1(abst.loc[r, f"accuracy on accepted | {g}"])
            n[f"ab{k}Ref{gs}"] = p1(abst.loc[r, f"share of errors referred | {g}"])
    # membership functions and rules
    shift = (mf["center"] - mf["initial center"]).abs()
    n["mfMaxShift"] = f"{shift.max():.3f}"
    n["mfSigmaMin"] = f"{mf['sigma'].min():.2f}"
    n["mfSigmaMax"] = f"{mf['sigma'].max():.2f}"
    n["mfConsHighSigma"] = f"{mf.set_index(['variable', 'term']).loc[('consensus', 'high'), 'sigma']:.2f}"
    for m, s in short.items():
        col = rules[f"importance {m}"]
        n[f"rule{s}Min"], n[f"rule{s}Max"] = f"{col.min():.2f}", f"{col.max():.2f}"
    n["frsBestEpoch"] = str(meta["proposed_best_epoch"])
    n["ruleMeningMin"], n["ruleMeningMax"] = f"{rules['bias meningioma'].min():+.2f}", f"{rules['bias meningioma'].max():+.2f}"
    n["ruleGliomaMin"], n["ruleGliomaMax"] = f"{rules['bias glioma'].min():+.2f}", f"{rules['bias glioma'].max():+.2f}"
    # derived comparisons quoted in the text
    ratios = [abst.loc["Proposed + Mamdani risk", f"AURC | {g}"] / abst.loc["Proposed + (1 - max p)", f"AURC | {g}"]
              for g in GROUPS]
    n["abRatioMin"], n["abRatioMax"] = f"{min(ratios):.1f}", f"{max(ratios):.1f}"
    single = "Ablation: single rule (no fuzzy partition)"
    for g, gs in gk.items():
        # contribution of the fuzzy partition = full FRS minus its single-rule version
        n[f"dPartition{gs}"] = f"{100 * (abl.loc[PROPOSED, f'accuracy | {g}'] - abl.loc[single, f'accuracy | {g}']):+.2f}"
        n[f"dSingleVsStackQ{gs}"] = f"{100 * (abl.loc[single, f'accuracy | {g}'] - S(STACKQ, 'accuracy', g)):+.2f}"
        n[f"dStackQVsViT{gs}"] = f"{100 * (S(STACKQ, 'accuracy', g) - S('vit_b16', 'accuracy', g)):+.1f}"
        n[f"dChoquetVsViT{gs}"] = f"{100 * (S('Choquet fuzzy integral', 'accuracy', g) - S('vit_b16', 'accuracy', g)):+.1f}"
    fusion = [m for m in ORDER if m not in ("resnet50", "vit_b16", "convnext_tiny")]
    n["accFusionCleanMin"] = p1(min(S(m, "accuracy", "clean") for m in fusion))
    n["accFusionCleanMax"] = p1(max(S(m, "accuracy", "clean") for m in fusion))
    learned = ["Stacking (LogReg)", STACKQ, PROPOSED]
    n["eceLearnedCleanMin"] = p2(min(S(m, "ece", "clean") for m in learned))
    n["eceLearnedCleanMax"] = p2(max(S(m, "ece", "clean") for m in learned))
    n["nllLearnedCleanMin"] = f"{min(S(m, 'nll', 'clean') for m in learned):.2f}"
    n["nllLearnedCleanMax"] = f"{max(S(m, 'nll', 'clean') for m in learned):.2f}"
    n["nllMeanCleanTwo"] = f"{S('Mean (soft voting)', 'nll', 'clean'):.2f}"
    n["missedRatioNoiseThree"] = f"{n_missed(cm, 'Mean (soft voting)') / n_missed(cm, PROPOSED):.1f}"
    if (DATA / "refit_group_accuracy.csv").exists():
        n.update(refit_tables_and_numbers(summary, abl))
    # missed tumours (tumour images predicted as 'no tumour')
    for (m, c), sub in cm.groupby(["method", "condition"]):
        M = sub.set_index("true").loc[CLASSES, CLASSES].to_numpy()
        missed, tum = int(M[[0, 1, 3], 2].sum()), int(M[[0, 1, 3]].sum())
        k = ("Mean" if m.startswith("Mean") else "FRS") + ("Clean" if c == "clean" else "NoiseThree")
        n[f"missed{k}"] = str(missed)
        n[f"pctMissed{k}"] = f"{100 * missed / tum:.1f}"
        n[f"acc{k}Cm"] = p1(np.trace(M) / M.sum())
    # single-model extremes used in the text
    t = cond[cond.split == "test"].set_index(["condition", "model"])["accuracy"]
    n["accResNetNoiseThree"] = p1(t[("gaussian_noise_3", "resnet50")])
    n["accViTNoiseThree"] = p1(t[("gaussian_noise_3", "vit_b16")])
    n["accConvNeXtNoiseThree"] = p1(t[("gaussian_noise_3", "convnext_tiny")])
    n["accViTJpegThree"] = p1(t[("jpeg_3", "vit_b16")])
    n["accConvNeXtJpegThree"] = p1(t[("jpeg_3", "convnext_tiny")])
    n["accViTContrastThree"] = p1(t[("low_contrast_3", "vit_b16")])
    n["accConvNeXtContrastThree"] = p1(t[("low_contrast_3", "convnext_tiny")])
    n["accViTBlurThree"] = p1(t[("gaussian_blur_3", "vit_b16")])
    n["accViTBiasThree"] = p1(t[("bias_field_3", "vit_b16")])
    n["accConvNeXtBiasThree"] = p1(t[("bias_field_3", "convnext_tiny")])
    v = cond[cond.split == "val"].set_index(["condition", "model"])["accuracy"]
    n["valResNetNoiseThree"] = p1(v[("gaussian_noise_3", "resnet50")])

    lines = ["% Generated by scripts/make_tables.py from data/ -- do not edit by hand.",
             "% Usage in the text: \\N{accFRSClean} -> 95.2 (an undefined name prints ??name?? and warns).",
             "\\makeatletter",
             "\\DeclareRobustCommand{\\N}[1]{\\@ifundefined{num@#1}{\\textbf{??#1??}\\PackageWarning{numbers}{Undefined number #1}}{\\csname num@#1\\endcsname}}",
             "\\makeatother"]
    for k, val in sorted(n.items()):
        lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{val}}}")
    (TAB / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"numbers.tex: {len(n)} macros")
    return n


def main():
    report = json.loads((DATA / "dedup_report.json").read_text())
    meta = json.loads((DATA / "run_meta.json").read_text())
    counts = pd.read_csv(DATA / "class_counts.csv", index_col=0)
    summary = pd.read_csv(DATA / "summary_by_group.csv", index_col=0)
    ci = pd.read_csv(DATA / "clean_accuracy_ci.csv")
    sig = pd.read_csv(DATA / "significance.csv")
    abl = pd.read_csv(DATA / "ablation.csv", index_col=0)
    abst = pd.read_csv(DATA / "abstention_summary.csv", index_col=0)
    mf = pd.read_csv(DATA / "membership_functions.csv")
    rules = pd.read_csv(DATA / "rules_top10.csv", index_col=0)
    cond = pd.read_csv(DATA / "single_model_accuracy_by_condition.csv")
    cm = pd.read_csv(DATA / "confusion_matrices.csv")
    hist = pd.read_csv(DATA / "training_history.csv")
    assert list(summary.index) == ORDER or set(summary.index) == set(ORDER)

    table_data(report, counts)
    table_main(summary, ci)
    table_calibration(summary)
    table_nll(summary)
    table_significance(sig, ["vit_b16", "Mean (soft voting)", STACKQ, "Choquet fuzzy integral",
                             "Fuzzy TSK weighting (zero-order)"], "tab_significance")
    table_significance(sig, ["resnet50", "vit_b16", "convnext_tiny", "Mean (soft voting)", "Weighted mean",
                             STACKQ, "Choquet fuzzy integral", "Fuzzy TSK weighting (zero-order)"],
                       "tab_significance_full")
    table_ablation(abl)
    table_abstention(abst)
    table_rules(rules)
    table_conditions(cond)
    numbers(report, counts, summary, ci, sig, abl, abst, mf, rules, cond, cm, meta, hist)


if __name__ == "__main__":
    main()
