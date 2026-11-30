"""Extracts every number used in the paper from the executed experiment notebooks.

No number in the paper is typed by hand: this script reads the outputs stored in the executed
Colab notebooks of the experiment (MRI_Fuzzy_Fusion/results/colab_v2), writes them to data/*.csv
and data/*.json, and checks them for internal consistency. make_tables.py and make_figures.py
then build all tables, figures and in-text numbers from these files.

Run from the folder that contains scripts/ and data/:  python scripts/extract_results.py
"""
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent.parent


def find_run():
    """Folder with the executed notebooks: repository layout first, then the original project layout."""
    for candidate in (PAPER.parent / "results" / "colab_v2",
                      PAPER.parent / "MRI_Fuzzy_Fusion" / "results" / "colab_v2"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("executed notebooks not found (expected results/colab_v2)")


RUN = find_run()
DATA = PAPER / "data"
NB1 = RUN / "01_train_and_extract.ipynb"
NB2 = RUN / "02_fusion_experiments.ipynb"


# ---------------------------------------------------------------------------
# Reading notebook outputs
# ---------------------------------------------------------------------------
class _TableParser(HTMLParser):
    """Minimal HTML table parser (pandas DataFrame.to_html output)."""

    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell, self._in_cell, self._section = [], None, "", False, None
        self._span = 1

    def handle_starttag(self, tag, attrs):
        if tag in ("thead", "tbody"):
            self._section = tag
        elif tag == "tr":
            self._row = []
        elif tag in ("th", "td"):
            self._in_cell, self._cell = True, ""
            self._span = int(dict(attrs).get("colspan", 1))

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self._row is not None:
            self._row.extend([self._cell.strip()] * self._span)  # expand merged header cells
            self._in_cell = False
        elif tag == "tr" and self._row is not None:
            self.rows.append((self._section, self._row))
            self._row = None

    def handle_data(self, data):
        if self._in_cell:
            self._cell += data


def html_table(html):
    """DataFrame from a pandas HTML table with a single-level index.

    Multi-level column headers are joined as 'level0 | level1' (e.g. 'AURC | clean')."""
    p = _TableParser()
    p.feed(html)
    head = [r for s, r in p.rows if s == "thead"]
    body = [r for s, r in p.rows if s == "tbody"]
    width = len(body[0])
    index_name = next((r[0] for r in head if r and r[0] and all(not c for c in r[1:])), "index")
    levels = [r for r in head if any(r[1:])]  # header rows that name columns
    columns = [" | ".join(r[j] for r in levels if len(r) == width and r[j]) for j in range(1, width)]
    df = pd.DataFrame([r[1:] for r in body], index=[r[0] for r in body], columns=columns)
    df.index.name = index_name
    return df


def outputs(nb_path):
    nb = json.loads(Path(nb_path).read_text())
    return nb["cells"]


def html_outputs(cells, cell_index):
    return ["".join(o["data"]["text/html"]) for o in cells[cell_index].get("outputs", [])
            if "text/html" in o.get("data", {})]


def stream_text(cells, cell_index=None):
    idx = range(len(cells)) if cell_index is None else [cell_index]
    out = []
    for i in idx:
        for o in cells[i].get("outputs", []):
            if o.get("output_type") == "stream" and o.get("name") == "stdout":
                out.append("".join(o["text"]))
    return "".join(out)


def to_float(df):
    return df.apply(pd.to_numeric)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def main():
    DATA.mkdir(exist_ok=True)
    c1, c2 = outputs(NB1), outputs(NB2)

    # --- Notebook 1: data cleaning, splits, training, single-model accuracy per condition ----------
    log1 = stream_text(c1)
    report = json.loads(re.search(r"\{\s*\"train_before\".*?\}", log1, re.S).group(0))
    (DATA / "dedup_report.json").write_text(json.dumps(report, indent=2))

    counts = to_float(html_table(html_outputs(c1, 5)[0]))
    counts.to_csv(DATA / "class_counts.csv")

    epochs = [dict(model=m, epoch=int(e), train_acc=float(ta), val_loss=float(vl), val_acc=float(va))
              for m, e, ta, vl, va in re.findall(
                  r"(\w+) \| epoch (\d+): train acc ([\d.]+), val loss ([\d.]+), val acc ([\d.]+)", log1)]
    pd.DataFrame(epochs).drop_duplicates().to_csv(DATA / "training_history.csv", index=False)

    cond_rows = []
    for split, cond, rest in re.findall(r"^(val|test)\s+(\w+?)\s+((?:\w+=[\d.]+\s*)+)$", log1, re.M):
        for model, acc in re.findall(r"(\w+)=([\d.]+)", rest):
            cond_rows.append(dict(split=split, condition=cond, model=model, accuracy=float(acc)))
    cond = pd.DataFrame(cond_rows).drop_duplicates()
    cond.to_csv(DATA / "single_model_accuracy_by_condition.csv", index=False)

    # --- Notebook 2: fusion experiment -------------------------------------------------------------
    log2 = stream_text(c2)
    temps = re.search(r"Temperatures: (\{.*?\})", log2).group(1)
    meta = {"temperatures": json.loads(temps.replace("'", '"')),
            "proposed_best_epoch": int(re.search(r"best epoch (\d+)", log2).group(1)),
            "predictions_file": re.search(r"preds_seed(\d+)\.npz", "".join(
                "".join(o.get("text", [])) for o in c2[2].get("outputs", []))).group(0)}
    (DATA / "run_meta.json").write_text(json.dumps(meta, indent=2))

    t_acc, t_cal = html_outputs(c2, 6)
    summary = pd.concat([to_float(html_table(t_acc)), to_float(html_table(t_cal))], axis=1)
    summary.index.name = "method"
    summary.to_csv(DATA / "summary_by_group.csv")

    ci = html_table(html_outputs(c2, 9)[0]).reset_index(drop=True)
    ci[["ci_low", "ci_high"]] = ci["95% CI"].str.extract(r"\[([\d.]+); ([\d.]+)\]").astype(float)
    ci["accuracy"] = ci["accuracy"].astype(float)
    ci.drop(columns="95% CI").to_csv(DATA / "clean_accuracy_ci.csv", index=False)

    sig = html_table(html_outputs(c2, 11)[0]).reset_index(drop=True)
    sig[["ci_low", "ci_high"]] = sig["95% CI"].str.extract(r"\[([-+\d.]+); ([-+\d.]+)\]").astype(float)
    sig[["better", "worse"]] = sig["better/worse (images)"].str.extract(r"(\d+)/(\d+)").astype(int)
    sig["delta accuracy"] = sig["delta accuracy"].astype(float)
    sig["p-value (McNemar)"] = sig["p-value (McNemar)"].astype(float)
    sig.drop(columns=["95% CI", "better/worse (images)"]).to_csv(DATA / "significance.csv", index=False)

    abst = to_float(html_table(html_outputs(c2, 17)[0]))
    abst.to_csv(DATA / "abstention_summary.csv")

    abl = to_float(html_table(html_outputs(c2, 22)[0]))
    abl.to_csv(DATA / "ablation.csv")

    mf = html_table(html_outputs(c2, 24)[0]).reset_index(drop=True)
    for col in ["center", "sigma", "initial center"]:
        mf[col] = mf[col].astype(float)
    mf.to_csv(DATA / "membership_functions.csv", index=False)

    rules = html_table(html_outputs(c2, 25)[0])
    rules.index.name = "rule"
    rules.to_csv(DATA / "rules_top10.csv")

    expl = stream_text(c2, 26)
    (DATA / "explanations_gaussian_noise_3.txt").write_text(expl)

    check(report, counts, cond, summary, ci, abst)
    print("Extracted to", DATA)


# ---------------------------------------------------------------------------
# Consistency checks: the extracted numbers must agree with each other
# ---------------------------------------------------------------------------
def check(report, counts, cond, summary, ci, abst):
    # cleaning report adds up
    assert report["train_before"] - report["label_conflict_images"] >= 0
    assert report["train"] + report["val"] == report["train_after"]
    assert report["test"] == report["test_after"]
    # class counts agree with the split sizes
    for split in ["train", "val", "test"]:
        assert int(counts.loc[split].sum()) == report[split], split
    # single-model clean test accuracy (notebook 1) == summary table (notebook 2) to 3 decimals
    for m in ["resnet50", "vit_b16", "convnext_tiny"]:
        a = cond.query("split == 'test' and condition == 'clean' and model == @m")["accuracy"].item()
        assert abs(a - summary.loc[m, "accuracy | clean"]) < 6e-4, m
        b = ci.set_index("method").loc[m, "accuracy"]
        assert abs(b - summary.loc[m, "accuracy | clean"]) < 1e-9, m
    # group means of single models (notebook 2) == mean over the per-condition accuracies (notebook 1)
    groups = {"seen corruptions": ["gaussian_noise", "gaussian_blur"],
              "unseen corruptions": ["jpeg", "low_contrast", "bias_field"]}
    for g, names in groups.items():
        sub = cond[(cond.split == "test") & cond.condition.str.rsplit("_", n=1).str[0].isin(names)]
        for m in ["resnet50", "vit_b16", "convnext_tiny"]:
            mean = sub[sub.model == m]["accuracy"].mean()
            assert abs(mean - summary.loc[m, f"accuracy | {g}"]) < 1e-3, (g, m, mean)
    # abstention: AURC of 'Proposed + (1 - max p)' equals the AURC of the proposed method in the summary,
    # and AURC of 'Mean + (1 - max p)' equals that of soft voting
    pairs = {"Proposed + (1 - max p)": "Proposed: fuzzy rule-based stacking (TSK-1)",
             "Mean + (1 - max p)": "Mean (soft voting)"}
    for g in ["clean", "seen corruptions", "unseen corruptions"]:
        for risk, method in pairs.items():
            a, s = abst.loc[risk, f"AURC | {g}"], summary.loc[method, f"aurc | {g}"]
            assert abs(a - s) < 1e-3, (g, risk, a, s)
    # every method in the summary has a clean-test confidence interval that contains its accuracy
    c = ci.set_index("method")
    assert set(c.index) == set(summary.index)
    assert ((c["ci_low"] <= c["accuracy"]) & (c["accuracy"] <= c["ci_high"])).all()
    print("consistency checks passed")


if __name__ == "__main__":
    sys.exit(main())
