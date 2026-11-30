"""Builds notebooks/*.ipynb from the cells below (python scripts/build_notebooks.py)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

SETUP = '''# --- Paths (Colab + Google Drive, or local) ---
import os, sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
# Set this manually only if automatic search fails, e.g. Path("/content/drive/MyDrive/thesis/MRI_Fuzzy_Fusion")
PROJECT_DIR = None

def find_project(root, max_depth=4):
    """Finds a folder containing src/corruptions.py (unique to this project) anywhere under root (up to max_depth levels)."""
    root = Path(root)
    for depth in range(max_depth + 1):
        hits = sorted(root.glob("/".join(["*"] * depth + ["src", "corruptions.py"])))
        if hits:
            return hits[0].parent.parent
    return None

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    if PROJECT_DIR is None:
        PROJECT_DIR = find_project("/content/drive/MyDrive")
    if PROJECT_DIR is None:
        # Project is not on Drive yet: upload MRI_Fuzzy_Fusion.zip, it is unpacked into My Drive
        import zipfile
        from google.colab import files
        print("Project folder not found on Google Drive. Please choose MRI_Fuzzy_Fusion.zip in the dialog below.")
        uploaded = files.upload()
        zips = [name for name in uploaded if name.lower().endswith(".zip")]
        if zips:
            target = Path("/content/drive/MyDrive")
            with zipfile.ZipFile(zips[0]) as zf:
                names = zf.namelist()
                has_top = all(n.startswith("MRI_Fuzzy_Fusion/") for n in names)
                zf.extractall(target if has_top else target / "MRI_Fuzzy_Fusion")
            PROJECT_DIR = find_project(target)
            print("Unpacked to", PROJECT_DIR)
elif PROJECT_DIR is None:
    PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

if PROJECT_DIR is None or not (Path(PROJECT_DIR) / "src" / "corruptions.py").exists():
    top = "/content/drive/MyDrive" if IN_COLAB else str(Path.cwd())
    print("Top-level contents of", top, ":", sorted(p.name for p in Path(top).iterdir())[:50])
    raise FileNotFoundError(
        "Project not found. Upload the UNZIPPED MRI_Fuzzy_Fusion folder (it must contain src/, "
        "notebooks/, README.md) to Google Drive, or set PROJECT_DIR manually at the top of this cell.")
PROJECT_DIR = Path(PROJECT_DIR)
sys.path.insert(0, str(PROJECT_DIR))
RESULTS = PROJECT_DIR / "results"
for sub in ["preds", "checkpoints", "tables", "figures"]:
    (RESULTS / sub).mkdir(parents=True, exist_ok=True)
print("Project:", PROJECT_DIR)'''

nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md("""# Notebook 1. Data preparation, fine-tuning and prediction extraction

**Requires a GPU** (Colab: `Runtime → Change runtime type → T4 GPU`).

What this notebook does:
1. Downloads the Brain Tumor MRI Dataset and **removes duplicates**, including test images leaked into the training set.
2. Splits the data into **train / val / test**. The test set is never used for training or for tuning.
3. Fine-tunes three pre-trained models: **ResNet-50, ViT-B/16, ConvNeXt-Tiny**. The best epoch is selected on validation.
4. Runs the models on clean and corrupted images and saves logits to `results/preds/preds_seed<N>.npz`.

The notebook can be re-run safely: already trained models are loaded from `results/checkpoints`.
Runtime on a T4: about 40–60 minutes per seed."""),
    code("!pip install -q timm kagglehub"),
    code(SETUP),
    code('''import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from src import config, data, train, plots
from src.corruptions import apply_condition

cfg = config.TrainConfig()
device = train.get_device()
print("Device:", device, "| seeds:", cfg.seeds)'''),
    md("## 1. Data: download, duplicate removal, split"),
    code('''import shutil
DEDUP_VERSION = f"thumb_rmse_{cfg.dup_threshold}"
split_path, report_path = RESULTS / "splits.csv", RESULTS / "dedup_report.json"
old_report = json.loads(report_path.read_text()) if report_path.exists() else {}
if split_path.exists() and old_report.get("dedup_version") != DEDUP_VERSION:
    # Results from an older data-cleaning version: move them away instead of reusing them
    archive = RESULTS / "old_v1"
    archive.mkdir(exist_ok=True)
    for name in ["splits.csv", "dedup_report.json", "preds", "checkpoints", "tables", "figures"]:
        if (RESULTS / name).exists():
            shutil.move(str(RESULTS / name), str(archive / name))
    for sub in ["preds", "checkpoints", "tables", "figures"]:
        (RESULTS / sub).mkdir(parents=True, exist_ok=True)
    print("Old results (previous data cleaning) moved to", archive)

if split_path.exists():
    splits = pd.read_csv(split_path)
    report = json.loads(report_path.read_text())
else:
    train_dir, test_dir = data.download_dataset()
    splits, report = data.make_splits(train_dir, test_dir, cfg.val_fraction, cfg.dup_threshold)
    report["dedup_version"] = DEDUP_VERSION
    splits.to_csv(split_path, index=False)
    report_path.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
pd.crosstab(splits["split"], splits["label"].map(dict(enumerate(config.CLASS_NAMES))))'''),
    md("> The table above and the cleaning report go into the **Data** chapter: how many duplicates were found and how many images remain."),
    code('''images = {s: data.load_gray_cache(splits.loc[splits.split == s, "path"]) for s in ["train", "val", "test"]}
labels = {s: splits.loc[splits.split == s, "label"].to_numpy() for s in ["train", "val", "test"]}
{s: v.shape for s, v in images.items()}'''),
    code('''# Corruption examples (thesis figure)
conds = ["clean"] + [f"{c}_3" for c in config.SEEN_CORRUPTIONS + config.UNSEEN_CORRUPTIONS]
plots.corruption_examples(images["test"][0], conds, apply_condition, RESULTS / "figures");'''),
    md("## 2. Fine-tuning and logit extraction"),
    code('''for seed in cfg.seeds:
    pred_path = RESULTS / "preds" / f"preds_seed{seed}.npz"
    if pred_path.exists():
        print(f"seed {seed}: predictions already exist, skipping")
        continue
    models = {}
    for name in config.MODEL_NAMES:
        ckpt = RESULTS / "checkpoints" / f"{name}_seed{seed}.pt"
        if ckpt.exists():
            model = train.build_model(name, pretrained=False)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            models[name] = model.to(device)
            print(f"{name} seed {seed}: loaded from {ckpt.name}")
        else:
            models[name], hist = train.train_model(
                name, images["train"], labels["train"], images["val"], labels["val"],
                cfg, seed, device, save_path=ckpt)
            hist.to_csv(RESULTS / "tables" / f"history_{name}_seed{seed}.csv", index=False)
    out = train.extract_all(models, {"val": images["val"], "test": images["test"]},
                            {"val": labels["val"], "test": labels["test"]}, device)
    np.savez_compressed(pred_path, **out)
    print("Saved:", pred_path)
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()'''),
    code('''# Training curves (thesis figure)
import glob
hist_files = sorted(glob.glob(str(RESULTS / "tables" / "history_*_seed*.csv")))
if hist_files:
    history = pd.concat(pd.read_csv(f) for f in hist_files)
    plots.training_curves(history[history.seed == cfg.seeds[0]], RESULTS / "figures")
    display(history.groupby(["model", "seed"]).agg(best_val_acc=("val_acc", "max"), best_val_loss=("val_loss", "min")))'''),
    md("Done. Now open **`02_fusion_experiments.ipynb`**; it runs on CPU, no GPU needed."),
]

nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md("""# Notebook 2. Fuzzy fusion experiments

No GPU needed. Uses the saved logits from `results/preds/`.

**Protocol (important for the defence):**
- Model temperatures, weights, stacking and the fuzzy system are fitted **on validation only** (clean images + "seen" corruptions: noise and blur).
- The test set contains clean images, the same "seen" corruptions and **unseen corruptions** (JPEG, low contrast, MRI bias field) the fusion was never tuned on.
- All comparisons report bootstrap confidence intervals and the McNemar test."""),
    code(SETUP),
    code('''import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from src import experiment, plots
from src.experiment import MEAN, PROPOSED
from src.config import CLASS_NAMES

pd.set_option("display.precision", 4)
pd.set_option("display.max_colwidth", 100)
pred_files = sorted(glob.glob(str(RESULTS / "preds" / "preds_seed*.npz")))
print(pred_files)'''),
    md("## 1. Run the experiment (for every seed)"),
    code('''runs = {}
for f in pred_files:
    seed = int(Path(f).stem.replace("preds_seed", ""))
    runs[seed] = experiment.run(f, RESULTS / "tables" / f"seed{seed}", seed=seed)
r = runs[min(runs)]  # detailed tables and figures below use the first seed'''),
    md("## 2. Main table: mean metrics per condition group\n\n`accuracy`, `macro_f1`: higher is better. `ece`, `nll`, `aurc`: lower is better. `acc@90%`: accuracy when the 10% most uncertain cases are referred to a radiologist."),
    code('''display(r["summary"][[c for c in r["summary"].columns if c.startswith(("accuracy", "macro_f1"))]])
display(r["summary"][[c for c in r["summary"].columns if c.startswith(("ece", "nll", "aurc", "acc@90%"))]])'''),
    code('''if len(runs) > 1:
    mean, std = experiment.aggregate_seeds([x["summary"] for x in runs.values()])
    print(f"Mean over {len(runs)} seeds:"); display(mean)
    print("Standard deviation:"); display(std)
    mean.to_csv(RESULTS / "tables" / "summary_mean_over_seeds.csv")
    std.to_csv(RESULTS / "tables" / "summary_std_over_seeds.csv")'''),
    md("## 3. Accuracy on the clean test set with 95% confidence intervals"),
    code('display(r["ci"])'),
    md("## 4. Statistical significance: proposed method vs the others"),
    code('display(r["significance"])'),
    md("""> **How to interpret this honestly.** If the delta-accuracy interval contains 0 and the p-value is above 0.05, there is no difference, and the thesis should say so.
> On clean images adaptive fusion may be no better than the simple mean. That is normal and expected.
> The main question of the work is the gain on corrupted images and the quality of abstention."""),
    md("## 5. Robustness to corruptions"),
    code('plots.accuracy_vs_severity(r["df"], r["model_names"], RESULTS / "figures"); plt.show()'),
    code('plots.trust_weights_by_condition(r["preds"], r["tsk"], r["model_names"], RESULTS / "figures"); plt.show()'),
    md("## 6. Abstention (\"refer to a radiologist\")\n\nThe threshold is chosen on validation so that about 90% of cases are accepted. On the test set we check the actual coverage, the accuracy on accepted cases and the share of errors that were referred."),
    code('display(r["abstention"])'),
    code('''mean_method = next(m for m in r["methods"] if m.name == MEAN)
for cond in ["clean", "gaussian_noise_3", "bias_field_3"]:
    plots.risk_coverage_plot(r["preds"], r["tsk"], r["mamdani"], mean_method, cond, RESULTS / "figures")
plt.show()'''),
    md("## 7. Calibration"),
    code('''for cond in ["clean", "gaussian_blur_3"]:
    plots.reliability_plot(r["preds"], r["store"], r["model_names"] + [MEAN, PROPOSED], cond, RESULTS / "figures")
plt.show()
pd.read_csv(RESULTS / "tables" / f"seed{min(runs)}" / "temperatures.csv")'''),
    md("## 8. Ablation study: contribution of each component"),
    code('''abl = r["ablation"]
display(abl[[c for c in abl.columns if c.startswith(("accuracy", "nll"))]])'''),
    md("## 9. Interpretability: membership functions, rules, explanations"),
    code('plots.membership_functions(r["tsk"], RESULTS / "figures"); plt.show()\ndisplay(r["tsk"].membership_params())'),
    code('''# Rule base of the proposed method: which models each rule relies on, and its class bias
rules = r["tsk"].rule_table(r["model_names"], CLASS_NAMES)
imp_cols = [c for c in rules.columns if c.startswith("importance")]
rules["spread"] = rules[imp_cols].max(1) - rules[imp_cols].min(1)
print("Rules whose model mix differs most between the models:")
display(rules.sort_values("spread", ascending=False).head(10))'''),
    code('''# Cases where the models disagree and the proposed method is correct
cond = "gaussian_noise_3"
P, Q, y = r["preds"].get("test", cond)
fused = r["tsk"].predict(P, Q)
disagree = np.where((P.argmax(2) != P.argmax(2)[0]).any(0) & (fused.argmax(1) == y))[0]
print(f"{cond}: models disagree and the proposed method is correct in {len(disagree)} of {len(y)} cases\\n")
for i in disagree[:3]:
    print(f"Image {i}: true = {CLASS_NAMES[y[i]]}, model answers = "
          f"{[CLASS_NAMES[k] for k in P[:, i].argmax(1)]}, fused = {CLASS_NAMES[fused[i].argmax()]}")
    print(r["tsk"].explain(P, Q, i, r["model_names"]), "\\n")'''),
    md("## 10. Confusion matrices"),
    code('''plots.confusion_matrices(r["preds"], r["store"], [MEAN, PROPOSED], "clean", RESULTS / "figures")
plots.confusion_matrices(r["preds"], r["store"], [MEAN, PROPOSED], "gaussian_noise_3", RESULTS / "figures")
plt.show()'''),
    md("All tables are saved to `results/tables/`, all figures to `results/figures/` (PNG, 200 dpi)."),
]

for nb in (nb1, nb2):
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb1.metadata["accelerator"] = "GPU"
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(nb1, ROOT / "notebooks" / "01_train_and_extract.ipynb")
nbf.write(nb2, ROOT / "notebooks" / "02_fusion_experiments.ipynb")
print("OK")
