"""Quick check that the whole code base runs (no GPU and no real dataset needed).

1) Creates a tiny "dataset" of random images and runs cleaning, splitting,
   one training epoch (without pre-trained weights) and logit extraction.
2) Generates synthetic logits of the right shape and runs the full fusion
   experiment with tables and figures.

The numbers produced here are NOT results; this only checks the code.
Run from the project root:  python -m scripts.smoke_test
"""
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, experiment, plots  # noqa: E402
from src.config import CLASS_NAMES, condition_names, parse_condition  # noqa: E402


def check_training(tmp):
    import torch
    from src import data, train

    rng = np.random.default_rng(0)
    for part, n in [("Training", 12), ("Testing", 4)]:
        for cls in CLASS_NAMES:
            d = tmp / part / cls
            d.mkdir(parents=True)
            for i in range(n):
                Image.fromarray(rng.integers(0, 255, (64, 64), dtype=np.uint8)).save(d / f"{i}.jpg")
    # a copy of a test image inside train - must be removed
    shutil.copy(tmp / "Testing" / "glioma" / "0.jpg", tmp / "Training" / "glioma" / "dup.jpg")

    splits, report = data.make_splits(tmp / "Training", tmp / "Testing", val_fraction=0.25)
    print("Cleaning report:", report)
    assert report["train_removed_as_test_leak"] >= 1

    cfg = config.TrainConfig(epochs=1, batch_size=8, num_workers=0)
    imgs = {s: data.load_gray_cache(splits[splits.split == s].path) for s in ["train", "val", "test"]}
    labels = {s: splits[splits.split == s].label.to_numpy() for s in ["train", "val", "test"]}
    device = torch.device("cpu")
    models = {}
    for name in config.MODEL_NAMES:
        models[name], hist = train.train_model(name, imgs["train"], labels["train"], imgs["val"], labels["val"],
                                               cfg, seed=0, device=device, pretrained=False)
    out = train.extract_all(models, {"val": imgs["val"], "test": imgs["test"]},
                            {"val": labels["val"], "test": labels["test"]}, device, batch_size=16)
    np.savez_compressed(tmp / "preds_real_code.npz", **out)
    r = experiment.run(tmp / "preds_real_code.npz", tmp / "tables_real", verbose=False)
    print("Pipeline training -> extraction -> fusion works. Methods:", len(r["methods"]))


def synthetic_preds(path, n_val=600, n_test=900, seed=0):
    """Three "models" with different sensitivity to corruptions."""
    rng = np.random.default_rng(seed)
    K = 4
    weakness = {  # how strongly each corruption hurts each model
        "resnet50": {"gaussian_noise": 1.6, "gaussian_blur": 0.4, "jpeg": 0.9, "low_contrast": 0.5, "bias_field": 0.6},
        "vit_b16": {"gaussian_noise": 0.4, "gaussian_blur": 1.5, "jpeg": 0.3, "low_contrast": 0.8, "bias_field": 0.4},
        "convnext_tiny": {"gaussian_noise": 0.9, "gaussian_blur": 0.9, "jpeg": 0.6, "low_contrast": 1.4, "bias_field": 1.0},
    }
    out = {}
    for split, n in [("val", n_val), ("test", n_test)]:
        y = rng.integers(0, K, n)
        out[f"labels/{split}"] = y
        base_q = rng.normal([4.0, 0.01, 0.2], [0.3, 0.003, 0.03], (n, 3))
        for cond in condition_names(split):
            name, sev = parse_condition(cond)
            q = base_q.copy()
            if name == "gaussian_noise": q[:, 1] += 0.04 * sev; q[:, 0] += 0.5 * sev
            if name == "gaussian_blur": q[:, 0] -= 0.8 * sev
            if name == "jpeg": q[:, 0] -= 0.2 * sev
            if name in ("low_contrast", "bias_field"): q[:, 2] *= 1 - 0.25 * sev
            out[f"quality/{split}/{cond}"] = q.astype(np.float32)
            for m, w in weakness.items():
                strength = 3.0 - (w.get(name, 0) * sev * 0.9 if name != "clean" else 0)
                logits = rng.normal(0, 1.0, (n, K))
                logits[np.arange(n), y] += max(strength, 0.0) + rng.normal(0, 1.0, n)
                out[f"{m}/{split}/{cond}"] = (logits * 1.8).astype(np.float32)  # over-confident logits
    np.savez_compressed(path, **out)


def check_fusion(tmp):
    path = tmp / "preds_synth.npz"
    synthetic_preds(path)
    r = experiment.run(path, tmp / "tables")
    print(r["summary"].round(4).iloc[:, :3])
    print(r["significance"].head())
    print(r["abstention"].round(4))
    figs = tmp / "figures"
    mean_method = next(m for m in r["methods"] if m.name == experiment.MEAN)
    plots.accuracy_vs_severity(r["df"], r["model_names"], figs)
    plots.risk_coverage_plot(r["preds"], r["tsk"], r["mamdani"], mean_method, "clean", figs)
    plots.reliability_plot(r["preds"], r["store"], ["resnet50", experiment.PROPOSED], "clean", figs)
    plots.membership_functions(r["tsk"], figs)
    plots.trust_weights_by_condition(r["preds"], r["tsk"], r["model_names"], figs)
    plots.confusion_matrices(r["preds"], r["store"], ["resnet50", experiment.PROPOSED], "clean", figs)
    P, Q, _ = r["preds"].get("test", "gaussian_noise_3")
    print(r["tsk"].explain(P, Q, 0, r["model_names"]))
    print("Figures:", sorted(p.name for p in figs.iterdir()))


if __name__ == "__main__":
    tmp = Path(tempfile.mkdtemp())
    print("Temporary folder:", tmp)
    check_fusion(tmp)
    if "--fusion-only" not in sys.argv:
        check_training(tmp)
    print("\nSMOKE TEST OK")
