"""Re-fits the fusion stage from the saved predictions with several seeds (CPU, about a minute per seed).

Purpose:
  1. sensitivity of the gradient-trained fusion methods (FRS, its single-rule ablation, zero-order TSK) to the
     fusion seed and to the machine (the reported run was fitted on Google Colab);
  2. image-clustered bootstrap intervals for the corruption groups: every test image appears under six (seen) or
     nine (unseen) conditions, so the image, not the image-condition pair, is the resampling unit;
  3. per-condition model shares of FRS and a check of the confusion matrices read from the notebook figure.
Needs the experiment code (src/) and results/preds/preds_seed42.npz, i.e. the repository layout.
Run from the folder that contains scripts/ and data/:  python scripts/refit_fusion.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
REPO = next((c for c in (HERE.parent, HERE.parent / "Fuzzy-Fusion-of-Pre-trained-Models-")
             if (c / "src" / "fusion.py").exists() and (c / "results" / "preds" / "preds_seed42.npz").exists()), None)
if REPO is None:
    sys.exit("needs src/ and results/preds/preds_seed42.npz (repository layout)")
sys.path.insert(0, str(REPO))
from src import fusion as fu  # noqa: E402
from src.config import CLASS_NAMES, SEEN_CORRUPTIONS, condition_names, parse_condition  # noqa: E402
from src.experiment import Predictions  # noqa: E402

DATA = HERE / "data"
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 2000


def group_of(cond):
    name, _ = parse_condition(cond)
    if name == "clean":
        return "clean"
    return "seen corruptions" if name in SEEN_CORRUPTIONS else "unseen corruptions"


CONDS = condition_names("test")
GROUPS = {g: [c for c in CONDS if group_of(c) == g] for g in ["clean", "seen corruptions", "unseen corruptions"]}


def predict_all(method, preds):
    """Predicted class per (condition, image): array [n_conditions, N]."""
    return np.stack([method.predict(*preds.get("test", c)[:2]).argmax(1) for c in CONDS])


def clustered(correct_a, correct_b, idx, rng):
    """Difference in group accuracy (a - b) with an image-clustered percentile bootstrap interval, in pp."""
    d = (correct_a[idx] - correct_b[idx]).mean(0)  # per image, averaged over the group's conditions
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return 100 * d.mean(), 100 * np.quantile(boots, 0.025), 100 * np.quantile(boots, 0.975)


def main():
    preds = Predictions(REPO / "results" / "preds" / "preds_seed42.npz")
    preds.calibrate()
    y = preds.labels("test")
    Pv, Qv, yv, gv = preds.val_pooled()
    names = preds.models

    fixed = {"vit_b16": fu.Single(names.index("vit_b16"), "vit_b16"), "Mean (soft voting)": fu.Mean(),
             "Stacking (LogReg + quality)": fu.Stacking(True), "Choquet fuzzy integral": fu.FuzzyIntegral("choquet"),
             "Sugeno fuzzy integral": fu.FuzzyIntegral("sugeno")}
    pred = {}
    for name, m in fixed.items():
        m.fit(Pv, Qv, yv)
        pred[(name, "-")] = predict_all(m, preds)

    shares = []
    for s in SEEDS:
        learned = {"FRS": fu.FuzzyRuleStacking(seed=s),
                   "FRS single rule": fu.FuzzyRuleStacking(variables=(), name="single", seed=s),
                   "Zero-order TSK": fu.FuzzyTSKFusion(seed=s)}
        for name, m in learned.items():
            m.fit(Pv, Qv, yv, groups=gv)
            pred[(name, s)] = predict_all(m, preds)
        frs = learned["FRS"]
        for c in CONDS:
            P, Q, _ = preds.get("test", c)
            share = frs.model_importance(P, Q).mean(0)
            shares += [{"seed": s, "condition": c, "model": n, "share": float(v)} for n, v in zip(names, share)]
        print(f"seed {s}: FRS best epoch {frs.best_epoch}")

    correct = {k: (v == y[None]).astype(float) for k, v in pred.items()}
    rows = []
    for (name, s), c in correct.items():
        for g, conds in GROUPS.items():
            idx = [CONDS.index(x) for x in conds]
            rows.append({"method": name, "seed": s, "group": g, "accuracy": c[idx].mean()})
    acc = pd.DataFrame(rows)
    acc.to_csv(DATA / "refit_group_accuracy.csv", index=False)

    rng = np.random.default_rng(0)
    comps = [(("Stacking (LogReg + quality)", "-"), ("vit_b16", "-")), (("Choquet fuzzy integral", "-"), ("vit_b16", "-")),
             (("Sugeno fuzzy integral", "-"), ("vit_b16", "-")), (("Mean (soft voting)", "-"), ("vit_b16", "-"))]
    for s in SEEDS:
        comps += [(("FRS", s), ("FRS single rule", s)), (("FRS", s), ("Stacking (LogReg + quality)", "-")),
                  (("FRS", s), ("vit_b16", "-"))]
    crow = []
    for a, b in comps:
        for g, conds in GROUPS.items():
            idx = [CONDS.index(x) for x in conds]
            d, lo, hi = clustered(correct[a], correct[b], idx, rng)
            crow.append({"a": a[0], "b": b[0], "seed": a[1] if a[1] != "-" else "-", "group": g,
                         "delta_pp": d, "ci_low_pp": lo, "ci_high_pp": hi})
    pd.DataFrame(crow).to_csv(DATA / "refit_clustered_differences.csv", index=False)
    pd.DataFrame(shares).to_csv(DATA / "refit_model_shares.csv", index=False)

    # check the confusion matrices that were read from the notebook figure (soft voting is deterministic)
    cm = pd.read_csv(DATA / "confusion_matrices.csv")
    for cond in ["clean", "gaussian_noise_3"]:
        p = pred[("Mean (soft voting)", "-")][CONDS.index(cond)]
        M = np.zeros((4, 4), int)
        np.add.at(M, (y, p), 1)
        T = cm[(cm.method == "Mean (soft voting)") & (cm.condition == cond)].set_index("true").loc[CLASS_NAMES, CLASS_NAMES]
        assert (M == T.to_numpy()).all(), (cond, M, T)
    print("confusion matrices of soft voting read from the figure match the predictions exactly")

    # export per-condition accuracy of the reported (Colab) run for figures
    colab = REPO / "results" / "tables" / "seed42" / "metrics_all_conditions.csv"
    if colab.exists():
        pd.read_csv(colab).to_csv(DATA / "metrics_all_conditions.csv", index=False)
    print("written: refit_group_accuracy.csv, refit_clustered_differences.csv, refit_model_shares.csv")


if __name__ == "__main__":
    main()
