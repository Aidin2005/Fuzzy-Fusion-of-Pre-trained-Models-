"""Thesis figures. Every function saves a PNG (200 dpi) and returns the figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

from . import metrics as mt
from .config import CLASS_NAMES, SEVERITIES, condition_names
from .experiment import MEAN, PROPOSED

MAIN_METHODS = [MEAN, "Weighted mean", "Stacking (LogReg + quality)", "Choquet fuzzy integral",
                "Fuzzy TSK weighting (zero-order)", PROPOSED]


def _save(fig, out_dir, name):
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(out_dir) / f"{name}.png", dpi=200, bbox_inches="tight")
    return fig


def training_curves(history, out_dir=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in history.groupby("model"):
        ax[0].plot(h["epoch"], h["val_acc"], marker="o", label=name)
        ax[1].plot(h["epoch"], h["val_loss"], marker="o", label=name)
    ax[0].set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax[1].set(title="Validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    for a in ax:
        a.grid(alpha=0.3); a.legend()
    fig.tight_layout()
    return _save(fig, out_dir, "01_training_curves")


def corruption_examples(image, conditions, apply_fn, out_dir=None):
    fig, axes = plt.subplots(1, len(conditions), figsize=(2.4 * len(conditions), 2.8))
    for a, c in zip(axes, conditions):
        a.imshow(apply_fn(image, c, 0), cmap="gray", vmin=0, vmax=1)
        a.set_title(c, fontsize=9); a.axis("off")
    fig.tight_layout()
    return _save(fig, out_dir, "02_corruption_examples")


def accuracy_vs_severity(df, model_names, out_dir=None):
    corrs = [c for c in df["corruption"].unique() if c != "clean"]
    methods = list(model_names) + MAIN_METHODS
    fig, axes = plt.subplots(1, len(corrs), figsize=(3.6 * len(corrs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for a, corr in zip(axes, corrs):
        for m in methods:
            sub = df[(df["method"] == m) & (df["corruption"].isin([corr, "clean"]))].sort_values("severity")
            style = dict(lw=2.8, color="black") if m == PROPOSED else dict(lw=1.3, ls="--" if m in model_names else "-")
            a.plot(sub["severity"], sub["accuracy"], marker="o", label=m, **style)
        a.set(title=corr, xlabel="Severity", xticks=[0] + SEVERITIES)
        a.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy")
    axes[-1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    return _save(fig, out_dir, "03_accuracy_vs_severity")


def risk_coverage_plot(preds, tsk, mamdani, mean_method, cond="clean", out_dir=None):
    P, Q, y = preds.get("test", cond)
    fused, mean_p = tsk.predict(P, Q), mean_method.predict(P, Q)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, p, r in [("Mean, 1 - max p", mean_p, 1 - mean_p.max(1)),
                       ("Proposed, 1 - max p", fused, 1 - fused.max(1)),
                       ("Proposed, Mamdani risk", fused, mamdani.risk(P, Q, fused))]:
        cov, risk = mt.risk_coverage(y, p, r)
        ax.plot(cov, risk, label=f"{name} (AURC={mt.aurc(y, p, r):.4f})")
    ax.set(xlabel="Coverage (share of accepted cases)", ylabel="Error rate among accepted",
           title=f"Risk-coverage, test: {cond}")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, f"04_risk_coverage_{cond}")


def reliability_plot(preds, store, methods, cond="clean", out_dir=None):
    y = preds.labels("test")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect calibration")
    for m in methods:
        xs, ys, _ = mt.reliability_curve(y, store[(m, cond)])
        ax.plot(xs, ys, marker="o", label=f"{m} (ECE={mt.ece(y, store[(m, cond)]):.3f})")
    ax.set(xlabel="Confidence", ylabel="Observed accuracy", title=f"Reliability diagram ({cond})")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_dir, f"05_reliability_{cond}")


def membership_functions(tsk, out_dir=None):
    V = len(tsk.variables)
    fig, axes = plt.subplots(1, V, figsize=(3.2 * V, 3))
    x = torch.linspace(0, 1, 201)
    for v, (a, name) in enumerate(zip(np.atleast_1d(axes), tsk.variables)):
        k = tsk.VAR_TERMS[name]
        init_c, init_s = tsk.mf.init_centers[v], tsk.mf.init_sigma[v]
        with torch.no_grad():
            c, s = tsk.mf.center(v), tsk.mf.sigma(v)
        labels = ["low", "medium", "high"] if k == 3 else ["low", "high"]
        for t in range(k):
            a.plot(x, np.exp(-0.5 * ((x.numpy() - init_c[t]) / init_s) ** 2), ":", color=f"C{t}")
            a.plot(x, torch.exp(-0.5 * ((x - c[t]) / s[t]) ** 2), color=f"C{t}", lw=2, label=labels[t])
        a.set(title=name, ylim=(0, 1.05)); a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.suptitle("Membership functions: before training (dotted) and after (solid)")
    fig.tight_layout()
    return _save(fig, out_dir, "06_membership_functions")


def trust_weights_by_condition(preds, tsk, model_names, out_dir=None):
    """Mean weight of each model under each condition; shows the adaptivity."""
    conds = condition_names("test")
    W = np.array([tsk.model_importance(*preds.get("test", c)[:2]).mean(0) for c in conds])
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(W.T, annot=True, fmt=".2f", cmap="viridis", xticklabels=conds, yticklabels=model_names, ax=ax)
    ax.set_title("Mean importance of each model in the proposed method under each condition")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "07_trust_weights")


def confusion_matrices(preds, store, methods, cond="clean", out_dir=None):
    y = preds.labels("test")
    fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8))
    for a, m in zip(np.atleast_1d(axes), methods):
        cm = confusion_matrix(y, store[(m, cond)].argmax(1), labels=range(len(CLASS_NAMES)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        a.set(title=m, xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    return _save(fig, out_dir, f"08_confusion_{cond}")
