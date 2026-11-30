"""Accuracy, calibration, selective-prediction metrics and statistical tests."""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def accuracy(y, p):
    return float((p.argmax(1) == y).mean())


def macro_f1(y, p):
    return float(f1_score(y, p.argmax(1), average="macro", zero_division=0))


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(y, p):
    onehot = np.eye(p.shape[1])[y]
    return float(((p - onehot) ** 2).sum(1).mean())


def ece(y, p, n_bins=15):
    """Expected Calibration Error (equal-width confidence bins)."""
    conf = p.max(1)
    correct = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(err)


def reliability_curve(y, p, n_bins=10):
    conf = p.max(1)
    correct = (p.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); ys.append(correct[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


# ---------------------------------------------------------------------------
# Selective prediction (abstention)
# ---------------------------------------------------------------------------
def risk_coverage(y, p, risk_score):
    """Risk-coverage curve: cases with the lowest risk are accepted first.

    Returns (coverage, selective_error), both of length N.
    """
    order = np.argsort(risk_score, kind="stable")
    errors = (p.argmax(1) != y)[order].astype(float)
    k = np.arange(1, len(y) + 1)
    return k / len(y), np.cumsum(errors) / k


def aurc(y, p, risk_score):
    """Area Under the Risk-Coverage curve (lower is better)."""
    _, risk = risk_coverage(y, p, risk_score)
    return float(risk.mean())


def accuracy_at_coverage(y, p, risk_score, coverage=0.9):
    n = max(1, int(round(coverage * len(y))))
    keep = np.argsort(risk_score, kind="stable")[:n]
    return float((p[keep].argmax(1) == y[keep]).mean())


def all_metrics(y, p, risk_score=None):
    if risk_score is None:
        risk_score = 1 - p.max(1)
    return {
        "accuracy": accuracy(y, p),
        "macro_f1": macro_f1(y, p),
        "nll": nll(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "aurc": aurc(y, p, risk_score),
        "acc@90%": accuracy_at_coverage(y, p, risk_score, 0.9),
        "acc@80%": accuracy_at_coverage(y, p, risk_score, 0.8),
    }


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def bootstrap_ci(y, p, metric=accuracy, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = metric(y[idx], p[idx])
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap_diff(y, p_a, p_b, metric=accuracy, n_boot=1000, seed=0):
    """Confidence interval for the difference A - B on the same samples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        d[b] = metric(y[idx], p_a[idx]) - metric(y[idx], p_b[idx])
    return float(d.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test. Returns (b, c, p-value), where
    b = A correct and B wrong; c = A wrong and B correct."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(binomtest(b, b + c, 0.5).pvalue)
