"""Full fusion experiment: from saved logits to thesis tables."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import fusion as fu
from . import metrics as mt
from .config import CLASS_NAMES, SEEN_CORRUPTIONS, condition_names, parse_condition

PROPOSED = fu.PROPOSED_NAME
MEAN = fu.Mean.name


class Predictions:
    """Convenient access to a saved preds_seed*.npz file."""

    def __init__(self, path):
        d = np.load(path)
        self.raw = {k: d[k] for k in d.files}
        prefixes = dict.fromkeys(k.split("/")[0] for k in self.raw)  # order of first appearance
        self.models = [m for m in prefixes if m not in ("labels", "quality")]
        self.temps = {m: 1.0 for m in self.models}

    def calibrate(self):
        """Temperature scaling of each model on the CLEAN validation set."""
        y = self.labels("val")
        self.temps = {m: fu.fit_temperature(self.raw[f"{m}/val/clean"], y) for m in self.models}
        return self.temps

    def labels(self, split):
        return self.raw[f"labels/{split}"]

    def get(self, split, cond, calibrated=True):
        P = np.stack([fu.softmax(self.raw[f"{m}/{split}/{cond}"] / (self.temps[m] if calibrated else 1.0))
                      for m in self.models])
        return P, self.raw[f"quality/{split}/{cond}"], self.labels(split)

    def val_pooled(self, calibrated=True):
        """Validation: clean + seen corruptions pooled into one set."""
        Ps, Qs, ys, gs = [], [], [], []
        for cond in condition_names("val"):
            P, Q, y = self.get("val", cond, calibrated)
            Ps.append(P); Qs.append(Q); ys.append(y); gs.append(np.arange(len(y)))
        return np.concatenate(Ps, 1), np.concatenate(Qs), np.concatenate(ys), np.concatenate(gs)


def build_methods(model_names, seed=0):
    methods = [fu.Single(m, n) for m, n in enumerate(model_names)]
    methods += [
        fu.Mean(), fu.MajorityVote(), fu.WeightedMean(), fu.MaxConfidence(),
        fu.Stacking(False), fu.Stacking(True),
        fu.FuzzyIntegral("choquet"), fu.FuzzyIntegral("sugeno"),
        fu.FuzzyTSKFusion(seed=seed),
        fu.FuzzyRuleStacking(seed=seed),
    ]
    return methods


def build_ablations(seed=0):
    return [
        # single rule = the same model without fuzzy partition (plain regularised stacking)
        fu.FuzzyRuleStacking(variables=(), name="Ablation: single rule (no fuzzy partition)", seed=seed),
        fu.FuzzyRuleStacking(variables=("sharpness", "noise", "contrast"), name="Ablation: quality only (no consensus)", seed=seed),
        fu.FuzzyRuleStacking(variables=("consensus",), name="Ablation: consensus only (no quality)", seed=seed),
        fu.FuzzyRuleStacking(learn_mf=False, name="Ablation: fixed membership functions", seed=seed),
    ]


def fit_methods(methods, P, Q, y, groups):
    for m in methods:
        if isinstance(m, fu._FuzzyFuser):
            m.fit(P, Q, y, groups=groups)
        else:
            m.fit(P, Q, y)
    return methods


def condition_group(cond):
    name, _ = parse_condition(cond)
    if name == "clean":
        return "clean"
    return "seen corruptions" if name in SEEN_CORRUPTIONS else "unseen corruptions"


def evaluate(preds, methods, split="test", calibrated=True):
    """Metrics of each method under each condition -> long table."""
    rows, store = [], {}
    for cond in condition_names(split):
        P, Q, y = preds.get(split, cond, calibrated)
        name, sev = parse_condition(cond)
        for m in methods:
            p = m.predict(P, Q)
            store[(m.name, cond)] = p
            rows.append({"method": m.name, "condition": cond, "corruption": name, "severity": sev,
                         "group": condition_group(cond), **mt.all_metrics(y, p)})
    return pd.DataFrame(rows), store


def summary(df, metrics=("accuracy", "macro_f1", "ece", "nll", "aurc", "acc@90%")):
    """Mean metrics per condition group (clean / seen / unseen corruptions)."""
    order = list(dict.fromkeys(df["method"]))
    out = df.groupby(["method", "group"])[list(metrics)].mean().unstack("group")
    out = out.reindex(order)
    out.columns = [f"{m} | {g}" for m, g in out.columns]
    return out


def significance(preds, store, proposed, others, split="test"):
    """Proposed method vs others: accuracy difference (paired bootstrap) and McNemar.

    Within a group of conditions the same images appear several times (one image
    under several corruptions), so group-level p-values are approximate; the
    result on clean images is the primary one.
    """
    rows = []
    groups = {}
    for cond in condition_names(split):
        groups.setdefault(condition_group(cond), []).append(cond)
    for group, conds in groups.items():
        y = np.concatenate([preds.labels(split)] * len(conds))
        pa = np.concatenate([store[(proposed, c)] for c in conds])
        for other in others:
            pb = np.concatenate([store[(other, c)] for c in conds])
            d, lo, hi = mt.paired_bootstrap_diff(y, pa, pb)
            b, c, pval = mt.mcnemar(y, pa.argmax(1), pb.argmax(1))
            rows.append({"group": group, "compared with": other, "delta accuracy": d,
                         "95% CI": f"[{lo:+.4f}; {hi:+.4f}]",
                         "better/worse (images)": f"{b}/{c}", "p-value (McNemar)": pval})
    return pd.DataFrame(rows)


def abstention_table(preds, tsk, mamdani, mean_method, split="test"):
    """Abstention: compares risk scores at a threshold chosen on validation."""
    rows = []
    Pv, Qv, yv, _ = preds.val_pooled()
    fused_v = tsk.predict(Pv, Qv)
    thr_max = float(np.quantile(1 - fused_v.max(1), 0.9))
    thr_mean = float(np.quantile(1 - mean_method.predict(Pv, Qv).max(1), 0.9))
    for cond in condition_names(split):
        P, Q, y = preds.get(split, cond)
        fused = tsk.predict(P, Q)
        mean_p = mean_method.predict(P, Q)
        scores = {
            "Mean + (1 - max p)": (mean_p, 1 - mean_p.max(1), thr_mean),
            "Proposed + (1 - max p)": (fused, 1 - fused.max(1), thr_max),
            "Proposed + Mamdani risk": (fused, mamdani.risk(P, Q, fused), mamdani.threshold),
        }
        for name, (p, risk, thr) in scores.items():
            keep = risk <= thr
            wrong = p.argmax(1) != y
            rows.append({"risk score": name, "condition": cond, "group": condition_group(cond),
                         "AURC": mt.aurc(y, p, risk),
                         "coverage": keep.mean(),
                         "accuracy on accepted": (p[keep].argmax(1) == y[keep]).mean() if keep.any() else np.nan,
                         "share of errors referred": (wrong & ~keep).sum() / max(1, wrong.sum())})
    df = pd.DataFrame(rows)
    cols = ["AURC", "coverage", "accuracy on accepted", "share of errors referred"]
    return df, df.groupby(["risk score", "group"])[cols].mean().unstack("group")


def run(pred_path, out_dir, model_names=None, seed=0, verbose=True):
    """Runs the whole experiment for one predictions file and saves CSV tables."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = Predictions(pred_path)
    model_names = model_names or preds.models
    temps = preds.calibrate()
    Pv, Qv, yv, gv = preds.val_pooled()

    methods = fit_methods(build_methods(model_names, seed), Pv, Qv, yv, gv)
    tsk = next(m for m in methods if m.name == PROPOSED)
    mean_method = next(m for m in methods if m.name == MEAN)
    mamdani = fu.MamdaniAbstention().fit(Pv, Qv, yv, tsk.predict(Pv, Qv), coverage=0.9)

    df, store = evaluate(preds, methods)
    summ = summary(df)

    ablations = fit_methods(build_ablations(seed), Pv, Qv, yv, gv)
    # Calibration ablation: TSK on uncalibrated probabilities
    raw_preds = Predictions(pred_path)
    Pr, Qr, yr, gr = raw_preds.val_pooled(calibrated=False)
    tsk_raw = fu.FuzzyRuleStacking(name="Ablation: no temperature scaling", seed=seed).fit(Pr, Qr, yr, groups=gr)
    df_abl, _ = evaluate(preds, [tsk] + ablations)
    df_abl_raw, _ = evaluate(raw_preds, [tsk_raw], calibrated=False)
    abl = summary(pd.concat([df_abl, df_abl_raw]))

    others = [MEAN, fu.WeightedMean.name, "Stacking (LogReg + quality)",
              "Choquet fuzzy integral", "Fuzzy TSK weighting (zero-order)"] + list(model_names)
    sig = significance(preds, store, PROPOSED, others)
    abst_long, abst = abstention_table(preds, tsk, mamdani, mean_method)

    # Confidence intervals for accuracy on the clean test set
    y_test = preds.labels("test")
    ci_rows = []
    for m in methods:
        lo, hi = mt.bootstrap_ci(y_test, store[(m.name, "clean")])
        ci_rows.append({"method": m.name, "accuracy": mt.accuracy(y_test, store[(m.name, "clean")]),
                        "95% CI": f"[{lo:.4f}; {hi:.4f}]"})
    ci = pd.DataFrame(ci_rows)

    df.to_csv(out_dir / "metrics_all_conditions.csv", index=False)
    summ.to_csv(out_dir / "summary_by_group.csv")
    abl.to_csv(out_dir / "ablation.csv")
    sig.to_csv(out_dir / "significance.csv", index=False)
    abst.to_csv(out_dir / "abstention_summary.csv")
    ci.to_csv(out_dir / "clean_accuracy_ci.csv", index=False)
    tsk.rule_table(model_names, CLASS_NAMES).to_csv(out_dir / "proposed_rules.csv", index=False)
    tsk.membership_params().to_csv(out_dir / "proposed_membership_functions.csv", index=False)
    pd.DataFrame({"model": list(temps), "temperature": list(temps.values())}).to_csv(out_dir / "temperatures.csv", index=False)

    if verbose:
        print("Temperatures:", {k: round(v, 3) for k, v in temps.items()})
        print(f"Proposed method: best epoch {tsk.best_epoch}")
    return {"preds": preds, "methods": methods, "tsk": tsk, "proposed": tsk, "mamdani": mamdani, "store": store,
            "df": df, "summary": summ, "ablation": abl, "significance": sig,
            "abstention": abst, "abstention_long": abst_long, "ci": ci, "model_names": model_names}


def aggregate_seeds(summaries):
    """Mean and std over several seeds for the final table."""
    cat = pd.concat(summaries, keys=range(len(summaries)))
    mean = cat.groupby(level=1, sort=False).mean()
    std = cat.groupby(level=1, sort=False).std()
    return mean, std
