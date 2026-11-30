"""Methods for fusing the predictions of several models.

Notation:
  P - model probabilities, array [M, N, K] (M models, N images, K classes);
  Q - image-quality features, array [N, 3];
  y - labels [N].

All methods share one interface: fit(P, Q, y) on the validation set and
predict(P, Q) -> probabilities [N, K] on the test set.
"""
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import brentq, minimize, minimize_scalar
from sklearn.linear_model import LogisticRegression

EPS = 1e-12


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017): one temperature per model."""
    def loss(log_t):
        p = softmax(logits / np.exp(log_t))
        return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean()
    return float(np.exp(minimize_scalar(loss, bounds=(-3, 3), method="bounded").x))


def confidence(p):
    """1 - normalised Shannon entropy, in [0, 1]."""
    k = p.shape[-1]
    ent = -(p * np.log(np.clip(p, EPS, 1))).sum(-1)
    return 1 - ent / np.log(k)


def agreement(P):
    """Agreement of each model with the others: 1 - JS divergence / ln 2, [M, N]."""
    M = P.shape[0]
    out = np.zeros(P.shape[:2])
    for m in range(M):
        others = np.delete(P, m, axis=0).mean(0)
        mix = 0.5 * (P[m] + others)
        kl = lambda a, b: (a * (np.log(np.clip(a, EPS, 1)) - np.log(np.clip(b, EPS, 1)))).sum(-1)
        js = 0.5 * kl(P[m], mix) + 0.5 * kl(others, mix)
        out[m] = 1 - js / np.log(2)
    return np.clip(out, 0, 1)


class QualityScaler:
    """Maps quality features to [0, 1] using validation quantiles (2% and 98%)."""

    def fit(self, Q):
        self.lo = np.quantile(Q, 0.02, axis=0)
        self.hi = np.quantile(Q, 0.98, axis=0)
        return self

    def transform(self, Q):
        return np.clip((Q - self.lo) / (self.hi - self.lo + EPS), 0, 1)


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class Single:
    def __init__(self, m, name):
        self.m, self.name = m, name

    def fit(self, P, Q, y):
        return self

    def predict(self, P, Q):
        return P[self.m]


class Mean:
    name = "Mean (soft voting)"

    def fit(self, P, Q, y):
        return self

    def predict(self, P, Q):
        return P.mean(0)


class MajorityVote:
    name = "Majority vote"

    def fit(self, P, Q, y):
        return self

    def predict(self, P, Q):
        votes = np.eye(P.shape[2])[P.argmax(2)].mean(0)  # [N, K]
        p = votes + 1e-3 * P.mean(0)  # ties are broken by the mean
        return p / p.sum(1, keepdims=True)


class WeightedMean:
    """Global model weights fitted by NLL on the validation set."""
    name = "Weighted mean"

    def fit(self, P, Q, y):
        idx = np.arange(len(y))

        def loss(theta):
            w = softmax(theta)
            p = np.tensordot(w, P, axes=1)
            return -np.log(np.clip(p[idx, y], EPS, 1)).mean()

        self.w = softmax(minimize(loss, np.zeros(P.shape[0]), method="L-BFGS-B").x)
        return self

    def predict(self, P, Q):
        return np.tensordot(self.w, P, axes=1)


class MaxConfidence:
    """For each image, take the most confident model."""
    name = "Most confident model"

    def fit(self, P, Q, y):
        return self

    def predict(self, P, Q):
        best = confidence(P).argmax(0)
        return P[best, np.arange(P.shape[1])]


class Stacking:
    """Logistic regression on log-probabilities (a strong ML baseline)."""

    def __init__(self, use_quality=False):
        self.use_quality = use_quality
        self.name = "Stacking (LogReg + quality)" if use_quality else "Stacking (LogReg)"

    def _features(self, P, Q):
        f = [np.log(np.clip(P, EPS, 1)).transpose(1, 0, 2).reshape(P.shape[1], -1)]
        if self.use_quality:
            f.append(self.qs.transform(Q))
        return np.hstack(f)

    def fit(self, P, Q, y):
        self.qs = QualityScaler().fit(Q)
        self.clf = LogisticRegression(C=1.0, max_iter=3000).fit(self._features(P, Q), y)
        return self

    def predict(self, P, Q):
        return self.clf.predict_proba(self._features(P, Q))


class FuzzyIntegral:
    """Choquet and Sugeno fuzzy integrals with a Sugeno lambda-measure.

    Fuzzy densities g_m = validation accuracy of each model.
    """

    def __init__(self, kind="choquet"):
        self.kind = kind
        self.name = "Choquet fuzzy integral" if kind == "choquet" else "Sugeno fuzzy integral"

    @staticmethod
    def _solve_lambda(g):
        f = lambda lam: np.prod(1 + lam * g) - (1 + lam)
        s = g.sum()
        if abs(s - 1) < 1e-9:
            return 0.0
        if s > 1:
            return brentq(f, -1 + 1e-10, -1e-10)
        return brentq(f, 1e-10, 1e6)

    def fit(self, P, Q, y):
        self.g = np.array([(P[m].argmax(1) == y).mean() for m in range(P.shape[0])])
        self.lam = self._solve_lambda(self.g)
        return self

    def predict(self, P, Q):
        M, N, K = P.shape
        order = np.argsort(-P, axis=0)  # descending for every (n, k)
        h = np.take_along_axis(P, order, axis=0)  # [M, N, K]
        g_sorted = self.g[order]
        G = np.zeros_like(h)
        G[0] = g_sorted[0]
        for i in range(1, M):
            G[i] = g_sorted[i] + G[i - 1] + self.lam * g_sorted[i] * G[i - 1]
        G = np.clip(G, 0, 1)
        if self.kind == "choquet":
            h_next = np.concatenate([h[1:], np.zeros((1, N, K))], axis=0)
            score = ((h - h_next) * G).sum(0)
        else:
            score = np.minimum(h, G).max(0)
        score = np.clip(score, EPS, None)
        return score / score.sum(1, keepdims=True)


# ---------------------------------------------------------------------------
# Shared building block: trainable Gaussian membership functions + rule grid
# ---------------------------------------------------------------------------
TERMS = {2: ["low", "high"], 3: ["low", "medium", "high"]}


class _GaussianMF(nn.Module):
    """Gaussian membership functions for V input variables and the full rule grid.

    Centres are parameterised as a cumulative sum of softmax increments, so they
    always lie in (0, 1) and stay ordered (low < medium < high). This keeps the
    linguistic term names meaningful after training. Widths are bounded so that
    terms cannot collapse into a "spike" or a "plateau".
    """

    def __init__(self, n_terms):
        super().__init__()
        self.n_terms = list(n_terms)
        self.init_centers = [np.linspace(0.1, 0.9, k) for k in self.n_terms]
        self.init_sigma = [0.6 / k for k in self.n_terms]
        self.center_logits = nn.ParameterList()
        for c in self.init_centers:
            inc = np.diff(np.concatenate([[0.0], c, [1.0]]))
            self.center_logits.append(nn.Parameter(torch.tensor(np.log(inc), dtype=torch.float32)))
        self.log_sigmas = nn.ParameterList(
            [nn.Parameter(torch.full((k,), float(np.log(s)))) for k, s in zip(self.n_terms, self.init_sigma)])
        self.rules = list(itertools.product(*[range(k) for k in self.n_terms]))  # [()] when V = 0
        self.rule_idx = torch.tensor(self.rules, dtype=torch.long).reshape(len(self.rules), len(self.n_terms))

    def center(self, v):
        return torch.cumsum(torch.softmax(self.center_logits[v], 0), 0)[:-1]

    def sigma(self, v):
        return torch.exp(self.log_sigmas[v]).clamp(0.05, 0.6)

    def firing(self, X):
        """X: [..., V] -> normalised rule firing strengths [..., R]."""
        w = torch.ones(*X.shape[:-1], len(self.rules), dtype=X.dtype)
        for v in range(len(self.n_terms)):
            mu = torch.exp(-0.5 * ((X[..., v:v + 1] - self.center(v)) / self.sigma(v)) ** 2)
            w = w * mu[..., self.rule_idx[:, v]]
        return w / (w.sum(-1, keepdim=True) + 1e-9)

    def mf_parameters(self):
        return list(self.center_logits) + list(self.log_sigmas)


def _holdout_by_image(groups, seed):
    """Boolean mask of held-out samples (20% of source images)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    return np.isin(groups, rng.choice(uniq, size=max(1, len(uniq) // 5), replace=False))


class _FuzzyFuser:
    """Common code of the fuzzy fusers: input scaling, training loop, interpretation."""

    VAR_TERMS = {"conf": 3, "agree": 2, "consensus": 2, "sharpness": 2, "noise": 2, "contrast": 2}

    def _rule_text(self, terms):
        if not self.variables:
            return "always"
        return " AND ".join(f"{v} is {TERMS[self.VAR_TERMS[v]][t]}" for v, t in zip(self.variables, terms))

    def _train(self, loss_fn, params, n_train_mask, hold_mask):
        opt = torch.optim.Adam(params, lr=self.lr)
        best, best_state, self.history = float("inf"), None, []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(n_train_mask, regularise=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                h = loss_fn(hold_mask, regularise=False).item()
            self.history.append((loss.item(), h))
            if h < best:
                best = h
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.best_epoch = int(np.argmin([h for _, h in self.history])) + 1

    @property
    def mf(self):
        return self.net.mf

    @torch.no_grad()
    def membership_params(self):
        rows = []
        for v, name in enumerate(self.variables):
            k = self.VAR_TERMS[name]
            c, s = self.mf.center(v), self.mf.sigma(v)
            for t in range(k):
                rows.append({"variable": name, "term": TERMS[k][t],
                             "center": float(c[t]), "sigma": float(s[t]),
                             "initial center": float(self.mf.init_centers[v][t])})
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Zero-order TSK weighting (first version of the method, kept as an ablation)
# ---------------------------------------------------------------------------
class _TSKWeightNet(nn.Module):
    def __init__(self, n_models, n_terms):
        super().__init__()
        self.mf = _GaussianMF(n_terms)
        # Rule consequents (zero-order TSK): "trust" in model m under rule r
        self.z = nn.Parameter(torch.zeros(n_models, len(self.mf.rules)))

    def forward(self, X, P):
        phi = self.mf.firing(X)  # [M, N, R]
        s = (phi * self.z[:, None, :]).sum(-1)  # [M, N]
        alpha = torch.softmax(s, dim=0)
        return (alpha[..., None] * P).sum(0), alpha


class FuzzyTSKFusion(_FuzzyFuser):
    """Zero-order TSK weighting of the models.

    For every image and every model the inputs are the model's confidence, its
    agreement with the other models and the image-quality features. The fuzzy
    system outputs a "trust" score per model; weights = softmax(trust). It can
    only re-weight the models, it cannot correct a shared class bias.
    """

    def __init__(self, variables=("conf", "agree", "sharpness", "noise", "contrast"),
                 learn_mf=True, name="Fuzzy TSK weighting (zero-order)", epochs=600, lr=0.03, l2=1e-3, seed=0):
        self.variables = list(variables)
        self.learn_mf, self.name = learn_mf, name
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed

    def _inputs(self, P, Q):
        M, N, _ = P.shape
        qn = self.qs.transform(Q)
        feats = {"conf": confidence(P), "agree": agreement(P),
                 "sharpness": np.broadcast_to(qn[:, 0], (M, N)),
                 "noise": np.broadcast_to(qn[:, 1], (M, N)),
                 "contrast": np.broadcast_to(qn[:, 2], (M, N))}
        return np.stack([feats[v] for v in self.variables], -1).astype(np.float32)

    def fit(self, P, Q, y, groups=None):
        torch.manual_seed(self.seed)
        self.qs = QualityScaler().fit(Q)
        X = torch.tensor(self._inputs(P, Q))
        Pt = torch.tensor(P, dtype=torch.float32)
        yt = torch.tensor(y)
        hold = _holdout_by_image(np.arange(len(y)) if groups is None else groups, self.seed)
        self.net = _TSKWeightNet(P.shape[0], [self.VAR_TERMS[v] for v in self.variables])

        def loss_fn(mask, regularise):
            p, _ = self.net(X[:, mask], Pt[:, mask])
            nll = -torch.log(p[torch.arange(int(mask.sum())), yt[mask]].clamp_min(1e-12)).mean()
            return nll + (self.l2 * (self.net.z ** 2).mean() if regularise else 0)

        params = [self.net.z] + (self.net.mf.mf_parameters() if self.learn_mf else [])
        self._train(loss_fn, params, torch.tensor(~hold), torch.tensor(hold))
        return self

    @torch.no_grad()
    def predict(self, P, Q, return_alpha=False):
        X = torch.tensor(self._inputs(P, Q))
        p, alpha = self.net(X, torch.tensor(P, dtype=torch.float32))
        p = p.numpy().astype(np.float64)
        p /= p.sum(1, keepdims=True)
        return (p, alpha.numpy()) if return_alpha else p

    @torch.no_grad()
    def model_importance(self, P, Q):
        return self.predict(P, Q, return_alpha=True)[1].T  # [N, M]

    def rule_table(self, model_names):
        z = self.net.z.detach().numpy()
        rows = []
        for r, terms in enumerate(self.net.mf.rules):
            row = {"IF": self._rule_text(terms)}
            row.update({f"trust {mn}": float(z[m, r]) for m, mn in enumerate(model_names)})
            rows.append(row)
        return pd.DataFrame(rows)

    @torch.no_grad()
    def explain(self, P, Q, i, model_names, top=3):
        X = torch.tensor(self._inputs(P[:, i:i + 1], Q[i:i + 1]))
        phi = self.net.mf.firing(X)[:, 0]
        _, alpha = self.net(X, torch.tensor(P[:, i:i + 1], dtype=torch.float32))
        lines = []
        for m, mn in enumerate(model_names):
            vals = ", ".join(f"{v}={X[m, 0, j]:.2f}" for j, v in enumerate(self.variables))
            lines.append(f"{mn}: weight {alpha[m, 0]:.2f} ({vals})")
            for r in torch.argsort(phi[m], descending=True)[:top]:
                lines.append(f"    rule [{phi[m, r]:.2f}]: IF {self._rule_text(self.net.mf.rules[int(r)])} "
                             f"THEN trust {self.net.z[m, r]:+.2f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Proposed method: fuzzy rule-based stacking (first-order TSK)
# ---------------------------------------------------------------------------
PROPOSED_NAME = "Proposed: fuzzy rule-based stacking (TSK-1)"


class _RuleStackNet(nn.Module):
    """logits = sum_r phi_r(g) * (W_r f + b_r), with W_r = W_0 + dW_r, b_r = b_0 + db_r."""

    def __init__(self, n_feat, n_classes, n_terms, w0_init):
        super().__init__()
        self.mf = _GaussianMF(n_terms)
        R = len(self.mf.rules)
        self.register_buffer("w0_init", torch.tensor(w0_init, dtype=torch.float32))
        self.W0 = nn.Parameter(self.w0_init.clone())  # [K, F] shared part (global stacking)
        self.b0 = nn.Parameter(torch.zeros(n_classes))
        self.dW = nn.Parameter(torch.zeros(R, n_classes, n_feat))  # rule-specific corrections
        self.db = nn.Parameter(torch.zeros(R, n_classes))

    def forward(self, G, F):
        phi = self.mf.firing(G)  # [N, R]
        W = self.W0[None] + self.dW  # [R, K, F]
        b = self.b0[None] + self.db  # [R, K]
        logits_r = torch.einsum("rkf,nf->nrk", W, F) + b[None]  # [N, R, K]
        return (phi[..., None] * logits_r).sum(1), phi


class FuzzyRuleStacking(_FuzzyFuser):
    """Proposed method: a first-order Takagi-Sugeno system whose consequents are
    local stacking models.

    Antecedents (IF part) use image-level variables: sharpness, noise, contrast
    of the image and the consensus of the models (mean agreement). Each rule r
    has its own linear combiner of the models' log-probabilities (THEN part):
        rule r:  IF noise is high AND sharpness is high ...
                 THEN logits = W_r [log p_1, ..., log p_M, quality] + b_r
    The output is the firing-strength-weighted sum of the rule outputs.

    Unlike pure re-weighting, each rule can also correct the class bias that a
    corruption induces in all models at once. With a single rule the method
    reduces to ordinary stacking, so the ablation "single rule" isolates the
    contribution of the fuzzy partition.
    Rule-specific parts are L2-regularised towards the shared stacking model,
    which keeps the system stable with a small validation set.
    """

    def __init__(self, variables=("sharpness", "noise", "contrast", "consensus"), learn_mf=True,
                 name=PROPOSED_NAME, epochs=800, lr=0.02, l2_rule=1.0, l2_shared=0.05, seed=0):
        self.variables = list(variables)
        self.learn_mf, self.name = learn_mf, name
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.l2_rule, self.l2_shared = l2_rule, l2_shared

    def _gating(self, P, Q):
        qn = self.qs.transform(Q)
        feats = {"sharpness": qn[:, 0], "noise": qn[:, 1], "contrast": qn[:, 2],
                 "consensus": agreement(P).mean(0)}
        if not self.variables:
            return np.zeros((P.shape[1], 0), dtype=np.float32)
        return np.stack([feats[v] for v in self.variables], -1).astype(np.float32)

    def _features(self, P, Q):
        logp = np.log(np.clip(P, EPS, 1)).transpose(1, 0, 2).reshape(P.shape[1], -1)
        return np.hstack([logp, self.qs.transform(Q)]).astype(np.float32)

    def fit(self, P, Q, y, groups=None):
        torch.manual_seed(self.seed)
        M, N, K = P.shape
        self.n_models, self.n_classes = M, K
        self.qs = QualityScaler().fit(Q)
        G = torch.tensor(self._gating(P, Q))
        Fx = torch.tensor(self._features(P, Q))
        yt = torch.tensor(y)
        # Initial shared combiner = mean of log-probabilities (product of experts)
        w0 = np.zeros((K, Fx.shape[1]))
        for m in range(M):
            w0[np.arange(K), m * K + np.arange(K)] = 1.0 / M
        self.net = _RuleStackNet(Fx.shape[1], K, [self.VAR_TERMS[v] for v in self.variables], w0)
        hold = _holdout_by_image(np.arange(N) if groups is None else groups, self.seed)
        n_tr = float((~hold).sum())

        def loss_fn(mask, regularise):
            logits, _ = self.net(G[mask], Fx[mask])
            loss = torch.nn.functional.cross_entropy(logits, yt[mask])
            if regularise:
                loss = loss + (self.l2_rule * ((self.net.dW ** 2).sum() + (self.net.db ** 2).sum())
                               + self.l2_shared * ((self.net.W0 - self.net.w0_init) ** 2).sum()) / n_tr
            return loss

        params = [self.net.W0, self.net.b0, self.net.dW, self.net.db]
        if self.learn_mf:
            params += self.net.mf.mf_parameters()
        self._train(loss_fn, params, torch.tensor(~hold), torch.tensor(hold))
        return self

    @torch.no_grad()
    def predict(self, P, Q, return_firing=False):
        logits, phi = self.net(torch.tensor(self._gating(P, Q)), torch.tensor(self._features(P, Q)))
        p = torch.softmax(logits, -1).numpy().astype(np.float64)
        return (p, phi.numpy()) if return_firing else p

    # --- interpretation ----------------------------------------------------
    @torch.no_grad()
    def rule_model_importance(self):
        """Share of each model in each rule's combiner: sum |W_r| over that model's block. [R, M]"""
        W = (self.net.W0[None] + self.net.dW).abs()  # [R, K, F]
        K = self.n_classes
        imp = torch.stack([W[:, :, m * K:(m + 1) * K].sum((1, 2)) for m in range(self.n_models)], -1)
        return (imp / imp.sum(-1, keepdim=True)).numpy()

    @torch.no_grad()
    def model_importance(self, P, Q):
        """Per-image importance of each model = firing-weighted rule importance. [N, M]"""
        _, phi = self.predict(P, Q, return_firing=True)
        return phi @ self.rule_model_importance()

    def rule_table(self, model_names, class_names=None):
        imp = self.rule_model_importance()
        bias = (self.net.b0[None] + self.net.db).detach().numpy()
        rows = []
        for r, terms in enumerate(self.net.mf.rules):
            row = {"IF": self._rule_text(terms)}
            row.update({f"importance {mn}": float(imp[r, m]) for m, mn in enumerate(model_names)})
            if class_names is not None:
                row.update({f"bias {c}": float(bias[r, k]) for k, c in enumerate(class_names)})
            rows.append(row)
        return pd.DataFrame(rows)

    @torch.no_grad()
    def explain(self, P, Q, i, model_names, top=3):
        G = self._gating(P[:, i:i + 1], Q[i:i + 1])
        p, phi = self.predict(P[:, i:i + 1], Q[i:i + 1], return_firing=True)
        imp = self.rule_model_importance()
        vals = ", ".join(f"{v}={G[0, j]:.2f}" for j, v in enumerate(self.variables))
        overall = phi[0] @ imp
        lines = [f"inputs: {vals}",
                 "model importance: " + ", ".join(f"{mn}={overall[m]:.2f}" for m, mn in enumerate(model_names))]
        for r in np.argsort(-phi[0])[:top]:
            share = ", ".join(f"{mn} {imp[r, m]:.2f}" for m, mn in enumerate(model_names))
            lines.append(f"    rule [{phi[0, r]:.2f}]: IF {self._rule_text(self.net.mf.rules[int(r)])} THEN combine ({share})")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mamdani fuzzy system for abstention ("refer to a radiologist")
# ---------------------------------------------------------------------------
def _tri(x, a, b, c):
    return np.maximum(np.minimum((x - a) / (b - a + EPS), (c - x) / (c - b + EPS)), 0)


def _trap(x, a, b, c, d):
    return np.clip(np.minimum((x - a) / (b - a + EPS), (d - x) / (d - c + EPS)), 0, 1)


class MamdaniAbstention:
    """Expert Mamdani system that estimates the risk of an error (0..1).

    Inputs: confidence of the final answer, model agreement, image quality.
    Rules are written by hand (expert knowledge) and are not fitted to the test set.
    The abstention threshold is chosen on validation for the desired coverage.
    """

    def __init__(self):
        self.u = np.linspace(0, 1, 201)
        self.out_mf = {
            "low": _trap(self.u, -1, 0, 0.15, 0.4),
            "medium": _tri(self.u, 0.25, 0.5, 0.75),
            "high": _trap(self.u, 0.6, 0.85, 1, 2),
        }
        # (confidence, agreement, quality) -> risk; None = "any"
        self.rules = [
            ("high", "high", None, "low"),
            ("high", "medium", None, "medium"),
            ("high", "low", None, "high"),
            ("medium", "high", "good", "low"),
            ("medium", "high", "poor", "medium"),
            ("medium", "medium", None, "medium"),
            ("medium", "low", None, "high"),
            ("low", None, None, "high"),
            ("high", "high", "poor", "medium"),
        ]

    @staticmethod
    def _conf(x):
        return {"low": _trap(x, -1, 0, 0.3, 0.55), "medium": _tri(x, 0.35, 0.6, 0.85),
                "high": _trap(x, 0.65, 0.9, 1, 2)}

    @staticmethod
    def _agree(x):
        return {"low": _trap(x, -1, 0, 0.4, 0.7), "medium": _tri(x, 0.5, 0.75, 0.95),
                "high": _trap(x, 0.8, 0.95, 1, 2)}

    @staticmethod
    def _quality(x):
        return {"poor": _trap(x, -1, 0, 0.3, 0.6), "good": _trap(x, 0.4, 0.7, 1, 2)}

    def inputs(self, P, Q, fused):
        conf = fused.max(1)
        agree = (P.argmax(2) == fused.argmax(1)[None]).mean(0)  # share of models agreeing with the answer
        qn = self.qs.transform(Q)
        quality = (qn[:, 0] + (1 - qn[:, 1]) + qn[:, 2]) / 3  # sharpness, absence of noise, contrast
        return conf, agree, quality

    def fit(self, P, Q, y, fused, coverage=0.9):
        self.qs = QualityScaler().fit(Q)
        risk = self.risk(P, Q, fused)
        self.threshold = float(np.quantile(risk, coverage))
        return self

    def risk(self, P, Q, fused):
        conf, agree, quality = self.inputs(P, Q, fused)
        mc, ma, mq = self._conf(conf), self._agree(agree), self._quality(quality)
        agg = np.zeros((len(conf), len(self.u)))
        for c, a, q, out in self.rules:
            w = np.ones(len(conf))
            if c: w = np.minimum(w, mc[c])
            if a: w = np.minimum(w, ma[a])
            if q: w = np.minimum(w, mq[q])
            agg = np.maximum(agg, np.minimum(w[:, None], self.out_mf[out][None]))
        centroid = (agg * self.u).sum(1) / (agg.sum(1) + EPS)
        # The Mamdani output is step-like (many equal values); among equal
        # risks, cases with higher confidence are accepted first.
        return centroid + 1e-3 * (1 - conf)
