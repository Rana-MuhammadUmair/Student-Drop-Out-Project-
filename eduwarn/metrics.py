"""Discrimination, calibration, decision-support, uncertainty and fairness measures."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def evaluate(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    cal = LogisticRegression(C=1e6).fit(np.log(q / (1 - q)).reshape(-1, 1), y)
    return {
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "ece": ece(y, p),
        "cal_slope": float(cal.coef_[0, 0]), "cal_intercept": float(cal.intercept_[0]),
    }


CAPACITY = 1.5  # advisors can follow up at most 1.5 x the base rate of students


def best_threshold(y, p, beta=2.0, capacity=CAPACITY):
    """Maximise recall-weighted F-beta, without flagging more students than advisors can follow up."""
    grid = np.linspace(0.02, 0.9, 177)
    feasible = grid[[(p >= t).mean() <= capacity * y.mean() for t in grid]]
    grid = feasible if len(feasible) else grid[-1:]
    return float(grid[np.argmax([fbeta_score(y, p >= t, beta=beta) for t in grid])])


def bootstrap_ci(y, p, threshold, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    fns = {"precision": lambda a, b: precision_score(a, b >= threshold, zero_division=0),
           "recall": lambda a, b: recall_score(a, b >= threshold), "f1": lambda a, b: f1_score(a, b >= threshold),
           "roc_auc": roc_auc_score, "brier": brier_score_loss}
    draws = {k: [] for k in fns}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        for k, f in fns.items():
            draws[k].append(f(y[i], p[i]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def paired_auc_difference(y, p_a, p_b, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def capacity_table(y, p, shares=(0.1, 0.2, 0.3, 0.4)):
    """If advisors can only see the top X% of students, how many at-risk students do they reach?"""
    order = np.argsort(-p)
    out = []
    for s in shares:
        top = order[: max(1, int(round(s * len(y))))]
        out.append({"share": s, "precision": float(y[top].mean()), "recall": float(y[top].sum() / y.sum())})
    return out


def net_benefit(y, p, thresholds):
    n = len(y)
    model, everyone = [], []
    for t in thresholds:
        flag = p >= t
        w = t / (1 - t)
        model.append(((flag & (y == 1)).sum() - w * (flag & (y == 0)).sum()) / n)
        everyone.append(y.mean() - w * (1 - y.mean()))
    return np.array(model), np.array(everyone)


def conformal_quantiles(y, oof, alpha=0.1):
    """Class-conditional split conformal prediction, using out-of-fold scores (cross-conformal style)."""
    q = {}
    for c in (0, 1):
        s = np.sort(1 - (oof[y == c] if c == 1 else 1 - oof[y == c]))
        k = min(int(np.ceil((len(s) + 1) * (1 - alpha))), len(s))
        q[c] = float(s[k - 1])
    return q


def conformal_set(p, q):
    return [c for c, pc in ((0, 1 - p), (1, p)) if 1 - pc <= q[c] + 1e-12]


def group_report(y, p, threshold, groups):
    out = {}
    for name, g in groups.items():
        rows = []
        for v in np.unique(g):
            m = g == v
            yy, pred = y[m], p[m] >= threshold
            if m.sum() < 20:
                continue
            rows.append({"group": str(v), "n": int(m.sum()), "base_rate": float(yy.mean()),
                         "flag_rate": float(pred.mean()),
                         "recall": float(pred[yy == 1].mean()) if (yy == 1).any() else None,
                         "false_positive_rate": float(pred[yy == 0].mean()) if (yy == 0).any() else None,
                         "mean_predicted": float(p[m].mean())})
        out[name] = rows
    return out


def psi(reference, current, bins=10):
    """Population Stability Index: > 0.2 means the new cohort differs materially from training data."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    values = np.unique(reference)
    if len(values) <= bins:
        edges = (values[1:] + values[:-1]) / 2
    else:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1))[1:-1])
    a = np.bincount(np.searchsorted(edges, reference), minlength=len(edges) + 1) / len(reference)
    b = np.bincount(np.searchsorted(edges, current), minlength=len(edges) + 1) / len(current)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))
