"""Cohort-level analytics on held-out students.  Precompute with:  python -m eduwarn.insights"""
import io
import json
import textwrap
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from . import config, explain
from .data import LOADERS, ROOT
from .models import SEED

RESULTS, MODELS = ROOT / "results", ROOT / "models"


def split(dataset):
    """The same split as training: (train frame, held-out frame, category labels)."""
    df, levels = LOADERS[dataset]()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df.y, random_state=SEED)
    return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True), levels


def stages(dataset):
    return list(config.STAGES[config.family(dataset)])


def bundle(dataset, stage):
    return joblib.load(MODELS / f"{dataset}__{stage}.joblib")


def precompute():
    """SHAP values for every held-out student at every stage."""
    for dataset in LOADERS:
        _, test, _ = split(dataset)
        out = {}
        for stage in stages(dataset):
            b = bundle(dataset, stage)
            chunks = [explain.shap_values(b, test.iloc[i:i + 100]) for i in range(0, len(test), 100)]
            out[f"shap_{stage}"] = np.vstack([c.values for c in chunks])
            out[f"base_{stage}"] = np.concatenate([np.ravel(c.base_values) for c in chunks])
            out[f"risk_{stage}"] = explain.predict(b, test)
            print(dataset, stage, "done", flush=True)
        np.savez_compressed(RESULTS / f"insights_{dataset}.npz", **out)


def risk_map(shap_matrix, flagged, k=3):
    """Place students with similar *reasons* near each other, and group the flagged ones into personas."""
    xyz = PCA(3, random_state=SEED).fit_transform(shap_matrix)
    persona = np.full(len(shap_matrix), -1)
    if flagged.sum() >= k:
        labels = KMeans(k, n_init=10, random_state=SEED).fit_predict(shap_matrix[flagged])
        order = np.argsort(-np.bincount(labels, minlength=k))  # persona A is the largest
        persona[flagged] = np.argsort(order)[labels]
    return xyz, persona


def persona_profile(shap_matrix, persona, features, i, top=3):
    mean = shap_matrix[persona == i].mean(0)
    return [(features[j], float(mean[j])) for j in np.argsort(-mean)[:top] if mean[j] > 0]


def similar_students(shap_matrix, idx, n=8):
    """Held-out students whose risk is explained in the most similar way."""
    d = np.linalg.norm(shap_matrix - shap_matrix[idx], axis=1)
    d[idx] = np.inf
    near = np.argsort(d)[: min(n, len(d) - 1)]
    return near, d[near]


def fair_thresholds(dataset, stage, attribute):
    """Per-group thresholds chosen on TRAINING out-of-fold scores so each group's recall matches the overall one."""
    train, test, _ = split(dataset)
    b = bundle(dataset, stage)
    z = np.load(RESULTS / f"predictions_{dataset}_{stage}.npz")
    y, oof, p = z["y_train"], z[f"oof_{b['model_name']}"], z[f"test_{b['model_name']}"]
    g_tr, g_te, y_te = train[attribute].to_numpy(), test[attribute].to_numpy(), z["y_test"]
    target = (oof[y == 1] >= b["threshold"]).mean()
    thresholds, rows = {}, []
    for g in np.unique(g_tr):
        pos = oof[(g_tr == g) & (y == 1)]
        thresholds[g] = float(np.quantile(pos, 1 - target, method="lower")) if len(pos) >= 20 else b["threshold"]
    for g in np.unique(g_te):
        m = g_te == g
        for label, t in (("one threshold", b["threshold"]), ("group thresholds", thresholds.get(g, b["threshold"]))):
            flag = p[m] >= t
            rows.append({"group": g, "policy": label, "threshold": t, "n": int(m.sum()),
                         "recall": float(flag[y_te[m] == 1].mean()) if (y_te[m] == 1).any() else np.nan,
                         "false_alarm_rate": float(flag[y_te[m] == 0].mean()) if (y_te[m] == 0).any() else np.nan,
                         "flagged": int(flag.sum())})
    return pd.DataFrame(rows), float(target)


def intervention_plan(risk, contacts, success_rate):
    """Expected students kept, contacting the highest-risk first versus at random.

    success_rate is an ASSUMPTION supplied by the user; this data cannot estimate it.
    """
    ranked = np.sort(risk)[::-1]
    n = np.arange(0, len(risk) + 1)
    model = np.concatenate([[0], np.cumsum(ranked)]) * success_rate
    random = n * risk.mean() * success_rate
    return {"n": n, "model": model, "random": random,
            "at_capacity": (float(model[contacts]), float(random[contacts]))}


def advisor_report(title, risk, threshold, factors, goals) -> bytes:
    """One-page PDF for an advising meeting. factors: [(label, contribution)], goals: [text]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.95, "Student support summary (confidential)", fontsize=17, weight="bold")
    fig.text(0.08, 0.925, title, fontsize=11)
    fig.text(0.08, 0.87, f"{risk:.0%}", fontsize=38, weight="bold")
    fig.text(0.27, 0.885, f"estimated risk; alert level is {threshold:.0%}", fontsize=11)
    fig.text(0.27, 0.865, "Follow-up suggested" if risk >= threshold else "No alert", fontsize=11, weight="bold")
    ax = fig.add_axes([0.38, 0.52, 0.52, 0.29])
    labels, values = zip(*factors[::-1])
    ax.barh(labels, [v * 100 for v in values], color=["#f47230" if v > 0 else "#257de0" for v in values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("What moved this estimate (percentage points)", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.text(0.08, 0.45, "Possible goals to discuss", fontsize=13, weight="bold")
    y = 0.425
    for g in goals or ["No simple change clears the alert. Please talk with the student directly."]:
        for line in textwrap.wrap("- " + g, 90):
            fig.text(0.08, y, line, fontsize=10)
            y -= 0.02
    note = ("This is a statistical estimate from historical data, not a judgement about the student. The factors are "
            "associations, not causes. It must not be used for penalties, admission or funding decisions.")
    fig.text(0.08, 0.08, textwrap.fill(note, 95), fontsize=9, style="italic")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


if __name__ == "__main__":
    precompute()
