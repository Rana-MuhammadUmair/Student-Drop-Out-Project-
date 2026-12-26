"""SHAP on the calibrated probability, in terms of original fields, plus what-if suggestions."""
from itertools import combinations, product
import numpy as np
import pandas as pd
import shap

from .config import ACTIONABLE, engineer


def predict(bundle, raw: pd.DataFrame) -> np.ndarray:
    return bundle["model"].predict_proba(engineer(raw[bundle["features"]]))[:, 1]


def shap_values(bundle, raw: pd.DataFrame, seed=42):
    """Contributions are in probability points and add up to (prediction - average prediction)."""
    cols = bundle["features"]
    f = lambda a: predict(bundle, pd.DataFrame(a, columns=cols))
    masker = shap.maskers.Independent(bundle["background"][cols].astype(float), max_samples=len(bundle["background"]))
    explainer = shap.PermutationExplainer(f, masker, seed=seed)
    return explainer(raw[cols].astype(float), max_evals=max(500, 8 * len(cols) + 1), silent=True)


def _options(bundle, row, col):
    lo, hi = bundle["ranges"][col]
    now, direction = row[col], ACTIONABLE[col]
    end = hi if direction > 0 else lo
    if (end - now) * direction <= 0:
        return []
    return sorted({float(round(v)) for v in np.linspace(now, end, 5)[1:] if round(v) != now},
                  key=lambda v: abs(v - now))


def counterfactuals(bundle, row: pd.Series, top=5):
    """Smallest one- or two-field changes that bring the model's risk below the alert threshold.

    This shows the model's sensitivity. It is NOT proof that making the change causes a better outcome.
    """
    cols = [c for c in bundle["features"] if c in ACTIONABLE]
    # results from an older period cannot be changed once a newer period exists
    if "g2" in cols:
        cols.remove("g1")
    if any("2nd_sem" in c for c in cols):
        cols = [c for c in cols if "1st_sem" not in c]
    opts = {c: _options(bundle, row, c) for c in cols}
    trials = []
    for k in (1, 2):
        for group in combinations([c for c in cols if opts[c]], k):
            for values in product(*(opts[c] for c in group)):
                new = row.copy()
                for c, v in zip(group, values):
                    new[c] = v
                # a student cannot pass more units than they are enrolled in
                if any(c.endswith("approved") and new[c] > new[c.replace("approved", "enrolled")] for c in group):
                    continue
                cost = sum(abs(v - row[c]) / max(bundle["ranges"][c][1] - bundle["ranges"][c][0], 1)
                           for c, v in zip(group, values))
                trials.append((cost, dict(zip(group, values)), new))
    if not trials:
        return []
    p = predict(bundle, pd.DataFrame([t[2] for t in trials]))
    good = sorted(((c, ch, pr) for (c, ch, _), pr in zip(trials, p) if pr < bundle["threshold"]), key=lambda x: x[0])
    seen, out = set(), []
    for _, change, risk in good:
        key = frozenset(change)
        if key not in seen:
            seen.add(key)
            out.append({"changes": change, "new_risk": float(risk)})
        if len(out) == top:
            break
    return out
