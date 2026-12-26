"""The four required classifiers, tuning, and probability calibration."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import CATEGORICAL

SEED = 42


def candidates():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=5000),
                                {"C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10], "class_weight": [None, "balanced"]}),
        "SVM": (SVC(),
                {"C": [0.3, 1, 3, 10], "gamma": ["scale", 0.003, 0.01, 0.03], "class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=250, random_state=SEED),
                          {"max_depth": [6, 10, 16, None], "min_samples_leaf": [1, 3, 8],
                           "max_features": ["sqrt", 0.3], "class_weight": [None, "balanced"]}),
        "XGBoost": (XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss"),
                    {"n_estimators": [100, 200, 400], "max_depth": [2, 3, 5], "learning_rate": [0.02, 0.05, 0.1],
                     "subsample": [0.8, 1.0], "colsample_bytree": [0.7, 1.0], "min_child_weight": [1, 5]}),
    }


def pipeline(columns, estimator):
    cat = [c for c in columns if c in CATEGORICAL]
    num = [c for c in columns if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), cat),
        ("num", StandardScaler(), num),
    ])
    return Pipeline([("prep", prep), ("clf", estimator)])


def fit_calibrated(name, X, y, n_iter=10):
    """Tune on the training data, pick sigmoid or isotonic by out-of-fold Brier score."""
    estimator, grid = candidates()[name]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(pipeline(list(X.columns), estimator),
                                {f"clf__{k}": v for k, v in grid.items()},
                                n_iter=n_iter, scoring="average_precision", cv=cv,
                                random_state=SEED, n_jobs=-1, refit=False)
    search.fit(X, y)
    best = pipeline(list(X.columns), estimator).set_params(**search.best_params_)
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    trials = {}
    for method in ("sigmoid", "isotonic"):
        model = CalibratedClassifierCV(best, method=method, cv=cv, ensemble=False)
        oof = cross_val_predict(model, X, y, cv=outer, method="predict_proba", n_jobs=-1)[:, 1]
        trials[method] = (brier_score_loss(y, oof), oof, model)
    method = min(trials, key=lambda m: trials[m][0])
    _, oof, model = trials[method]
    model.fit(X, y)
    params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    return model, oof, {"calibration": method, "params": params}
