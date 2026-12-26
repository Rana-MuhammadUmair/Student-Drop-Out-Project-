"""Run every experiment:  python -m eduwarn.train   (add --quick for a fast check)."""
import argparse, json, time, warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import GroupKFold, train_test_split

from . import config, explain, metrics
from .data import LOADERS, ROOT
from .models import SEED, candidates, fit_calibrated, pipeline

warnings.filterwarnings("ignore", category=UserWarning)
RESULTS, FIGS, MODELS = ROOT / "results", ROOT / "results" / "figures", ROOT / "models"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=140)
    plt.close(fig)


def curves(y, probs, tag):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        pre, rec, _ = precision_recall_curve(y, p)
        obs, mean = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax[0].plot(fpr, tpr, label=name)
        ax[1].plot(rec, pre, label=name)
        ax[2].plot(mean, obs, "o-", label=name)
    ax[0].plot([0, 1], [0, 1], "k:"); ax[2].plot([0, 1], [0, 1], "k:")
    for a, t, xl, yl in zip(ax, ["ROC", "Precision-recall", "Calibration"],
                            ["False positive rate", "Recall", "Predicted risk"],
                            ["True positive rate", "Precision", "Observed rate"]):
        a.set(title=t, xlabel=xl, ylabel=yl)
    ax[0].legend(fontsize=8)
    save(fig, f"{tag}_curves")


def run_stage(dataset, stage, df, train_i, test_i, n_iter):
    cols = config.stage_features(dataset, stage, df.columns)
    raw_tr, raw_te = df.iloc[train_i][cols], df.iloc[test_i][cols]
    Xtr, Xte = config.engineer(raw_tr), config.engineer(raw_te)
    ytr, yte = df.y.to_numpy()[train_i], df.y.to_numpy()[test_i]
    fitted = {}
    for name in candidates():
        model, oof, info = fit_calibrated(name, Xtr, ytr, n_iter)
        t = metrics.best_threshold(ytr, oof)
        p = model.predict_proba(Xte)[:, 1]
        fitted[name] = dict(model=model, oof=oof, p=p, threshold=t, info=info,
                            cv_pr_auc=average_precision_score(ytr, oof))
        print(f"  {dataset}/{stage}/{name}: cvPR={fitted[name]['cv_pr_auc']:.3f} testAUC={roc_auc_score(yte, p):.3f}", flush=True)
    chosen = max(fitted, key=lambda n: fitted[n]["cv_pr_auc"])  # selected WITHOUT looking at the test set
    best = fitted[chosen]
    rows = []
    for name, f in fitted.items():
        rows.append({"model": name, "selected": name == chosen, "threshold": f["threshold"], "cv_pr_auc": f["cv_pr_auc"],
                     **f["info"], **metrics.evaluate(yte, f["p"], f["threshold"]),
                     "ci": metrics.bootstrap_ci(yte, f["p"], f["threshold"]),
                     "auc_gap_to_selected_ci": None if name == chosen else metrics.paired_auc_difference(yte, best["p"], f["p"])})
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    rows.append({"model": "Baseline (base rate)", "selected": False, "threshold": float(ytr.mean()),
                 **metrics.evaluate(yte, dummy, float(ytr.mean()))})

    q = metrics.conformal_quantiles(ytr, best["oof"])
    sets = [metrics.conformal_set(x, q) for x in best["p"]]
    conformal = {"target_coverage": 0.9, "coverage": float(np.mean([y in s for y, s in zip(yte, sets)])),
                 "coverage_at_risk": float(np.mean([1 in s for y, s in zip(yte, sets) if y == 1])),
                 "needs_human_review": float(np.mean([len(s) != 1 for s in sets]))}
    np.savez_compressed(RESULTS / f"predictions_{dataset}_{stage}.npz", y_train=ytr, y_test=yte,
                        **{f"oof_{n}": f["oof"] for n, f in fitted.items()}, **{f"test_{n}": f["p"] for n, f in fitted.items()})
    bundle = {"dataset": dataset, "stage": stage, "model_name": chosen, "model": best["model"], "features": cols,
              "threshold": best["threshold"], "conformal_q": q,
              "background": raw_tr.sample(min(50, len(raw_tr)), random_state=SEED),
              "reference": raw_tr, "medians": raw_tr.median().to_dict(),
              "ranges": {c: (float(raw_tr[c].min()), float(raw_tr[c].max())) for c in cols}}
    joblib.dump(bundle, MODELS / f"{dataset}__{stage}.joblib", compress=3)

    tag = f"{dataset}_{stage}"
    curves(yte, {n: f["p"] for n, f in fitted.items()}, tag)
    cm = confusion_matrix(yte, best["p"] >= best["threshold"])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["not flagged", "flagged"],
           yticklabels=["not at risk", "at risk"], title=f"{chosen} (test)")
    save(fig, f"{tag}_confusion")
    th = np.linspace(0.05, 0.7, 60)
    nb, everyone = metrics.net_benefit(yte, best["p"], th)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(th, nb, label="model"); ax.plot(th, everyone, label="contact everyone"); ax.axhline(0, color="k", ls=":", label="contact nobody")
    ax.set(xlabel="Threshold probability", ylabel="Net benefit", title="Decision curve", ylim=(-0.05, yte.mean() + 0.02)); ax.legend()
    save(fig, f"{tag}_decision")

    sample = raw_te.sample(min(120, len(raw_te)), random_state=SEED)
    sv = explain.shap_values(bundle, sample)
    importance = pd.Series(np.abs(sv.values).mean(0), index=cols).sort_values(ascending=False)
    import shap
    sv.feature_names = [config.pretty(c) for c in cols]
    plt.figure()
    shap.plots.beeswarm(sv, max_display=12, show=False)
    save(plt.gcf(), f"{tag}_shap")

    return {"stage": stage, "n_features": len(cols), "selected": chosen, "models": rows, "conformal": conformal,
            "capacity": metrics.capacity_table(yte, best["p"]),
            "shap_importance": importance.head(12).to_dict()}, bundle, best["p"]


def quick_auc(df, cols, train_i, test_i):
    """Same Random Forest for every variant, so only the feature set / population changes."""
    est = candidates()["Random Forest"][0].set_params(min_samples_leaf=3)
    Xtr, Xte = config.engineer(df.iloc[train_i][cols]), config.engineer(df.iloc[test_i][cols])
    p = pipeline(list(Xtr.columns), est).fit(Xtr, df.y.iloc[train_i]).predict_proba(Xte)[:, 1]
    return {"roc_auc": roc_auc_score(df.y.iloc[test_i], p), "pr_auc": average_precision_score(df.y.iloc[test_i], p)}


def ablations(dataset, df, train_i, test_i):
    fam, out = config.family(dataset), []
    for stage in config.STAGES[fam]:
        cols = config.stage_features(dataset, stage, df.columns)
        for label, extra in [("primary (deployable)", []),
                             ("+ timing-uncertain fields", config.TIMING_RISK[fam]),
                             ("+ sensitive attributes", config.SENSITIVE[fam])]:
            out.append({"stage": stage, "variant": label,
                        **quick_auc(df, cols + [c for c in extra if c in df], train_i, test_i)})
    return out


def course_generalisation(df):
    """Train on some degree programmes, test on programmes never seen: a proxy for external validity."""
    out = []
    for stage in config.STAGES["dropout"]:
        cols = config.stage_features("dropout", stage, df.columns)
        scores = [quick_auc(df, cols, tr, te)["roc_auc"] for tr, te in GroupKFold(5).split(df, df.y, df.course)]
        out.append({"stage": stage, "mean_auc_unseen_courses": float(np.mean(scores)),
                    "min": float(min(scores)), "max": float(max(scores))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer search iterations")
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    for d in (RESULTS, FIGS, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    start, results = time.time(), {}
    for dataset in args.datasets:
        df, levels = LOADERS[dataset]()
        train_i, test_i = train_test_split(np.arange(len(df)), test_size=0.2, stratify=df.y, random_state=SEED)
        res = {"n": len(df), "n_train": len(train_i), "n_test": len(test_i), "positive_rate": float(df.y.mean()),
               "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()), "stages": []}
        flags = {}
        for stage in config.STAGES[config.family(dataset)]:
            r, bundle, p = run_stage(dataset, stage, df, train_i, test_i, 3 if args.quick else 10)
            bundle["levels"] = levels
            joblib.dump(bundle, MODELS / f"{dataset}__{stage}.joblib", compress=3)
            res["stages"].append(r)
            flags[stage] = p >= bundle["threshold"]
        yte = df.y.to_numpy()[test_i]
        seen = np.zeros(len(yte), bool)
        res["first_flag"] = []
        for stage, f in flags.items():
            new = f & ~seen
            seen |= f
            res["first_flag"].append({"stage": stage, "newly_caught": float(new[yte == 1].mean()),
                                      "cumulative": float(seen[yte == 1].mean()),
                                      "cumulative_false_alarm_rate": float(seen[yte == 0].mean())})
        last = list(flags)[-1]
        bundle = joblib.load(MODELS / f"{dataset}__{last}.joblib")
        test = df.iloc[test_i]
        p = explain.predict(bundle, test)
        if dataset == "dropout":
            groups = {"gender (1=male)": test.gender.to_numpy(),
                      "age at enrolment": np.where(test.age_at_enrollment > 23, "over 23", "23 or under"),
                      "scholarship": test.scholarship_holder.to_numpy()}
        else:
            groups = {"sex": np.array(levels["sex"])[test.sex]}
        res["fairness"] = {}
        for stage in flags:
            b = joblib.load(MODELS / f"{dataset}__{stage}.joblib")
            res["fairness"][stage] = metrics.group_report(yte, explain.predict(b, test), b["threshold"], groups)
        res["ablations"] = ablations(dataset, df, train_i, test_i)
        if dataset == "dropout":
            res["unseen_courses"] = course_generalisation(df)
            d2 = df[df.outcome != "Enrolled"].reset_index(drop=True)
            tr, te = train_test_split(np.arange(len(d2)), test_size=0.2, stratify=d2.y, random_state=SEED)
            res["without_enrolled"] = [{"stage": s, **quick_auc(d2, config.stage_features(dataset, s, d2.columns), tr, te)}
                                       for s in config.STAGES["dropout"]]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            df.outcome.value_counts().plot.bar(ax=ax, rot=0, title="Outcome distribution", xlabel="")
            save(fig, "dropout_outcomes")
            test.to_csv(RESULTS / "sample_cohort.csv", index=False)
        results[dataset] = res
        (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
