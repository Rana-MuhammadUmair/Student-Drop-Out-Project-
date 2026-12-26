"""Early-warning command centre:  streamlit run app.py"""
import json
import numpy as np
import pandas as pd
import streamlit as st

from eduwarn import charts, config, explain, insights, metrics
from eduwarn.data import ROOT

st.set_page_config(page_title="EduWarn: Early Warning", page_icon="🎓", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.2rem}
[data-testid="stMetric"]{background:#191919;border:1px solid #2c2c2f;border-radius:12px;padding:14px 18px}
.hero{border-left:5px solid #338ced;padding:2px 0 2px 16px;margin-bottom:12px}
.hero h1{font-size:1.8rem;margin:0;padding:0}.hero p{color:#9c9c9c;margin:0}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle(dataset, stage):
    return insights.bundle(dataset, stage)


@st.cache_data
def load_test(dataset):
    """Only held-out students, so the demo never scores rows the model trained on."""
    _, test, levels = insights.split(dataset)
    return test, levels


@st.cache_data
def load_insights(dataset):
    return dict(np.load(ROOT / "results" / f"insights_{dataset}.npz"))


@st.cache_data
def load_results():
    return json.loads((ROOT / "results" / "metrics.json").read_text())


@st.cache_data
def group_policy(dataset, stage, attribute):
    return insights.fair_thresholds(dataset, stage, attribute)


def chart(fig, **kw):
    return st.plotly_chart(fig, theme=None, config={"displaylogo": False}, **kw)


TITLES = {"dropout": "University dropout", "school_por": "School failure (Portuguese)", "school_mat": "School failure (Maths)"}
results = load_results()
st.sidebar.title("🎓 EduWarn")
dataset = st.sidebar.selectbox("Dataset", list(results), format_func=TITLES.get)
stage_list = insights.stages(dataset)
pretty_stage = lambda s: s.replace("_", " ").title()
stage = st.sidebar.radio("Prediction date", stage_list, format_func=pretty_stage)
test, levels = load_test(dataset)
bundle, data = load_bundle(dataset, stage), load_insights(dataset)
info = next(s for s in results[dataset]["stages"] if s["stage"] == stage)
threshold = st.sidebar.slider("Alert threshold", 0.02, 0.90, float(round(bundle["threshold"], 2)), 0.01,
                              key=f"t_{dataset}_{stage}", help="Lower = catch more students, with more false alarms.")
bundle = {**bundle, "threshold": threshold}
# start the demo on a clearly at-risk student rather than row 0
example = int(np.argsort(load_insights(dataset)[f"risk_{stage_list[1]}"])[int(0.9 * len(test))])
idx = int(st.sidebar.number_input("Student (held-out row)", 0, len(test) - 1, example, key=f"i_{dataset}"))
st.sidebar.caption(f"Model: {bundle['model_name']}, chosen by cross-validation. Decision support only: a person makes every decision.")

risk, shap_m, y = data[f"risk_{stage}"], data[f"shap_{stage}"], test.y.to_numpy()
flag = risk >= threshold
features = bundle["features"]
names = [config.pretty(f) for f in features]
positive = "Dropout" if dataset == "dropout" else "Fail"

st.markdown(f'<div class="hero"><h1>Student Early-Warning Command Centre</h1>'
            f'<p>{TITLES[dataset]} · prediction date: {pretty_stage(stage)} · {len(test)} held-out students</p></div>',
            unsafe_allow_html=True)
overview, student, risk_tab, plan_tab, fair_tab, model_tab, cohort_tab = st.tabs(
    ["📊 Overview", "🧑‍🎓 Student 360", "🌌 Risk map", "🎯 Planner", "⚖️ Fairness lab", "🔬 Models", "📁 Score a cohort"])

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Students flagged", f"{int(flag.sum())}", f"{flag.mean():.0%} of cohort", delta_color="off")
    b.metric("At-risk students caught", f"{flag[y == 1].mean():.0%}", help="Recall")
    c.metric("Alerts that are correct", f"{y[flag].mean():.0%}" if flag.any() else "n/a", help="Precision")
    d.metric("ROC-AUC", f"{next(m for m in info['models'] if m.get('selected'))['roc_auc']:.3f}")
    defaults = [load_bundle(dataset, s)["threshold"] for s in stage_list]
    chart(charts.sankey([pretty_stage(s) for s in stage_list],
                        [data[f"risk_{s}"] >= t for s, t in zip(stage_list, defaults)], y, positive))
    st.caption("The flow uses each stage's saved alert level.")
    left, right = st.columns(2)
    with left:
        chart(charts.distribution(risk, y, threshold, positive))
    with right:
        imp = np.abs(shap_m).mean(0)
        fig = charts.contributions(names, imp, 10)
        fig.update_traces(marker_color=charts.BLUE, hovertemplate="%{y}: %{x:.1f} points<extra></extra>")
        fig.update_layout(title_text="What matters most overall")
        fig.update_xaxes(title="average effect, percentage points")
        chart(fig)

with student:
    original = test.iloc[idx][features].astype(float)
    row = original.copy()
    editable = [c for c in features if c in config.ACTIONABLE]
    if editable:
        with st.expander("🧪 What-if simulator: change values that can be influenced"):
            cols = st.columns(3)
            for i, c in enumerate(editable):
                lo, hi = bundle["ranges"][c]
                lo, hi = min(lo, original[c]), max(hi, original[c])
                if lo < hi:
                    row[c] = cols[i % 3].slider(config.pretty(c), float(lo), float(hi), float(original[c]),
                                                key=f"{dataset}{stage}{idx}{c}")
    one = pd.DataFrame([row])
    r = float(explain.predict(bundle, one)[0])
    changed = not row.equals(original)
    values = explain.shap_values(bundle, one).values[0] if changed else shap_m[idx]
    cset = metrics.conformal_set(r, bundle["conformal_q"])
    left, right = st.columns([1, 2])
    with left:
        chart(charts.gauge(r, threshold))
        st.metric("Model certainty", "Uncertain: review" if len(cset) != 1 else "Clear",
                  help="From a 90% conformal prediction set.")
        if changed:
            st.metric("Change from what-if", f"{(r - risk[idx]) * 100:+.0f} points")
    with right:
        chart(charts.contributions(names, values))
    all_thresholds = [load_bundle(dataset, s)["threshold"] for s in stage_list]
    left, right = st.columns(2)
    with left:
        chart(charts.journey([pretty_stage(s) for s in stage_list], [data[f"risk_{s}"][idx] for s in stage_list], all_thresholds))
        pos = stage_list.index(stage)
        if pos:
            previous = stage_list[pos - 1]
            before = dict(zip(load_bundle(dataset, previous)["features"], data[f"shap_{previous}"][idx]))
            delta = sorted(((f, v - before.get(f, 0)) for f, v in zip(features, shap_m[idx])), key=lambda x: -abs(x[1]))[:3]
            st.write("**Biggest reasons it changed since " + pretty_stage(previous) + ":** " +
                     ", ".join(f"{config.pretty(f)} ({v * 100:+.0f})" for f, v in delta))
    with right:
        near, _ = insights.similar_students(shap_m, idx)
        st.markdown("**Students with the most similar reasons, and what happened**")
        outcome = test.outcome if "outcome" in test else pd.Series(np.where(y == 1, "Fail", "Pass"))
        st.dataframe(pd.DataFrame({"row": near, "risk": [f"{risk[i]:.0%}" for i in near],
                                   "actual outcome": outcome.iloc[near].to_numpy()}), hide_index=True, width="stretch")
        st.caption(f"{int(y[near].sum())} of {len(near)} similar students had the outcome '{positive}'.")
    goals = []
    if r >= threshold:
        st.subheader("What would need to be different to clear the alert")
        cf = explain.counterfactuals(bundle, row)
        def shown(k, v):
            return ("yes" if v else "no") if k in ("scholarship_holder", "schoolsup") else f"{v:g}"

        goals = ["; ".join(f"{config.pretty(k)}: {shown(k, row[k])} to {shown(k, v)}" for k, v in x["changes"].items())
                 + f" (estimate becomes {x['new_risk']:.0%})" for x in cf[:3]]
        if goals:
            for g in goals:
                st.write("- " + g)
            st.caption("Model sensitivity, usable as goals to discuss. Not a promise of a better outcome.")
        else:
            st.info("No one- or two-field change clears the alert. Refer to an advisor.")
    order = np.argsort(-np.abs(values))[:8]
    st.download_button("📄 Download advisor report (PDF)",
                       insights.advisor_report(f"{TITLES[dataset]}, {pretty_stage(stage)}, row {idx}", r, threshold,
                                               [(names[i], values[i]) for i in order], goals),
                       f"advisor_report_{idx}.pdf", "application/pdf")

with risk_tab:
    st.markdown("Each dot is a student. **Students sit close together when the model gives similar reasons** for their "
                "risk. Flagged students are grouped into personas so support can be designed per group.")
    a, b = st.columns(2)
    three_d = a.toggle("3D view (drag to rotate)", True)
    color_by = b.radio("Colour by", ["persona", "risk"], horizontal=True)
    xyz, persona = insights.risk_map(shap_m, flag)
    text = np.where(y == 1, f"actual: {positive}", f"actual: not {positive.lower()}")
    chart(charts.map_figure(xyz, risk, persona, text, idx, three_d, color_by))
    cols = st.columns(3)
    for i, col in enumerate(cols):
        m = persona == i
        if not m.any():
            continue
        with col:
            st.metric(f"Persona {'ABC'[i]}", f"{int(m.sum())} students")
            st.markdown(f"Actual {positive.lower()} rate: **{y[m].mean():.0%}**")
            for f, v in insights.persona_profile(shap_m, persona, features, i):
                note = ""
                if f in ("scholarship_holder", "displaced", "daytime_evening_attendance"):
                    note = f"; {test[f][m].mean():.0%} are yes"
                elif f in levels:
                    note = f"; mostly {levels[f][int(test[f][m].mode()[0])]}"
                elif f not in config.CATEGORICAL:  # category code numbers would mean nothing to a reader
                    note = f"; typical value {test[f][m].median():g}"
                st.write(f"- {config.pretty(f)} (+{v * 100:.0f} points{note})")
    st.caption("Personas are descriptive clusters of model explanations, not proven student types.")

with plan_tab:
    st.markdown("**If advisors can only contact some students, who should they see and what might it achieve?**")
    a, b = st.columns(2)
    contacts = a.slider("Students advisors can contact", 1, len(test), max(1, len(test) // 5), key=f"c_{dataset}")
    success = b.slider("Assumed share of at-risk students that support retains", 0, 60, 20, format="%d%%") / 100
    plan = insights.intervention_plan(risk, contacts, success)
    model_gain, random_gain = plan["at_capacity"]
    top = np.argsort(-risk)[:contacts]
    a, b, c = st.columns(3)
    a.metric("Expected retained, targeted", f"{model_gain:.0f}")
    b.metric("Expected retained, random", f"{random_gain:.0f}")
    c.metric("At-risk students reached", f"{y[top].sum()} of {y.sum()}")
    chart(charts.planner(plan, contacts))
    st.warning("The support success rate is your assumption. This data cannot measure it; only a real trial can.")
    st.download_button("Download contact list", pd.DataFrame({"row": top, "risk": risk[top].round(3)}).to_csv(index=False),
                       "contact_list.csv")

with fair_tab:
    st.markdown("**Does the model serve every group equally, and can the gap be reduced?**")
    attrs = {"dropout": {"scholarship_holder": "Scholarship", "gender": "Gender"}}.get(dataset, {"sex": "Sex"})
    attr = st.selectbox("Group by", list(attrs), format_func=attrs.get)
    table, target = group_policy(dataset, stage, attr)

    def group_name(g):
        if attr in levels:
            return levels[attr][int(g)]
        if attr == "scholarship_holder":
            return "scholarship" if g else "no scholarship"
        return "male" if g else "female"

    left, right = st.columns(2)
    with left:
        chart(charts.fairness(table, "recall", "At-risk students caught (recall)", group_name))
    with right:
        chart(charts.fairness(table, "false_alarm_rate", "False alarm rate", group_name))
    totals = table.groupby("policy").flagged.sum()
    st.info(f"Group thresholds aim for about {target:.0%} recall in each group. Total alerts go from "
            f"{totals['one threshold']} to {totals['group thresholds']}. Thresholds were set on training data only.")
    st.caption("Using a group attribute to set thresholds is a policy decision that needs ethics and legal approval. "
               "Small groups give unstable figures. This view uses the saved threshold, not the slider.")
    shown = table.assign(group=table.group.map(group_name))
    for c in ("recall", "false_alarm_rate", "threshold"):
        shown[c] = shown[c].map("{:.0%}".format)
    st.dataframe(shown, hide_index=True, width="stretch")

with model_tab:
    z = np.load(ROOT / "results" / f"predictions_{dataset}_{stage}.npz")
    probs = {m["model"]: z[f"test_{m['model']}"] for m in info["models"] if f"test_{m['model']}" in z}
    for col, fig in zip(st.columns(3), charts.performance(z["y_test"], probs)):
        with col:
            chart(fig)
    st.caption("Held-out test set, used once.")
    st.dataframe(pd.DataFrame(info["models"]).drop(columns=["ci", "params", "auc_gap_to_selected_ci"], errors="ignore"),
                 hide_index=True)
    st.subheader("Effect of feature availability")
    st.dataframe(pd.DataFrame(results[dataset]["ablations"]), hide_index=True)

with cohort_tab:
    up = st.file_uploader("Upload a cohort CSV (same column names as results/sample_cohort.csv). Empty = held-out students.", type="csv")
    cohort = pd.read_csv(up) if up else test
    missing = [c for c in features if c not in cohort]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        clean = cohort[features].apply(pd.to_numeric, errors="coerce")
        if clean.isna().any().any() or clean.empty:
            st.error("The file is empty or has blank or non-numeric values. Fix these first.")
        else:
            p = explain.predict(bundle, clean)
            ranked = clean.assign(risk=p, alert=p >= threshold).sort_values("risk", ascending=False)
            st.metric("Students flagged", f"{int(ranked.alert.sum())} of {len(ranked)}")
            st.dataframe(ranked.head(200))
            st.download_button("Download priority list", ranked.to_csv(index_label="row"), "priority_list.csv")
            drift = pd.Series({c: metrics.psi(bundle["reference"][c], clean[c]) for c in features})
            st.subheader("Data drift check (PSI)")
            if (drift > 0.2).any():
                st.warning("This cohort differs from the training data: " + ", ".join(map(config.pretty, drift[drift > 0.2].index)))
            else:
                st.success("No feature has drifted past PSI 0.2.")
            st.bar_chart(drift.sort_values(ascending=False).head(10))
