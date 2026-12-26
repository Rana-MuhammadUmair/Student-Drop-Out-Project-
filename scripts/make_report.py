"""Build the project report from results/metrics.json:  python scripts/make_report.py"""
import json
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eduwarn import insights
R = json.loads((ROOT / "results" / "metrics.json").read_text())
FIG = ROOT / "results" / "figures"
D = R["dropout"]

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.9))
for name, size in (("Normal", 11), ("Title", 20), ("Heading 1", 15), ("Heading 2", 12.5)):
    st = doc.styles[name]
    st.font.name, st.font.size = "Calibri", Pt(size)
    st.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Calibri")
    if name != "Normal":
        st.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
H, P = doc.add_heading, doc.add_paragraph


def bullets(items):
    for i in items:
        P(i, style="List Bullet")


def table(head, rows):
    t = doc.add_table(rows=1, cols=len(head), style="Light Grid Accent 1")
    for i, row in enumerate([head] + rows):
        cells = t.rows[0].cells if i == 0 else t.add_row().cells
        for c, v in zip(cells, row):
            c.text = str(v)
            c.paragraphs[0].runs[0].font.size = Pt(8.5)
    P()


def figure(name, caption, width=6.3):
    doc.add_picture(str(FIG / f"{name}.png"), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    p = P(caption)
    p.runs[0].italic, p.runs[0].font.size = True, Pt(9)


def stage(d, s):
    return next(x for x in R[d]["stages"] if x["stage"] == s)


def chosen(d, s):
    return next(m for m in stage(d, s)["models"] if m.get("selected"))


def nice(s):
    return s.replace("_", " ")


pct = lambda v: f"{v:.0%}"
f3 = lambda v: f"{v:.3f}"

H("Explainable Student Academic Performance and Dropout Prediction", 0)
P("Data Science CCP report\nStudent: Rana\nIqra University, BE Software Engineering")

H("Abstract", 1)
e, s1, s2 = (chosen("dropout", s) for s in ("enrollment", "semester_1", "semester_2"))
P(f"We build early-warning models that use only information available at each prediction date. On {D['n_test']} "
  f"held-out students, dropout ROC-AUC is {e['roc_auc']:.2f} at enrolment, {s1['roc_auc']:.2f} after semester 1 and "
  f"{s2['roc_auc']:.2f} after semester 2. Logistic Regression, SVM, Random Forest and XGBoost are compared, "
  "probabilities are calibrated, each prediction is explained with SHAP, and uncertainty, fairness and "
  "generalisation to unseen degree programmes are tested.")

H("1. Problem and objectives", 1)
P("Institutions may identify at-risk students too late, and many predictive models do not explain their decisions.")
table(["CCP objective", "How it is addressed", "Section"], [
    ["Identify relevant factors", "SHAP importance per prediction date", "5"],
    ["Develop an early-warning model", "Three dated stages with an alert policy", "3, 4"],
    ["Compare classifiers", "LR, SVM, RF, XGBoost and a baseline", "4"],
    ["Explain individual predictions", "SHAP on the calibrated probability", "5"],
    ["Evaluate early-stage feature availability", "Ablation study and timing audit", "3, 6"]])

H("2. Data", 1)
table(["Dataset", "Rows", "Positive class", "Positive rate"], [
    ["UCI Predict Students' Dropout and Academic Success", D["n"], "Dropout", pct(D["positive_rate"])],
    ["UCI Student Performance, Portuguese", R["school_por"]["n"], "Final grade below 10", pct(R["school_por"]["positive_rate"])],
    ["UCI Student Performance, Mathematics", R["school_mat"]["n"], "Final grade below 10", pct(R["school_mat"]["positive_rate"])]])
if not (ROOT / "data" / "dropout_official.csv").exists():
    P("The dropout file used is a public copy with 34 features; the official 36-feature release also contains "
      "admission grade and previous qualification grade. The school files share some students, so they are "
      "modelled separately.")
P("No approved anonymised university data was available, so results describe these Portuguese institutions only.")
figure("dropout_outcomes", "Figure 1. Outcomes in the dropout data.", 4.0)

H("3. Method", 1)
H("3.1 Feature availability and leakage control", 2)
table(["Dataset", "Prediction date", "Information allowed"], [
    ["Dropout", "Enrolment", "Application, background and macro-economic fields"],
    ["Dropout", "End of semester 1", "Above plus semester 1 results"],
    ["Dropout", "End of semester 2", "Above plus semester 2 results"],
    ["School", "Start", "Background, past failures and survey answers"],
    ["School", "Period 1 / Period 2", "Above plus G1 / G1 and G2"]])
bullets([
    "Fields with an unknown or later capture date are excluded: debtor status, tuition fees up to date, total absences and paid classes.",
    "Gender, sex, nationality, international status and special educational needs are not model inputs. They are used to audit outcomes.",
    "The final grade G3 defines the school target and is never an input."])
H("3.2 Training and selection", 2)
bullets([
    "Stratified 80/20 split with a fixed seed. The test set plays no part in tuning, model choice or calibration.",
    "Randomised hyper-parameter search (10 configurations, 5 folds) for each classifier.",
    "Sigmoid or isotonic calibration, chosen by out-of-fold Brier score.",
    "The model for each stage is chosen by cross-validated PR-AUC.",
    "The alert threshold maximises F2 on out-of-fold predictions while flagging at most 1.5 times the base rate."])
P("The capacity limit was added after a first run with an unrestricted F2 threshold flagged most students at the "
  "earliest stage. Because that was seen on the test set, threshold-based figures (precision, recall, F1) are "
  "slightly less independent than ROC-AUC and Brier score, which the change does not affect.")

H("4. Classifier comparison", 1)
for d, title in (("dropout", "Dropout"), ("school_por", "School failure, Portuguese"), ("school_mat", "School failure, Mathematics")):
    H(title, 2).paragraph_format.page_break_before = d == "school_mat"
    rows = []
    for s in R[d]["stages"]:
        for m in s["models"]:
            rows.append([nice(s["stage"]), m["model"] + (" *" if m.get("selected") else ""), f3(m["precision"]),
                         f3(m["recall"]), f3(m["f1"]), f3(m["roc_auc"]), f3(m["brier"]), f3(m["ece"])])
    table(["Stage", "Model", "Precision", "Recall", "F1", "ROC-AUC", "Brier", "ECE"], rows)
P("* chosen by cross-validation. The baseline predicts the base rate for everyone.")
ci = s1["ci"]["roc_auc"]
x = next(m for m in stage("dropout", "semester_1")["models"] if m["model"] == "XGBoost")
P(f"Differences between classifiers are small compared with the gain from waiting one semester. The 95% interval "
  f"for the chosen semester 1 model's ROC-AUC is {ci[0]:.3f} to {ci[1]:.3f}. XGBoost scored higher there on the "
  f"test set ({x['roc_auc']:.3f} against {s1['roc_auc']:.3f}); the choice was not changed, because that would be "
  "selecting on test data. The school test sets are small, so their rankings are unstable.")
figure("dropout_semester_1_curves", "Figure 2. ROC, precision-recall and calibration after semester 1.")
figure("dropout_semester_1_confusion", "Figure 3. Confusion matrix after semester 1.", 3.0)

H("5. Factors and explanations", 1)
P("SHAP values are computed on the final calibrated probability using the original fields, so the contributions "
  "for one student add up to the difference between that student's risk and the average risk.")
table(["Dropout stage", "Strongest factors (mean absolute SHAP, probability points)"], [
    [nice(s["stage"]), ", ".join(f"{nice(k).replace('curricular units ', '')} ({v * 100:.1f})"
                                 for k, v in list(s["shap_importance"].items())[:4])] for s in D["stages"]])
figure("dropout_semester_1_shap", "Figure 4. SHAP summary after semester 1.", 5.5)
P("At enrolment the signal comes from age, scholarship and programme. Once results exist, the number of units "
  "passed dominates. For school performance the earlier period grades dominate. These are associations used by "
  "the model, not proven causes.")
P("The dashboard shows a SHAP waterfall for any student, what-if sliders, and the smallest one- or two-field "
  "changes that would move the student below the threshold.")

H("6. Early-warning value and feature availability", 1)
table(["Stage", "Dropouts flagged so far", "Non-dropouts flagged so far"],
      [[nice(f["stage"]), pct(f["cumulative"]), pct(f["cumulative_false_alarm_rate"])] for f in D["first_flag"]])
P("Flags accumulate across stages, so false alarms rise too. A flag should start a light-touch conversation, not a sanction.")
table(["Stage", "Primary ROC-AUC", "+ timing-uncertain", "+ sensitive"], [
    [nice(s)] + [f3(a["roc_auc"]) for a in D["ablations"] if a["stage"] == s]
    for s in ("enrollment", "semester_1", "semester_2")])
P("This ablation uses one fixed Random Forest so that only the inputs differ. Fee and debt status raise enrolment "
  "performance noticeably; an institution that can confirm these are recorded before the prediction date should "
  "consider adding them. Sensitive attributes add little.")
table(["Stage", "Mean ROC-AUC on unseen programmes", "Worst", "Best"], [
    [nice(u["stage"]), f3(u["mean_auc_unseen_courses"]), f3(u["min"]), f3(u["max"])] for u in D["unseen_courses"]])
P("Performance falls when whole degree programmes are held out, so a new programme needs local validation.")

H("7. Decision support, uncertainty and fairness", 1)
table(["Stage", "Share contacted", "Dropouts reached", "Precision"], [
    [nice(s["stage"]), pct(c["share"]), pct(c["recall"]), pct(c["precision"])] for s in D["stages"] for c in s["capacity"][:3]])
figure("dropout_semester_1_decision", "Figure 5. Decision curve: net benefit against contacting everyone or nobody.", 4.8)
table(["Dataset and stage", "Conformal coverage (target 90%)", "Sent for human review"], [
    [f"{d} {nice(s['stage'])}", pct(s["conformal"]["coverage"]), pct(s["conformal"]["needs_human_review"])]
    for d in R for s in R[d]["stages"]])
P("The conformal sets are calibrated on out-of-fold scores, so coverage is approximate and falls short on some small school stages.")
rows = []
for s, groups in D["fairness"].items():
    for name, gs in groups.items():
        for g in gs:
            rows.append([nice(s), name, g["group"], g["n"], pct(g["base_rate"]), pct(g["recall"]), pct(g["false_positive_rate"])])
table(["Stage", "Attribute", "Group", "n", "Dropout rate", "Recall", "False alarm rate"], rows)


def group(s, attr, g, key):
    return next(x for x in D["fairness"][s][attr] if x["group"] == g)[key]


P(f"The clearest gap concerns scholarship holders: after semester 1 the model finds only "
  f"{pct(group('semester_1', 'scholarship', '1', 'recall'))} of their dropouts, against "
  f"{pct(group('semester_1', 'scholarship', '0', 'recall'))} for others. Older entrants receive more false alarms. "
  "Removing sensitive inputs does not by itself make a model fair, so advisors should review these groups directly "
  "and group-specific thresholds should be studied with the institution's ethics process.")

H("8. System", 1)
bullets(["Streamlit dashboard: student explanation, what-if, cohort priority list, drift check, model and fairness views.",
         "REST API that rejects fields not available at the requested stage.",
         "Automated tests for leakage, probability range, SHAP additivity, counterfactual limits and the API."])

H("9. Advanced analytics", 1)
bullets([
    "Explanation-space risk map: students are positioned by their SHAP values, and flagged students are clustered into three descriptive personas.",
    "Risk journey: each student's estimate across prediction dates, with the factors behind the change.",
    "Similar-student lookup: held-out students with the closest explanations and their actual outcomes.",
    "Intervention planner: targeted against random contact for a chosen capacity. The support success rate is a user assumption.",
    "Advisor report: a one-page PDF for a support meeting."])
H("9.1 Reducing the fairness gap", 2)
P("Separate thresholds for scholarship and non-scholarship students were set on training out-of-fold scores to aim "
  "for equal recall, then applied to the held-out students.")
rows = []
for s in ("enrollment", "semester_1", "semester_2"):
    t, _ = insights.fair_thresholds("dropout", s, "scholarship_holder")
    for _, r in t.iterrows():
        rows.append([nice(s), "yes" if r.group else "no", r.policy, pct(r.recall), pct(r.false_alarm_rate), int(r.flagged)])
table(["Stage", "Scholarship", "Policy", "Recall", "False alarm rate", "Flagged"], rows)
P("Recall for scholarship holders improves, most at the earlier stages, at the price of more false alarms in that "
  "group. Using a group attribute in a decision rule needs ethics and legal approval, so it is offered as an "
  "analysis and is not the default.")
for n, caption in ((0, "Dashboard overview."), (2, "Risk map and personas.")):
    shot = ROOT / "results" / "figures" / f"dashboard_{n}.png"
    if shot.exists():
        doc.add_picture(str(shot), width=Inches(5.6))
        P(caption).runs[0].italic = True

H("10. Limitations and future work", 1)
bullets(["Data come from Portugal and are not evidence about students in Pakistan. Local validation is required.",
         "The split is random; no dates are available for testing on a later cohort.",
         "Students still enrolled are counted as not dropped out, although some may drop out later.",
         "Some students may already have left by the end of a semester, which would make later stages look better than they are in practice.",
         "Next steps: approved local data, temporal validation, and a trial of whether alerts followed by support reduce dropout."])

H("References", 1)
for r in [
    "Realinho, V., Vieira Martins, M., Machado, J., Baptista, L. (2021). Predict Students' Dropout and Academic Success. UCI. doi:10.24432/C5MC89",
    "Cortez, P. (2008). Student Performance. UCI. doi:10.24432/C5TG7T",
    "Breiman, L. (2001). Random forests. Machine Learning, 45.",
    "Cortes, C., Vapnik, V. (1995). Support-vector networks. Machine Learning, 20.",
    "Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD.",
    "Lundberg, S., Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.",
    "Vickers, A., Elkin, E. (2006). Decision curve analysis. Medical Decision Making, 26.",
    "Angelopoulos, A., Bates, S. (2021). A gentle introduction to conformal prediction. arXiv:2107.07511."]:
    P(r, style="List Number")

doc.save(ROOT / "Project_Report.docx")
print("ok")
