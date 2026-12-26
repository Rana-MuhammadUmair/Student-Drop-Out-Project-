# Viva guide

## 5-minute demo
1. Overview: the flow chart shows how alerts change from enrolment to semester 2.
2. Student 360: gauge, reasons, risk journey, similar students, advisor PDF. Then try the what-if sliders.
3. Risk map: rotate the 3D view and describe the personas.
4. Planner: move capacity and the assumed success rate. Say clearly that the rate is an assumption.
5. Fairness lab (Semester 1, Scholarship): show the recall gap and what group thresholds cost.
6. Models: ROC, precision-recall, calibration, feature availability.

## Likely questions
**What is data leakage and how did you stop it?** Using information that would not exist at prediction time.
Each stage has an explicit feature list, fields with unknown timing are excluded, and tests enforce it.

**Why not use accuracy?** Classes are imbalanced. Recall, precision, F1, PR-AUC and ROC-AUC show more.

**What is calibration?** Among students given 30% risk, about 30% should drop out. Checked with Brier score,
expected calibration error and the reliability curve.

**Sigmoid or isotonic?** Sigmoid fits an S-curve and suits small data. Isotonic is a flexible step function.
The one with the lower out-of-fold Brier score is used.

**Why is the threshold not 0.5?** Missing a dropout costs more than an extra conversation, so F2 weights recall,
limited by how many students advisors can see.

**What does a SHAP value mean?** The amount a feature moved this student's risk from the average.
It describes the model, not cause and effect.

**Why was Logistic Regression chosen after semester 1 when XGBoost tested higher?** Selection used
cross-validation only. Switching after seeing test results would bias the estimate.

**What is conformal prediction?** It returns a set of plausible labels. When both or neither fit, the case goes
to a person.

**What is the weakest part?** Foreign data, random rather than time-based split, poor early recall for
scholarship holders, and a weak start-of-course school model.

**What is new here?** Dated feature availability, explanations of the calibrated probability, capacity-limited
alerts, uncertainty, fairness audit and unseen-programme testing in one working system. These are known
methods combined carefully; do not claim a new algorithm.

**How is the risk map built?** PCA of each student's SHAP values; k-means on the flagged students. Axes have no
direct meaning, and the personas are descriptions, not proven types.

**Are group thresholds fair?** They narrow the recall gap but raise false alarms for one group and use a
sensitive attribute, so an institution has to approve them.
