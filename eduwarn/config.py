"""Feature availability: which fields are really known at each prediction date."""
import numpy as np
import pandas as pd

# Never used as predictors. Kept only to audit fairness.
SENSITIVE = {
    "dropout": ["gender", "nacionality", "international", "educational_special_needs"],
    "school": ["sex"],
}
# Recorded in the data, but the date they were captured is unknown or is after the prediction date.
TIMING_RISK = {"dropout": ["debtor", "tuition_fees_up_to_date"], "school": ["absences", "paid"]}

DROPOUT_ENROL = [
    "marital_status", "application_mode", "application_order", "course", "daytime_evening_attendance",
    "previous_qualification", "previous_qualification_grade", "admission_grade",
    "mothers_qualification", "fathers_qualification", "mothers_occupation", "fathers_occupation",
    "displaced", "scholarship_holder", "age_at_enrollment", "unemployment_rate", "inflation_rate", "gdp",
]
_UNITS = ["credited", "enrolled", "evaluations", "approved", "grade", "without_evaluations"]
SEM1 = [f"curricular_units_1st_sem_{u}" for u in _UNITS]
SEM2 = [f"curricular_units_2nd_sem_{u}" for u in _UNITS]
SCHOOL_BASE = [
    "school", "age", "address", "famsize", "pstatus", "medu", "fedu", "mjob", "fjob", "reason", "guardian",
    "traveltime", "studytime", "failures", "schoolsup", "famsup", "activities", "nursery", "higher",
    "internet", "romantic", "famrel", "freetime", "goout", "dalc", "walc", "health",
]
STAGES = {
    "dropout": {"enrollment": DROPOUT_ENROL, "semester_1": DROPOUT_ENROL + SEM1,
                "semester_2": DROPOUT_ENROL + SEM1 + SEM2},
    "school": {"start": SCHOOL_BASE, "period_1": SCHOOL_BASE + ["g1"], "period_2": SCHOOL_BASE + ["g1", "g2"]},
}
CATEGORICAL = {
    "marital_status", "application_mode", "course", "previous_qualification", "mothers_qualification",
    "fathers_qualification", "mothers_occupation", "fathers_occupation",
    "school", "address", "famsize", "pstatus", "mjob", "fjob", "reason", "guardian",
}
# Fields a student/advisor can influence, with the direction that counts as improvement.
ACTIONABLE = {
    "curricular_units_1st_sem_approved": +1, "curricular_units_1st_sem_grade": +1,
    "curricular_units_2nd_sem_approved": +1, "curricular_units_2nd_sem_grade": +1,
    "scholarship_holder": +1,
    "studytime": +1, "goout": -1, "dalc": -1, "walc": -1, "schoolsup": +1, "g1": +1, "g2": +1,
}


def family(dataset: str) -> str:
    return "dropout" if dataset == "dropout" else "school"


def stage_features(dataset: str, stage: str, columns) -> list:
    return [c for c in STAGES[family(dataset)][stage] if c in columns]


def engineer(X: pd.DataFrame) -> pd.DataFrame:
    """Derived features, built only from columns already present, so they cannot add future information."""
    X = X.copy()
    for n in ("1st", "2nd"):
        p = f"curricular_units_{n}_sem_"
        if p + "approved" in X:
            enrolled = X[p + "enrolled"].replace(0, np.nan)
            X[f"approval_rate_{n}"] = (X[p + "approved"] / enrolled).fillna(0)
            X[f"no_units_{n}"] = (X[p + "enrolled"] == 0).astype(int)
    if "approval_rate_2nd" in X:
        X["approval_rate_change"] = X["approval_rate_2nd"] - X["approval_rate_1st"]
        X["grade_change"] = X["curricular_units_2nd_sem_grade"] - X["curricular_units_1st_sem_grade"]
    if "g2" in X:
        X["grade_change"] = X["g2"] - X["g1"]
    return X


def pretty(name: str) -> str:
    return name.replace("curricular_units_", "").replace("_", " ").replace("1st sem", "sem 1:").replace("2nd sem", "sem 2:")
