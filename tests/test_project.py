import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from eduwarn import config, explain, insights, metrics
from eduwarn.data import LOADERS, ROOT

MODELS = sorted((ROOT / "models").glob("*.joblib"))


@pytest.mark.parametrize("dataset", list(LOADERS))
def test_no_leakage_or_sensitive_inputs(dataset):
    df, _ = LOADERS[dataset]()
    fam = config.family(dataset)
    banned = set(config.SENSITIVE[fam]) | set(config.TIMING_RISK[fam]) | {"y", "outcome", "g3"}
    previous = set()
    for stage in config.STAGES[fam]:
        cols = set(config.stage_features(dataset, stage, df.columns))
        assert not cols & banned
        assert previous <= cols
        previous = cols


def test_earliest_stages_have_no_future_grades():
    assert not any("sem" in c for c in config.STAGES["dropout"]["enrollment"])
    assert not any("2nd_sem" in c for c in config.STAGES["dropout"]["semester_1"])
    assert not {"g1", "g2"} & set(config.STAGES["school"]["start"])
    assert "g2" not in config.STAGES["school"]["period_1"]


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_probabilities_and_shap_add_up(path):
    b = joblib.load(path)
    rows = b["reference"].head(2)
    p = explain.predict(b, rows)
    assert ((p >= 0) & (p <= 1)).all()
    sv = explain.shap_values(b, rows)
    assert np.allclose(sv.base_values + sv.values.sum(1), p, atol=1e-6)


def test_counterfactuals_change_only_actionable_fields():
    b = joblib.load(ROOT / "models" / "dropout__semester_2.joblib")
    rows = b["reference"]
    risky = rows[explain.predict(b, rows) >= b["threshold"]].head(5)
    for _, row in risky.iterrows():
        for cf in explain.counterfactuals(b, row.astype(float)):
            assert set(cf["changes"]) <= set(config.ACTIONABLE)
            assert cf["new_risk"] < b["threshold"]


def test_psi_and_conformal():
    x = np.arange(1000)
    assert metrics.psi(x, x) < 1e-9
    assert metrics.psi(x, x + 500) > 0.2
    q = {0: 0.5, 1: 0.5}
    assert metrics.conformal_set(0.9, q) == [1] and metrics.conformal_set(0.1, q) == [0]


def test_api():
    client = TestClient(app)
    b = joblib.load(ROOT / "models" / "dropout__enrollment.joblib")
    student = b["reference"].iloc[0].to_dict()
    ok = client.post("/predict/dropout/enrollment", json={"features": student})
    assert ok.status_code == 200 and 0 <= ok.json()["risk"] <= 1
    leak = client.post("/predict/dropout/enrollment", json={"features": {**student, "curricular_units_1st_sem_grade": 12}})
    assert leak.status_code == 422
    assert client.post("/predict/nope/x", json={"features": {}}).status_code == 404


def test_shap_cache_matches_models():
    for dataset in LOADERS:
        z = np.load(ROOT / "results" / f"insights_{dataset}.npz")
        for stage in insights.stages(dataset):
            assert np.allclose(z[f"base_{stage}"] + z[f"shap_{stage}"].sum(1), z[f"risk_{stage}"], atol=1e-5)


def test_planner_targeting_and_neighbours():
    risk = np.array([0.9, 0.1, 0.5, 0.2])
    plan = insights.intervention_plan(risk, 2, 0.5)
    assert plan["at_capacity"][0] == pytest.approx(0.7) and plan["at_capacity"][0] > plan["at_capacity"][1]
    near, _ = insights.similar_students(np.arange(10.0).reshape(-1, 1), 0, 3)
    assert list(near) == [1, 2, 3]


def test_group_thresholds_and_advisor_pdf():
    table, target = insights.fair_thresholds("dropout", "semester_1", "scholarship_holder")
    assert 0 < target <= 1 and set(table.policy) == {"one threshold", "group thresholds"}
    pdf = insights.advisor_report("t", 0.6, 0.3, [("a", 0.2), ("b", -0.1)], ["goal"])
    assert pdf.startswith(b"%PDF")
