"""REST API for integration with a student information system:  uvicorn api:app"""
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from eduwarn import explain, metrics
from eduwarn.data import ROOT

app = FastAPI(title="Student early-warning API")


class Student(BaseModel):
    features: dict[str, float]


@lru_cache
def bundle_for(dataset: str, stage: str):
    known = {p.stem: p for p in (ROOT / "models").glob("*.joblib")}
    path = known.get(f"{dataset}__{stage}")
    if path is None:
        raise HTTPException(404, f"Unknown model. Available: {sorted(known)}")
    return joblib.load(path)


@app.post("/predict/{dataset}/{stage}")
def predict(dataset: str, stage: str, student: Student, explanation: bool = True):
    b = bundle_for(dataset, stage)
    missing = [c for c in b["features"] if c not in student.features]
    extra = [c for c in student.features if c not in b["features"]]
    if missing or extra:  # extra fields are rejected so future or sensitive data cannot slip in
        raise HTTPException(422, {"missing": missing, "not_available_at_this_stage": extra})
    row = pd.DataFrame([student.features])
    p = float(explain.predict(b, row)[0])
    out = {"risk": p, "alert": p >= b["threshold"], "needs_review": len(metrics.conformal_set(p, b["conformal_q"])) != 1,
           "model": b["model_name"]}
    if explanation:
        values = explain.shap_values(b, row).values[0]
        out["top_factors"] = [{"feature": f, "contribution": float(v)} for f, v in
                              sorted(zip(b["features"], values), key=lambda x: -abs(x[1]))[:5]]
    return out
