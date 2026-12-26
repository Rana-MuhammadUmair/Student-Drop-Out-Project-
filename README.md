# Explainable Student Performance and Dropout Early-Warning System

## Run it
    pip install -r requirements.txt
    python -m eduwarn.train            # about 25 minutes on 2 CPU cores (--quick is faster)
    python -m eduwarn.insights         # rerun after every training: explanations for the dashboard
    streamlit run app.py               # dashboard
    uvicorn api:app                    # REST API, docs at /docs
    pytest -q                          # 19 tests (needs trained models)
    python scripts/make_notebook.py    # rebuild walkthrough.ipynb
    python scripts/make_report.py      # rebuild Project_Report.docx

Trained models are included, so the dashboard works without training. Python 3.13 was used;
if a saved model fails to load with other library versions, run the training command again.

## Layout
| Path | Contents |
|---|---|
| eduwarn/ | data loading, stage features, models, metrics, SHAP and counterfactuals, experiments |
| app.py / api.py | dashboard and REST service |
| results/ | metrics.json, figures, test predictions, sample_cohort.csv for the upload demo |
| data/ | datasets and their sources (read data/SOURCES.md) |
| VIVA_GUIDE.md | demo script and likely questions |

## Before you submit
1. Download the official dropout file (see data/SOURCES.md), retrain, run `python -m eduwarn.insights`, rebuild the report.
2. Add your registration number, course and instructor to the report.
3. Re-read the report's written findings after retraining: tables update themselves, but some sentences are fixed text.
4. Follow your course's rules on declaring AI assistance.
