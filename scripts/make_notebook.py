"""Build and execute the walkthrough notebook:  python scripts/make_notebook.py"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Explainable early-warning for student performance and dropout\nWalkthrough of data, leakage control, results and explanations. Run `python -m eduwarn.train` first."),
    code("import json, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, shap\nfrom IPython.display import Image, display\nfrom eduwarn import config, explain, metrics\nfrom eduwarn.data import LOADERS, ROOT\ndf, _ = LOADERS['dropout']()\nprint(df.shape, 'missing values:', int(df.isna().sum().sum()))\ndf.head()"),
    md("## 1. Outcome balance\nThe positive class is *Dropout*. *Enrolled* students count as not-dropout in the main analysis; a sensitivity run removes them."),
    code("df.outcome.value_counts()"),
    md("## 2. Exploratory view: dropout rate by group"),
    code("for c in ['scholarship_holder','tuition_fees_up_to_date','debtor','gender']:\n    display(df.groupby(c).y.agg(['count','mean']).round(3))"),
    md("## 3. What is available at each prediction date"),
    code("for stage in config.STAGES['dropout']:\n    print(stage, len(config.stage_features('dropout', stage, df.columns)), 'raw features')\nprint('excluded, unknown timing:', config.TIMING_RISK['dropout'])\nprint('excluded, sensitive:', config.SENSITIVE['dropout'])"),
    md("## 4. Classifier comparison (held-out test set)"),
    code("res = json.loads((ROOT/'results'/'metrics.json').read_text())\nfor name, r in res.items():\n    rows = [{'stage': s['stage'], **{k: m[k] for k in ('model','selected','precision','recall','f1','roc_auc','brier','ece')}} for s in r['stages'] for m in s['models']]\n    print(name); display(pd.DataFrame(rows).round(3))"),
    code("for s in config.STAGES['dropout']:\n    print(s); display(Image(str(ROOT/'results'/'figures'/f'dropout_{s}_curves.png')))"),
    md("## 5. Which factors matter"),
    code("for s in config.STAGES['dropout']:\n    print(s); display(Image(str(ROOT/'results'/'figures'/f'dropout_{s}_shap.png'), width=700))"),
    md("## 6. One student explained"),
    code("b = joblib.load(ROOT/'models'/'dropout__semester_1.joblib')\ncohort = pd.read_csv(ROOT/'results'/'sample_cohort.csv')\np = explain.predict(b, cohort)\nrow = cohort.iloc[[int(np.argmax(p))]]\nsv = explain.shap_values(b, row)\nsv.feature_names = [config.pretty(c) for c in b['features']]\nshap.plots.waterfall(sv[0], max_display=10)"),
    md("## 7. Feature availability, generalisation and fairness"),
    code("display(pd.DataFrame(res['dropout']['ablations']).round(3))\ndisplay(pd.DataFrame(res['dropout']['unseen_courses']).round(3))\nfor g, rows in res['dropout']['fairness']['semester_1'].items():\n    print(g); display(pd.DataFrame(rows).round(3))"),
]
nb = nbf.v4.new_notebook(cells=cells)
NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "walkthrough.ipynb")
print("ok")
