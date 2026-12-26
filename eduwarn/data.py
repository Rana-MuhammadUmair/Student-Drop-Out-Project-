"""Dataset loading. Column names are normalised; text categories become integer codes."""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _snake(name: str) -> str:
    name = name.replace("\ufeff", "").strip().lower().replace("'", "")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def load_dropout():
    path = DATA / "dropout_official.csv"
    if not path.exists():
        path = DATA / "dropout.csv"
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [_snake(c) for c in df.columns]
    df["outcome"] = df.pop("target").str.strip()
    df["y"] = (df["outcome"] == "Dropout").astype(int)
    return df, {}


def load_school(course: str):
    df = pd.read_csv(DATA / f"student-{course}.csv", sep=";")
    df.columns = [c.lower() for c in df.columns]
    levels = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            cats = sorted(df[col].astype(str).unique())
            levels[col] = cats
            df[col] = df[col].astype(str).map({v: i for i, v in enumerate(cats)})
    df["y"] = (df["g3"] < 10).astype(int)  # fail
    return df, levels


LOADERS = {
    "dropout": load_dropout,
    "school_por": lambda: load_school("por"),
    "school_mat": lambda: load_school("mat"),
}
