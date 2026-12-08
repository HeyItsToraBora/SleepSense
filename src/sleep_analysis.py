"""
Tabular analysis of the Kaggle "Sleep Health and Lifestyle" dataset.

Lecture 1 knowledge-discovery steps:
  data cleaning -> integration -> selection -> transformation -> mining -> evaluation -> presentation
"""
import numpy as np
import pandas as pd

CLASSES = ["None", "Insomnia", "Sleep Apnea"]
NUMERIC = ["Age", "Sleep Duration", "Quality of Sleep", "Physical Activity Level",
           "Stress Level", "Heart Rate", "Daily Steps", "Systolic BP", "Diastolic BP"]
BMI_ORDER = ["Normal", "Overweight", "Obese"]
MODEL_FEATURES = ["Age", "Gender_Male", "Sleep Duration", "Quality of Sleep",
                  "Physical Activity Level", "Stress Level", "BMI_Level",
                  "Systolic BP", "Diastolic BP", "Heart Rate", "Daily Steps"]


def load_clean(path):
    df = pd.read_csv(path)
    # 1) cleaning: missing label means "no disorder"
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")
    # 2) inconsistent categories: "Normal Weight" and "Normal" are the same thing
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    # 3) transformation: "126/83" -> two numeric columns
    bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
    df["BMI_Level"] = df["BMI Category"].map({k: i for i, k in enumerate(BMI_ORDER)})
    df["Gender_Male"] = (df["Gender"] == "Male").astype(int)
    df["Has Disorder"] = (df["Sleep Disorder"] != "None").astype(int)
    df["Short Sleeper (<7h)"] = (df["Sleep Duration"] < 7).astype(int)
    df["Hypertension (>=130/80)"] = ((df["Systolic BP"] >= 130) | (df["Diastolic BP"] >= 80)).astype(int)
    df["Age Group"] = pd.cut(df["Age"], [0, 34, 44, 54, 120], labels=["<35", "35-44", "45-54", "55+"])
    df["label"] = df["Sleep Disorder"].map({c: i for i, c in enumerate(CLASSES)})
    return df


def quality_report(raw_path):
    raw = pd.read_csv(raw_path)
    return {
        "rows": int(len(raw)), "columns": int(raw.shape[1]),
        "missing_per_column": {k: int(v) for k, v in raw.isna().sum().items() if v},
        "duplicate_rows_excluding_id": int(raw.drop(columns=["Person ID"]).duplicated().sum()),
        "bmi_categories_raw": raw["BMI Category"].value_counts().to_dict(),
    }


def summary_tables(df):
    out = {}
    out["disorder_counts"] = df["Sleep Disorder"].value_counts().reindex(CLASSES)
    out["by_disorder"] = df.groupby("Sleep Disorder")[NUMERIC].mean().reindex(CLASSES).round(2)
    out["bmi_vs_disorder"] = (pd.crosstab(df["BMI Category"], df["Sleep Disorder"], normalize="index")
                              .reindex(index=BMI_ORDER, columns=CLASSES) * 100).round(1)
    out["occupation"] = (df.groupby("Occupation")
                         .agg(people=("Person ID", "count"),
                              sleep_hours=("Sleep Duration", "mean"),
                              quality=("Quality of Sleep", "mean"),
                              stress=("Stress Level", "mean"),
                              disorder_rate=("Has Disorder", "mean"))
                         .sort_values("disorder_rate", ascending=False).round(2))
    out["correlation"] = df[NUMERIC + ["BMI_Level", "Has Disorder"]].corr().round(2)
    return out


class StandardScaler:
    """z-score scaling written by hand (keeps the app dependency-light)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-9
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}

    @classmethod
    def from_dict(cls, d):
        s = cls()
        s.mean_, s.std_ = np.array(d["mean"]), np.array(d["std"])
        return s
