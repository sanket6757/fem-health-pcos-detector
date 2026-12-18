"""Train a PCOS classifier from the Kaggle "PCOS without infertility" dataset.

Usage:
    python train.py --data data/PCOS_data_without_infertility.xlsx \
                    [--infertility data/PCOS_infertility.csv]

Saves model.joblib and metrics.json. For a research/learning project only,
not a medical device.
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "PCOS (Y/N)"
ID_COLUMNS = ["Sl. No", "Patient File No."]


def load(path, infertility=None):
    if path.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name="Full_new")
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if infertility:
        extra = pd.read_csv(infertility)
        extra.columns = [c.strip() for c in extra.columns]
        new_cols = [c for c in extra.columns if c not in df.columns or c == "Patient File No."]
        df = df.merge(extra[new_cols], on="Patient File No.", how="left")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])
    df = df.apply(pd.to_numeric, errors="coerce")  # some numbers are stored as text
    return df.dropna(subset=[TARGET])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--infertility")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    df = load(args.data, args.infertility)
    X, y = df.drop(columns=[TARGET]), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    candidates = {
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000)),
        "random_forest": GridSearchCV(
            make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(random_state=42)),
            {"randomforestclassifier__n_estimators": [100, 300],
             "randomforestclassifier__max_depth": [None, 6, 10]},
            cv=cv, scoring="roc_auc"),
    }
    results = {}
    for name, model in candidates.items():
        score = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        results[name] = {"cv_auc": round(score, 4)}
        print(f"{name}: cross-validated AUC {score:.3f}")

    best_name = max(results, key=lambda n: results[n]["cv_auc"])
    best = candidates[best_name].fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, best.predict(X_test), output_dict=True)
    print(f"\nBest: {best_name}\n", classification_report(y_test, best.predict(X_test)))
    print("Test AUC:", round(roc_auc_score(y_test, proba), 3))

    joblib.dump({"model": best, "features": list(X.columns),
                 "medians": X.median().to_dict()}, args.out)
    json.dump({"best": best_name, "candidates": results,
               "test_auc": round(roc_auc_score(y_test, proba), 4),
               "test_report": report}, open("metrics.json", "w"), indent=2)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
