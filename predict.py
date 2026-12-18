"""Predict PCOS likelihood for one patient.

Usage: python predict.py --set "Age (yrs)=28" --set "BMI=27.5" --set "Follicle No. (R)=12" ...
Any feature you leave out is filled with the training median.
"""
import argparse

import joblib
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="model.joblib")
ap.add_argument("--set", action="append", default=[], metavar="FEATURE=VALUE")
args = ap.parse_args()

bundle = joblib.load(args.model)
row = dict(bundle["medians"])
for item in args.set:
    key, _, value = item.partition("=")
    if key not in bundle["features"]:
        raise SystemExit(f"Unknown feature '{key}'. Choose from: {', '.join(bundle['features'])}")
    row[key] = float(value)

p = bundle["model"].predict_proba(pd.DataFrame([row])[bundle["features"]])[0, 1]
print(f"Estimated PCOS probability: {p:.0%}")
print("This is a student ML project, not a medical diagnosis. See a doctor for screening.")
