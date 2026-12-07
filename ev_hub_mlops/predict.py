"""Batch inference: python predict.py --input in.csv --output out.csv
Output columns: record_id, prediction (0 = Normal Operation, 1 = Curtailment Required)."""
import argparse, joblib, pandas as pd
from src.features import BASE

p = argparse.ArgumentParser()
p.add_argument("--input", required=True); p.add_argument("--output", required=True)
a = p.parse_args()
df = pd.read_csv(a.input)
missing = [c for c in BASE if c not in df.columns]
if missing: raise SystemExit(f"Missing required columns: {missing}")
model = joblib.load("models/final_pipeline.joblib")
ids = df["record_id"] if "record_id" in df.columns else pd.RangeIndex(len(df))
pd.DataFrame({"record_id": ids, "prediction": model.predict(df[BASE]).astype(int)}).to_csv(a.output, index=False)
print(f"Wrote {len(df)} predictions to {a.output}")
