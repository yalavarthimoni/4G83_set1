"""FastAPI service. Run: uvicorn src.api:app --port 8000"""
import joblib, pandas as pd
from fastapi import FastAPI
from .schema import ChargingHubInput
from .features import BASE

app = FastAPI(title="EV Hub Curtailment Predictor")
MODEL = joblib.load("models/final_pipeline.joblib")   # exported from the MLflow registry (champion alias)
LABELS = {1: "Curtailment Required", 0: "Normal Operation"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/predict")
def predict(x: ChargingHubInput):
    df = pd.DataFrame([x.model_dump()])[BASE]
    code = int(MODEL.predict(df)[0])
    return {"prediction": LABELS[code], "prediction_code": code,
            "curtailment_probability": round(float(MODEL.predict_proba(df)[0, 1]), 4)}
