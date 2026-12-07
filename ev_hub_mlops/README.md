# EV Charging Hub – Curtailment Prediction (MLOps)
Run order: `pip install -r requirements.txt` → `python -m src.flow` (data, splits, features, MLflow, registry, test eval)
→ `pytest` → `uvicorn src.api:app --port 8000` → `python predict.py --input in.csv --output out.csv`.
MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Report: `reports/report.pdf`.
Input CSV for predict.py needs the 8 feature columns (record_id optional but recommended).

## Push to GitHub
```
git init && git add . && git commit -m "EV hub MLOps solution"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
Author: Y. MONIKA (231FA04G83)
