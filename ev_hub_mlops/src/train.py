"""Experiments, MLflow tracking, selection on VALIDATION only, registration, locked-test evaluation."""
import json, hashlib, itertools, joblib, mlflow, mlflow.sklearn, numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
from .features import FeatureBuilder
from .data import load, xy

MODEL_NAME = "ev_hub_curtailment_classifier"
SEED = 42


def metrics(y, p):
    return {"macro_f1": f1_score(y, p, average="macro"), "precision_macro": precision_score(y, p, average="macro"),
            "recall_macro": recall_score(y, p, average="macro"), "accuracy": accuracy_score(y, p),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist()}


def pipe(clf, fs):
    return Pipeline([("features", FeatureBuilder(fs)), ("scaler", StandardScaler()), ("clf", clf)])


def candidates():
    return {  # name -> (pipeline or GridSearchCV, feature_set, algorithm)
        "logreg_base": (pipe(LogisticRegression(max_iter=2000), "base"), "base", "LogisticRegression"),
        "logreg_eng": (pipe(LogisticRegression(max_iter=2000), "base_eng"), "base_eng", "LogisticRegression"),
        "logreg_compact": (pipe(LogisticRegression(max_iter=2000), "eng_compact"), "eng_compact", "LogisticRegression"),
        "logreg_base_power": (pipe(LogisticRegression(max_iter=2000), "base_power"), "base_power", "LogisticRegression"),
        "rf_eng": (pipe(RandomForestClassifier(n_estimators=300, random_state=SEED), "base_eng"), "base_eng", "RandomForest"),
        "gb_eng": (pipe(GradientBoostingClassifier(random_state=SEED), "base_eng"), "base_eng", "GradientBoosting"),
        "mlp_eng": (pipe(MLPClassifier((32, 16), max_iter=1500, random_state=SEED), "base_eng"), "base_eng", "MLP"),
        "logreg_eng_tuned": (GridSearchCV(pipe(LogisticRegression(max_iter=5000), "base_eng"),
                             {"clf__C": [0.01, 0.1, 1, 3, 10, 30, 100]}, scoring="f1_macro",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED)), "base_eng", "LogisticRegression (tuned)"),
        "logreg_base_power_tuned": (GridSearchCV(pipe(LogisticRegression(max_iter=5000), "base_power"),
                             {"clf__C": [0.01, 0.1, 1, 3, 10, 30, 100]}, scoring="f1_macro",
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED)), "base_power", "LogisticRegression (tuned)"),
        "gb_eng_tuned": (GridSearchCV(pipe(GradientBoostingClassifier(random_state=SEED), "base_eng"),
                         {"clf__n_estimators": [50, 100, 200], "clf__max_depth": [2, 3], "clf__learning_rate": [0.03, 0.1]},
                         scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=SEED)), "base_eng", "GradientBoosting (tuned)"),
    }


def data_hash(d="data/raw"):
    h = hashlib.md5()
    for f in sorted(Path(d).glob("*.csv")): h.update(f.read_bytes())
    return h.hexdigest()[:12]


def run_experiments(tracking="sqlite:///mlflow.db"):
    mlflow.set_tracking_uri(tracking)
    exp = "ev_hub_overload"
    if mlflow.get_experiment_by_name(exp) is None:
        mlflow.create_experiment(exp, artifact_location=Path("mlartifacts").resolve().as_uri())
    mlflow.set_experiment(exp)
    tr, va = load("train"), load("val")
    Xtr, ytr = xy(tr); Xva, yva = xy(va)
    dh, rows = data_hash(), []
    for name, (est, fs, algo) in candidates().items():
        with mlflow.start_run(run_name=name) as run:
            est.fit(Xtr, ytr)
            best = est.best_estimator_ if isinstance(est, GridSearchCV) else est
            m = metrics(yva, best.predict(Xva))
            params = {"algorithm": algo, "feature_set": fs, "data_versions": "V1(800,seed42)+V2(400,seed43)",
                      "train_rows": len(tr), "split_seed": 21, "data_md5": dh}
            if isinstance(est, GridSearchCV):
                params.update({k: v for k, v in est.best_params_.items()}); params["cv_best_macro_f1"] = round(est.best_score_, 4)
            else:
                params.update({k: v for k, v in best.named_steps["clf"].get_params().items() if k in ("C", "n_estimators", "max_depth", "learning_rate")})
            mlflow.log_params(params)
            mlflow.log_metrics({"val_" + k: v for k, v in m.items() if k != "confusion_matrix"})
            mlflow.log_dict({"confusion_matrix[[TN,FP],[FN,TP]]": m["confusion_matrix"]}, "val_confusion_matrix.json")
            mlflow.sklearn.log_model(best, name="model", serialization_format="cloudpickle")
            rows.append({"run_id": run.info.run_id, "model": name, "algorithm": algo, "feature_set": fs, **m,
                         "params": {k: str(v) for k, v in params.items()}})
            joblib.dump(best, f"models/_cand_{name}.joblib")
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.drop(columns=["params"]).to_csv("reports/validation_comparison.csv", index=False)
    return df


def register_and_freeze(df, tracking="sqlite:///mlflow.db"):
    mlflow.set_tracking_uri(tracking)
    best = df.iloc[0]
    mv = mlflow.register_model(f"runs:/{best.run_id}/model", MODEL_NAME)
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    final = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")      # served model = registry model
    joblib.dump(final, "models/final_pipeline.joblib")                         # frozen artefact
    json.dump({"registered_name": MODEL_NAME, "version": mv.version, "run_id": best.run_id, "model": best.model,
               "selected_on": "validation macro F1"}, open("models/final_model_info.json", "w"), indent=2)
    return best.model


def final_test(best_name):
    """Locked test set: touched once, after selection."""
    final = joblib.load("models/final_pipeline.joblib")
    base = joblib.load("models/_cand_logreg_base.joblib")
    out = {}
    for label, vs in [("V1", ("v1",)), ("V2", ("v2",)), ("Pooled", ("v1", "v2"))]:
        X, y = xy(load("test", vs))
        out[label] = {"final_model(" + best_name + ")": metrics(y, final.predict(X)),
                      "baseline_logreg_base": metrics(y, base.predict(X))}
    json.dump(out, open("reports/test_metrics.json", "w"), indent=2)
    for f in Path("models").glob("_cand_*.joblib"): f.unlink()
    return out
