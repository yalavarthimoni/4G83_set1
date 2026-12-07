import json, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, Preformatted, KeepTogether)
from src.features import ENGINEERED

NAME, REG = "Y. MONIKA", "231FA04G83"
NAVY, BLUE, LIGHT = colors.HexColor("#1f3a5f"), colors.HexColor("#3b7dd8"), colors.HexColor("#eaf1fb")
val = pd.read_csv("reports/validation_comparison.csv"); test = json.load(open("reports/test_metrics.json"))
info = json.load(open("models/final_model_info.json")); api = open("reports/api_demo.txt").read()

# ---------- figures ----------
d = val.sort_values("macro_f1")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(d.model, d.macro_f1, color=["#1f3a5f" if m == info["model"] else "#8fb3e8" for m in d.model])
ax.set_xlim(0.7, 0.86); ax.set_xlabel("Validation macro F1 (dark bar = selected)"); ax.grid(axis="x", alpha=.3)
for i, v in enumerate(d.macro_f1): ax.text(v + .001, i, f"{v:.3f}", va="center", fontsize=7)
plt.tight_layout(); plt.savefig("reports/val_macro_f1.png", dpi=170); plt.close()

fig, ax = plt.subplots(figsize=(10, 7.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 72); ax.axis("off")
def box(x, y, w, h, t, fc, ec, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=8, color="#10233d", fontweight="bold" if bold else "normal", linespacing=1.55)
def arrow(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.5, color="#1f3a5f", shrinkA=0, shrinkB=0))
ax.text(50, 70.5, "System architecture", ha="center", fontsize=13, fontweight="bold", color="#1f3a5f")
ax.text(23, 66.6, "PIPELINE STAGES", ha="center", fontsize=8, color="#666", fontweight="bold")
ax.text(76, 66.6, "ARTIFACTS PRODUCED", ha="center", fontsize=8, color="#666", fontweight="bold")
Y = [51, 35, 19, 3]; H = 12
box(2, Y[0], 42, H, "TASK 1 - DATA GENERATION & SPLIT\ngenerate_data.py, data.py\nV1: 800 rows (seed 42)   V2: 400 rows (seed 43)\n60 / 20 / 20 split (seed 21)", "#fff3d6", "#b8860b", True)
box(2, Y[1], 42, H, "TASK 2 - FEATURE ENGINEERING\nfeatures.py : FeatureBuilder\n5 derived features, same code for\ntraining and inference", "#e3f4e1", "#2e7d32", True)
box(2, Y[2], 42, H, "TASK 3 - MODEL TRAINING & SELECTION\ntrain.py : Pipeline(FeatureBuilder -> StandardScaler\n-> classifier), 10 candidates, 2 tuned\nselect on validation macro F1", "#e8e4f6", "#5b3fa8", True)
box(2, Y[3], 42, H, "FREEZE & LOCKED-TEST EVALUATION\nregistry champion exported to\nmodels/final_pipeline.joblib", "#fde4e4", "#c62828", True)
box(54, Y[0], 44, H, "Raw CSVs  data/raw/ev_hub_v1.csv, ev_hub_v2.csv\nSplits  data/splits/*.csv (train, val, locked test)", "#fffaf0", "#b8860b")
box(54, Y[1], 44, H, "Feature store  feature_store/features_*.csv\nfeature_registry.json (definitions, feature sets)", "#f4fbf3", "#2e7d32")
box(54, Y[2], 44, H, "MLflow tracking (params, data md5, metrics,\nconfusion matrix) + Model Registry\nregistered model, alias: champion", "#f6f4fc", "#5b3fa8")
box(54, Y[3] + 6.8, 21, 5.2, "TASK 4  FastAPI\n/health  /predict", "#fff0f0", "#c62828")
box(77, Y[3] + 6.8, 21, 5.2, "TASK 5  predict.py\n--input / --output CSV", "#fff0f0", "#c62828")
box(54, Y[3], 44, 5.2, "Pytest (valid + invalid inputs) in GitHub Actions", "#fff0f0", "#c62828")
for i in range(3):
    arrow((23, Y[i]), (23, Y[i+1] + H))
for i in range(3):
    arrow((44.4, Y[i] + H/2), (53.6, Y[i] + H/2))
arrow((44.4, Y[3] + H/2), (53.6, Y[3] + H/2))
ax.add_patch(FancyBboxPatch((0.2, 1.0), 99.6, 0.001, fc="none", ec="none"))
ax.add_patch(FancyBboxPatch((2, -3.2), 96, 3.2, boxstyle="round,pad=0.3,rounding_size=1", fc="#1f3a5f", ec="#1f3a5f"))
ax.text(50, -1.6, "Prefect flow (flow.py) automates Tasks 1-3   |   GitHub Actions runs the tests on every push", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
ax.set_ylim(-5, 72)
plt.savefig("reports/architecture.png", dpi=170, bbox_inches="tight"); plt.close()

# ---------- styles ----------
S = getSampleStyleSheet()
B = ParagraphStyle("B", parent=S["BodyText"], fontSize=9.5, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=4)
BL = ParagraphStyle("BL", parent=B, leftIndent=14, bulletIndent=3, spaceAfter=2, alignment=0)
H1 = ParagraphStyle("H1", parent=S["Heading1"], keepWithNext=1, fontSize=14, textColor=NAVY, spaceBefore=12, spaceAfter=5)
H2 = ParagraphStyle("H2", parent=S["Heading2"], keepWithNext=1, fontSize=11, textColor=BLUE, spaceBefore=7, spaceAfter=3)
CODE = ParagraphStyle("C", parent=S["Code"], fontSize=7.2, leading=9, backColor=colors.HexColor("#f5f5f5"), borderPadding=5)
CELL = ParagraphStyle("cell", fontSize=8, leading=10)
CAP = ParagraphStyle("cap", parent=B, fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
def P(t): return Paragraph(t, B)
def bl(items): return [Paragraph(t, BL, bulletText="•") for t in items]
def tbl(rows, w, head=True):
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 and head else str(c), CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[x*cm for x in w], repeatRows=1 if head else 0)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), LIGHT), ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b0bccf")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t
def img(p, w):
    from PIL import Image as I; iw, ih = I.open(p).size; return Image(p, w*cm, w*cm*ih/iw)
def footer(c, doc):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2*cm, 1.2*cm, f"{NAME}  |  Reg. No. {REG}"); c.drawRightString(A4[0]-2*cm, 1.2*cm, f"Page {doc.page}")
    c.drawString(2*cm, A4[1]-1.3*cm, "Set 01: Predicting Overload Risk at a Smart EV Charging Hub - MLOps Report")
    c.setStrokeColor(colors.HexColor("#b0bccf")); c.line(2*cm, 1.6*cm, A4[0]-2*cm, 1.6*cm); c.restoreState()

s = []
# ---------- cover ----------
s += [Spacer(1, 3*cm), Paragraph("MLOps LABORATORY EXAMINATION", ParagraphStyle("t0", fontSize=11, textColor=colors.grey, alignment=TA_CENTER)),
      Spacer(1, .4*cm),
      Paragraph("Set 01: Predicting Overload Risk at a<br/>Smart EV Charging Hub", ParagraphStyle("t1", fontSize=24, leading=30, textColor=NAVY, alignment=TA_CENTER, fontName="Helvetica-Bold")),
      Spacer(1, .6*cm), Paragraph("Dataset versioning, feature store, model development, Prefect automation, CI/CD and FastAPI serving",
      ParagraphStyle("t2", fontSize=11, alignment=TA_CENTER, textColor=BLUE)), Spacer(1, 2*cm),
      tbl([["Name", NAME], ["Register Number", REG], ["Problem", "Binary classification: will the next 30-minute interval need load curtailment?"],
           ["Tools", "Python, scikit-learn, MLflow, Prefect, FastAPI, pytest, GitHub Actions"]], [4.5, 12], head=False),
      Spacer(1, 2*cm)]
s += [Paragraph("Contents", H2)] + bl(["Aim and problem description", "System architecture",
      "Task 1: Dataset creation, versioning and data pipeline", "Task 2: Feature engineering and feature store",
      "Task 3: Model development and performance optimisation", "Task 4: Workflow automation, CI/CD and model serving",
      "Task 5: Performance evaluation and submission", "Code documentation and conclusion"]) + [PageBreak()]

# ---------- aim / description / architecture ----------
s += [Paragraph("1. Aim", H1), P("To predict, for the next 30-minute operating interval, whether the shared transformer at a commercial EV "
      "fast-charging hub will require load curtailment (<b>1 = Curtailment Required</b>, <b>0 = Normal Operation</b>), and to deliver the "
      "solution as a reproducible, automated, tested and deployed MLOps system.")]
s += [Paragraph("2. Problem description", H1),
      P("Several fast chargers share one transformer. High demand, heat that lowers cooling efficiency, and unexpected arrivals can push the "
        "loading beyond the safe limit. Two synthetic datasets represent two operating conditions:"),
      tbl([["Version", "Records", "Seed", "Condition"],
           ["V1", "800", "42", "Normal operation: all inputs U(0,1) on the normalised scale"],
           ["V2", "400", "43", "Heatwave during peak evening demand: active chargers, queue, temperature ~ U(0.25,1); cooling efficiency ~ U(0,0.75)"]],
          [2, 2, 1.5, 11.5]),
      Spacer(1, 4), P("The target is <i>curtailment_required = 1</i> when a weighted risk score plus Gaussian noise N(0, 0.09<super>2</super>) reaches 0.53. "
        "The latent risk score and noise are used only to create the label and are never model inputs.")]
s += [Paragraph("3. System architecture", H1), img("reports/architecture.png", 14.2),
      Paragraph("Figure 1: End-to-end architecture, from data generation to serving", CAP)]
s += [PageBreak()]

# ---------- Task 1 ----------
s += [Paragraph("Task 1: Dataset creation, versioning and data pipeline", H1), Paragraph("Procedure", H2)] + bl([
 "Sample the eight normalised inputs a-h from U(0,1); binary <i>peak_tariff_period</i> from Bernoulli(0.5).",
 "Map each input to its physical range, round <i>active_chargers</i> and <i>queued_vehicles</i> to integers, then recompute the normalised values.",
 "Compute the risk score from the normalised values, add independent N(0, 0.09<super>2</super>) noise per record, and label 1 if the total is at least 0.53.",
 "For V2, replace the draws for a, c, d with U(0.25,1) and f with U(0,0.75); the other inputs are unchanged.",
 "Split each version 60/20/20 (stratified, seed 21) into train, validation and locked test files.",
 "Fit preprocessing (StandardScaler) on training data only, inside a scikit-learn Pipeline."])
s += [Paragraph("Input specification (exact CSV column names)", H2), tbl([["Column", "Range", "Type"],
 ["active_chargers", "2 - 24", "integer"], ["mean_charging_power", "15 - 90 kW", "float"], ["queued_vehicles", "0 - 20", "integer"],
 ["ambient_temperature", "20 - 46 C", "float"], ["transformer_load", "20 - 90 %", "float"], ["cooling_efficiency", "45 - 100 %", "float"],
 ["solar_contribution", "0 - 120 kW", "float"], ["peak_tariff_period", "0 or 1", "binary"],
 ["curtailment_required (target) / record_id (identifier only)", "0 or 1 / not a model input", "binary / string"]], [7, 5.5, 4])]
s += [Paragraph("Data versioning and split sizes", H2), tbl([["Version", "File", "Train", "Validation", "Test"],
 ["V1", "data/raw/ev_hub_v1.csv", "480", "160", "160"], ["V2", "data/raw/ev_hub_v2.csv", "240", "80", "80"]], [2.5, 6.5, 2.5, 2.5, 2.5]),
 Spacer(1, 3), P("The generation script and both raw CSVs are retained. Every MLflow run records an MD5 hash of the raw data and the data versions used, "
 "so each experiment can be traced to the exact data.")]

# ---------- Task 2 ----------
s += [PageBreak(), Paragraph("Task 2: Feature engineering and feature store", H1),
      P("Five derived features describe physical stress on the transformer. None uses the target, the noise, or the full risk equation.")]
s += [tbl([["Derived feature", "Definition"]] + [[k, v] for k, v in ENGINEERED.items()], [4.5, 12])]
s += [Paragraph("Feature combinations compared", H2), tbl([["Feature set", "Contents"],
 ["base", "The 8 raw inputs"], ["base_eng", "8 raw inputs + 5 derived features"],
 ["base_power", "8 raw inputs + total_power_demand"], ["eng_compact", "6 selected derived/raw features"]], [3.5, 13])]
s += [Paragraph("Feature store and reuse", H2)] + bl([
 "<b>Reusable file:</b> <i>feature_store/features_{version}_{split}.csv</i> holds every raw and derived feature per split; <i>feature_registry.json</i> documents definitions and feature sets.",
 "<b>Identical training and inference transformation:</b> the <i>FeatureBuilder</i> class in src/features.py is the only place features are computed. It is the first step of the saved Pipeline, so training, the API and predict.py run the same code.",
 "<b>Verified:</b> a pytest test confirms FeatureBuilder output equals the stored feature file."])

# ---------- Task 3 ----------
s += [PageBreak(), Paragraph("Task 3: Model development and performance optimisation", H1), Paragraph("Method", H2)] + bl([
 "Algorithms: Logistic Regression (baseline), Random Forest, Gradient Boosting, MLP.",
 "Tuning: GridSearchCV with 5-fold CV on training data (macro F1) for Logistic Regression (C) and Gradient Boosting (trees, depth, learning rate).",
 "Tracking: every run logged to MLflow with parameters, data version/hash, validation metrics and confusion matrix.",
 "Selection: highest <b>validation macro F1</b>; the winner is registered in the MLflow Model Registry with alias <i>champion</i>."])
rows = [["Model", "Features", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion matrix"]]
for _, r in val.iterrows():
    rows.append([("<b>%s</b>" % r.model) if r.model == info["model"] else r.model, r.feature_set, f"{r.macro_f1:.4f}",
                 f"{r.precision_macro:.4f}", f"{r.recall_macro:.4f}", f"{r.accuracy:.4f}", r.confusion_matrix])
s += [Paragraph("Validation comparison (V1+V2 pooled, 240 records; confusion matrix = [[TN, FP], [FN, TP]])", H2),
      tbl(rows, [4.3, 2.2, 1.7, 1.7, 1.6, 1.7, 3.6]), Spacer(1, 6), img("reports/val_macro_f1.png", 12.5),
      Paragraph("Figure 2: Validation macro F1 of all candidates", CAP),
      P(f"<b>Selected model:</b> {info['model']}, registered as {info['registered_name']} (version {info['version']}). "
        "The top logistic-regression variants differ by less than 0.002 macro F1, which is within sampling noise on 240 records.")]
rows = [["Test set", "Model", "Macro F1", "Precision", "Recall", "Accuracy", "Confusion matrix"]]
for k, v in test.items():
    for m, r in v.items():
        rows.append([k, "Final (%s)" % info["model"] if m.startswith("final") else "Baseline Logistic Regression", f"{r['macro_f1']:.4f}",
                     f"{r['precision_macro']:.4f}", f"{r['recall_macro']:.4f}", f"{r['accuracy']:.4f}", r["confusion_matrix"]])
s += [Paragraph("Locked test results (evaluated once, after selection)", H2), tbl(rows, [1.8, 5.2, 1.7, 1.7, 1.6, 1.7, 3.2]), Spacer(1, 4),
      P("<b>Interpretation:</b> pooled test macro F1 is about 0.79. The label noise (sd 0.09 on a risk score close to the 0.53 threshold) limits every model, "
        "so roughly 0.80 accuracy is near the achievable ceiling. The baseline scores marginally higher on the small test set; the final model was nevertheless "
        "kept because selection was made on validation data only, as required. V2 is slightly harder because its records concentrate near the decision boundary.")]

# ---------- Task 4 ----------
s += [PageBreak(), Paragraph("Task 4: Workflow automation, CI/CD and model serving", H1),
      Paragraph("4.1 Prefect workflow", H2),
      P("<i>python -m src.flow</i> runs six tasks in order: generate data, split, build feature store, train and track, register and freeze, evaluate on the locked test set. "
        "The flow finished in state <b>Completed</b>."),
      Paragraph("4.2 GitHub Actions CI", H2),
      P("The workflow <i>.github/workflows/ci.yml</i> installs requirements and runs pytest on every push and pull request. Tests (6 passed):"),
      tbl([["Test", "Type", "Expected"],
           ["test_health", "valid", "status ok"], ["test_valid_inputs", "valid", "two requests return 200 with the right labels"],
           ["test_invalid_active_chargers (1 and 30)", "invalid", "HTTP 422"], ["test_invalid_cooling_efficiency (30 and 101)", "invalid", "HTTP 422"],
           ["test_feature_store_matches_pipeline_transform", "consistency", "feature store equals pipeline output"],
           ["test_predict_cli", "batch", "output has record_id, prediction; 400 rows"]], [8, 2.5, 6]),
      Paragraph("4.3 FastAPI serving", H2),
      P("The champion model from the MLflow registry is exported to <i>models/final_pipeline.joblib</i> and served by <i>src/api.py</i>. "
        "Endpoints: <b>GET /health</b> and <b>POST /predict</b>, which returns <i>Curtailment Required</i> or <i>Normal Operation</i>. Input ranges are enforced by pydantic "
        "(active_chargers 2-24, cooling_efficiency 45-100, and all other ranges); invalid requests return HTTP 422. Requests below were sent with curl (no Swagger UI)."),
      Preformatted("\n".join(l for ln in api.split("\n") for l in (__import__("textwrap").wrap(ln, 94, subsequent_indent="    ") or [""])), CODE)]

# ---------- Task 5 ----------
s += [PageBreak(), Paragraph("Task 5: Performance evaluation and submission", H1), Paragraph("Repository contents", H2),
      tbl([["Requirement", "Location in repository"],
           ["Generation code and both raw CSVs", "src/generate_data.py, data/raw/"],
           ["Feature store", "feature_store/"], ["Training code", "src/train.py, src/data.py, src/features.py"],
           ["MLflow evidence", "mlflow.db, mlartifacts/, reports/validation_comparison.csv"],
           ["Fitted preprocessing + model pipeline (frozen)", "models/final_pipeline.joblib, models/final_model_info.json"],
           ["API and tests", "src/api.py, src/schema.py, tests/test_api.py, .github/workflows/ci.yml"],
           ["Workflow automation", "src/flow.py"], ["Batch prediction", "predict.py"], ["Report", "reports/report.pdf"]], [7, 9.5]),
      Paragraph("predict.py usage", H2),
      Preformatted("python predict.py --input new_records.csv --output predictions.csv\n"
                   "# input : record_id + the 8 feature columns\n# output: record_id, prediction  (0 = Normal Operation, 1 = Curtailment Required)", CODE),
      P("The final model was frozen after registration and is not modified afterwards, so the examiner can run predict.py on independently generated unseen records.")]
s += [Paragraph("Code documentation", H1), tbl([["File", "Purpose"],
 ["src/generate_data.py", "Generates V1 (seed 42) and V2 (seed 43) following the specified ranges, shifts and risk equation"],
 ["src/data.py", "Stratified 60/20/20 split (seed 21) per version; loaders; record_id never used as input"],
 ["src/features.py", "add_features, FeatureBuilder transformer, feature-store writer"],
 ["src/train.py", "Candidates, tuning, MLflow logging, registry, model freezing, locked-test evaluation"],
 ["src/flow.py", "Prefect flow for the whole pipeline"], ["src/schema.py, src/api.py", "Input validation and FastAPI endpoints"],
 ["predict.py", "Command-line batch inference"], ["tests/test_api.py", "Valid-input and invalid-input tests plus consistency tests"]], [4.5, 12]),
 Paragraph("Conclusion", H1),
 P("A complete MLOps solution was built: versioned synthetic data, a reusable feature store, a tracked comparison of ten models, a registered and frozen pipeline, "
   "a Prefect workflow, CI tests with valid and invalid input checks, and a validated REST API. The achievable accuracy of about 0.80 is bounded by the label noise in the simulation.")]

def glue(items):
    out, i = [], 0
    while i < len(items):
        it = items[i]
        if isinstance(it, Paragraph) and it.style.name in ("H1", "H2") and i + 1 < len(items) and isinstance(items[i+1], KeepTogether):
            out.append(KeepTogether([it, items[i+1]])); i += 2
        else:
            out.append(it); i += 1
    return out
SimpleDocTemplate("reports/report.pdf", pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2.2*cm,
                  title="Set 01 EV Hub MLOps Report", author=NAME).build(s, onFirstPage=footer, onLaterPages=footer)
