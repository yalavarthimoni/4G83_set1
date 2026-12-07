import pandas as pd, subprocess, sys
from fastapi.testclient import TestClient
from src.api import app
from src.features import BASE, add_features, FeatureBuilder

client = TestClient(app)
VALID_HIGH = dict(active_chargers=22, mean_charging_power=85, queued_vehicles=18, ambient_temperature=44,
                  transformer_load=85, cooling_efficiency=50, solar_contribution=5, peak_tariff_period=1)
VALID_LOW = dict(active_chargers=4, mean_charging_power=25, queued_vehicles=1, ambient_temperature=24,
                 transformer_load=30, cooling_efficiency=95, solar_contribution=100, peak_tariff_period=0)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_valid_inputs():
    r1, r2 = client.post("/predict", json=VALID_HIGH), client.post("/predict", json=VALID_LOW)
    assert r1.status_code == r2.status_code == 200
    assert r1.json()["prediction"] == "Curtailment Required"
    assert r2.json()["prediction"] == "Normal Operation"


def test_invalid_active_chargers():
    assert client.post("/predict", json=dict(VALID_LOW, active_chargers=30)).status_code == 422
    assert client.post("/predict", json=dict(VALID_LOW, active_chargers=1)).status_code == 422


def test_invalid_cooling_efficiency():
    assert client.post("/predict", json=dict(VALID_LOW, cooling_efficiency=30)).status_code == 422
    assert client.post("/predict", json=dict(VALID_LOW, cooling_efficiency=101)).status_code == 422


def test_feature_store_matches_pipeline_transform():
    store = pd.read_csv("feature_store/features_v1_test.csv")
    raw = pd.read_csv("data/splits/v1_test.csv")
    fb = FeatureBuilder("base_eng").transform(raw)
    pd.testing.assert_frame_equal(fb.reset_index(drop=True), store[fb.columns], check_exact=False)


def test_predict_cli(tmp_path):
    out = tmp_path / "o.csv"
    subprocess.run([sys.executable, "predict.py", "--input", "data/raw/ev_hub_v2.csv", "--output", str(out)], check=True)
    o = pd.read_csv(out)
    assert list(o.columns) == ["record_id", "prediction"] and len(o) == 400 and set(o.prediction) <= {0, 1}
