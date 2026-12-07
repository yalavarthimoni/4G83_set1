"""Feature engineering shared by training, serving and predict.py (single source of truth)."""
import json, pandas as pd
from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin

BASE = ["active_chargers", "mean_charging_power", "queued_vehicles", "ambient_temperature",
        "transformer_load", "cooling_efficiency", "solar_contribution", "peak_tariff_period"]
ENGINEERED = {
    "total_power_demand": "active_chargers * mean_charging_power (kW demanded by chargers)",
    "net_power_demand": "total_power_demand - solar_contribution (kW drawn from transformer)",
    "thermal_stress": "ambient_temperature * (100 - cooling_efficiency) / 100",
    "queue_pressure": "queued_vehicles / active_chargers",
    "loaded_thermal_stress": "transformer_load * (100 - cooling_efficiency) / 100",
}
FEATURE_SETS = {
    "base": BASE,
    "base_eng": BASE + list(ENGINEERED),
    "base_power": BASE + ["total_power_demand"],
    "eng_compact": ["total_power_demand", "net_power_demand", "thermal_stress", "queue_pressure",
                    "transformer_load", "peak_tariff_period"],
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["total_power_demand"] = d.active_chargers * d.mean_charging_power
    d["net_power_demand"] = d.total_power_demand - d.solar_contribution
    d["thermal_stress"] = d.ambient_temperature * (100 - d.cooling_efficiency) / 100
    d["queue_pressure"] = d.queued_vehicles / d.active_chargers
    d["loaded_thermal_stress"] = d.transformer_load * (100 - d.cooling_efficiency) / 100
    return d


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless transformer: raw columns -> selected feature set. Lives inside the pipeline,
    so training and inference apply exactly the same code."""
    def __init__(self, feature_set="base_eng"):
        self.feature_set = feature_set
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return add_features(pd.DataFrame(X)[BASE])[FEATURE_SETS[self.feature_set]]


def build_feature_store(split_dir="data/splits", store="feature_store"):
    """Materialise ALL features for every version/split (reusable file, never contains target as input)."""
    Path(store).mkdir(exist_ok=True)
    for f in sorted(Path(split_dir).glob("*.csv")):
        raw = pd.read_csv(f)
        feats = add_features(raw[BASE])
        out = pd.concat([raw[["record_id"]], feats, raw[["curtailment_required"]]], axis=1)
        out.to_csv(f"{store}/features_{f.stem}.csv", index=False)
    json.dump({"base": BASE, "engineered": ENGINEERED, "feature_sets": FEATURE_SETS},
              open(f"{store}/feature_registry.json", "w"), indent=2)
