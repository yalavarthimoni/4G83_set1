"""Synthetic data generator for the EV charging hub (V1 normal, V2 changed conditions).
Usage: python -m src.generate_data
"""
import numpy as np, pandas as pd
from pathlib import Path

RANGES = {  # name: (low, high)
    "active_chargers": (2, 24), "mean_charging_power": (15, 90), "queued_vehicles": (0, 20),
    "ambient_temperature": (20, 46), "transformer_load": (20, 90), "cooling_efficiency": (45, 100),
    "solar_contribution": (0, 120), "peak_tariff_period": (0, 1),
}
INTEGERS = {"active_chargers", "queued_vehicles"}
KEYS = ["a", "b", "c", "d", "e", "f", "g", "h"]
NAMES = list(RANGES)
# U(lo,hi) bounds of the normalized draws; V2 = heatwave + evening-peak shift
V1_BOUNDS = {k: (0.0, 1.0) for k in NAMES}
V2_BOUNDS = dict(V1_BOUNDS, active_chargers=(0.25, 1.0), queued_vehicles=(0.25, 1.0),
                 ambient_temperature=(0.25, 1.0), cooling_efficiency=(0.0, 0.75))
THRESHOLD, NOISE_SD = 0.53, 0.09


def risk_score(n):
    """n: dict of normalized inputs (a..h)."""
    return (0.18*n["a"] + 0.15*n["b"] + 0.12*n["c"] + 0.09*n["d"] + 0.16*n["e"]
            + 0.10*(1-n["f"]) + 0.08*(1-n["g"]) + 0.05*n["h"] + 0.16*n["a"]*n["b"])


def generate(n_records, seed, version):
    rng = np.random.default_rng(seed)
    data, norm = {}, {}
    for key, name in zip(KEYS, NAMES):
        lo, hi = RANGES[name]
        if name == "peak_tariff_period":
            x = rng.binomial(1, 0.5, n_records).astype(float)       # Bernoulli(0.5)
        else:
            u = rng.uniform(*V2_BOUNDS[name] if version == "V2" else V1_BOUNDS[name], n_records)
            x = lo + u*(hi - lo)
            if name in INTEGERS:
                x = np.round(x)                                      # round counts
        data[name] = x
        norm[key] = (x - lo)/(hi - lo)                               # recompute normalized
    noise = rng.normal(0, NOISE_SD, n_records)                       # independent per record
    y = ((risk_score(norm) + noise) >= THRESHOLD).astype(int)
    df = pd.DataFrame(data)
    for c in INTEGERS: df[c] = df[c].astype(int)
    df["peak_tariff_period"] = df["peak_tariff_period"].astype(int)
    df["curtailment_required"] = y
    df.insert(0, "record_id", [f"{version}-{i+1:04d}" for i in range(n_records)])
    for c in ["mean_charging_power", "ambient_temperature", "transformer_load",
              "cooling_efficiency", "solar_contribution"]:
        df[c] = df[c].round(3)
    return df


def main(out="data/raw"):
    Path(out).mkdir(parents=True, exist_ok=True)
    v1 = generate(800, 42, "V1"); v2 = generate(400, 43, "V2")
    v1.to_csv(f"{out}/ev_hub_v1.csv", index=False); v2.to_csv(f"{out}/ev_hub_v2.csv", index=False)
    print("V1 positive rate", v1.curtailment_required.mean(), "| V2", v2.curtailment_required.mean())


if __name__ == "__main__":
    main()
