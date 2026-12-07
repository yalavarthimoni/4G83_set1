"""Splitting (60/20/20, seed 21, stratified) per version; loaders."""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from .features import BASE
TARGET = "curtailment_required"


def split_all(raw="data/raw", out="data/splits", seed=21):
    Path(out).mkdir(parents=True, exist_ok=True)
    for v in ["v1", "v2"]:
        df = pd.read_csv(f"{raw}/ev_hub_{v}.csv")
        rest, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
        train, val = train_test_split(rest, test_size=0.25, random_state=seed, stratify=rest[TARGET])
        for n, d in [("train", train), ("val", val), ("test", test)]:
            d.to_csv(f"{out}/{v}_{n}.csv", index=False)


def load(split, versions=("v1", "v2"), d="data/splits"):
    return pd.concat([pd.read_csv(f"{d}/{v}_{split}.csv").assign(version=v) for v in versions],
                     ignore_index=True)


def xy(df):  # record_id and version are never model inputs
    return df[BASE], df[TARGET]
