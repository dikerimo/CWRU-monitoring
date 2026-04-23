import pandas as pd

from config import DATA_PATH


FEATURE_COLUMNS = [
    "max",
    "min",
    "mean",
    "sd",
    "rms",
    "skewness",
    "kurtosis",
    "crest",
    "form",
]


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["target"] = (df["fault"] != "Normal_1").astype(int)
    df["target_label"] = df["target"].map({0: "normal", 1: "fault"})
    return df


def get_features_and_target():
    df = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["target"]
    return X, y, df
