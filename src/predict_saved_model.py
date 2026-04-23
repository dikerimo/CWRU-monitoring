import pandas as pd
from joblib import load

from config import METRICS_DIR, MODELS_DIR
from data_utils import FEATURE_COLUMNS, load_dataset


def main():
    model = load(MODELS_DIR / "best_model.joblib")
    df = load_dataset()

    predictions = model.predict(df[FEATURE_COLUMNS])

    output = df.copy()
    output["predicted_target"] = predictions
    output["predicted_label"] = output["predicted_target"].map({0: "normal", 1: "fault"})
    output["correct"] = output["target"] == output["predicted_target"]

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(METRICS_DIR / "full_dataset_predictions.csv", index=False)

    print("Saved predictions to outputs/metrics/full_dataset_predictions.csv")
    print(output[["fault", "target_label", "predicted_label", "correct"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
