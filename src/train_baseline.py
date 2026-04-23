import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import FIGURES_DIR, METRICS_DIR
from data_utils import FEATURE_COLUMNS, get_features_and_target


def main():
    X, y, df = get_features_and_target()

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        df,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    report = classification_report(
        y_test,
        predictions,
        target_names=["normal", "fault"],
        output_dict=True,
    )
    confusion = confusion_matrix(y_test, predictions)

    print("Classification report:")
    print(classification_report(y_test, predictions, target_names=["normal", "fault"]))
    print("Confusion matrix:")
    print(confusion)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_DIR / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    predictions_df = df_test.copy()
    predictions_df["predicted_target"] = predictions
    predictions_df["predicted_label"] = predictions_df["predicted_target"].map(
        {0: "normal", 1: "fault"}
    )
    predictions_df["correct"] = (
        predictions_df["target"] == predictions_df["predicted_target"]
    )
    predictions_df.to_csv(METRICS_DIR / "baseline_test_predictions.csv", index=False)

    feature_importance = (
        pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
        .sort_values(ascending=False)
    )
    feature_importance.to_csv(METRICS_DIR / "feature_importance.csv", header=["importance"])

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["normal", "fault"],
        yticklabels=["normal", "fault"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.barplot(x=feature_importance.values, y=feature_importance.index)
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
