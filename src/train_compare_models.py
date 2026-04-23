import json

import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import METRICS_DIR, MODELS_DIR, RANDOM_STATE
from data_utils import get_features_and_target


def build_model_configs():
    return {
        "logistic_regression": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__C": [0.1, 1.0, 10.0],
            },
        },
        "random_forest": {
            "pipeline": Pipeline(
                [
                    (
                        "model",
                        RandomForestClassifier(random_state=RANDOM_STATE),
                    )
                ]
            ),
            "params": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 5, 10],
            },
        },
        "svm": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", SVC(random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__C": [0.1, 1.0, 10.0],
                "model__kernel": ["linear", "rbf"],
            },
        },
    }


def main():
    X, y, df = get_features_and_target()

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_configs = build_model_configs()

    results = []
    best_model_name = None
    best_search = None
    best_test_f1 = -1.0
    best_cv_f1 = -1.0

    for model_name, config in model_configs.items():
        search = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["params"],
            scoring="f1",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        predictions = search.predict(X_test)

        result = {
            "model": model_name,
            "best_params": search.best_params_,
            "cv_best_f1": round(search.best_score_, 4),
            "test_accuracy": round(accuracy_score(y_test, predictions), 4),
            "test_f1": round(f1_score(y_test, predictions), 4),
        }
        results.append(result)

        if (
            result["test_f1"] > best_test_f1
            or (
                result["test_f1"] == best_test_f1
                and result["cv_best_f1"] > best_cv_f1
            )
        ):
            best_test_f1 = result["test_f1"]
            best_cv_f1 = result["cv_best_f1"]
            best_model_name = model_name
            best_search = search

    results_df = pd.DataFrame(results).sort_values(
        by=["test_f1", "cv_best_f1"],
        ascending=False,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    final_predictions = best_search.predict(X_test)
    final_report = classification_report(
        y_test,
        final_predictions,
        target_names=["normal", "fault"],
        output_dict=True,
    )

    with open(METRICS_DIR / "best_model_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "best_params": best_search.best_params_,
                "classification_report": final_report,
            },
            f,
            indent=2,
        )

    predictions_df = df_test.copy()
    predictions_df["predicted_target"] = final_predictions
    predictions_df["predicted_label"] = predictions_df["predicted_target"].map(
        {0: "normal", 1: "fault"}
    )
    predictions_df["correct"] = (
        predictions_df["target"] == predictions_df["predicted_target"]
    )
    predictions_df.to_csv(METRICS_DIR / "best_model_test_predictions.csv", index=False)

    dump(best_search.best_estimator_, MODELS_DIR / "best_model.joblib")

    print("Model comparison:")
    print(results_df.to_string(index=False))
    print("\nSelected model:")
    print(best_model_name)
    print(best_search.best_params_)
    print("\nClassification report for selected model:")
    print(classification_report(y_test, final_predictions, target_names=["normal", "fault"]))


if __name__ == "__main__":
    main()
