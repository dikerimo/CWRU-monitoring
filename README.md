# Machine Condition Monitoring with Bearing Vibration Features

 The project's goal is to classify short bearing-vibration feature windows as either **normal** or **fault-related** using lightweight machine learning models.

The project is intentionally framed as **machine condition monitoring / fault detection**, not full predictive maintenance.

## Project Summary

- Domain: industrial machine condition monitoring
- Dataset: CWRU bearing vibration dataset
- Input: engineered time-domain features from vibration windows
- Task: binary classification (`normal` vs `fault`)
- Candidate models: Logistic Regression, Random Forest, SVM
- Final model: Random Forest

## Dataset

The project uses:

- `CWRU bearing dataset/feature_time_48k_2048_load_1.csv`

This file contains precomputed time-domain features for vibration signal windows and a `fault` label column. The original labels include one normal operating condition and several bearing fault classes with different fault types and severities.

For the current project scope, the labels are simplified to:

- `normal`: `Normal_1`
- `fault`: all remaining classes

## Model Comparison

Three candidate models were compared with lightweight hyperparameter tuning:

- Logistic Regression
- Random Forest
- Support Vector Machine

Results on the current binary dataset:

| Model | CV F1 | Test Accuracy | Test F1 |
|------|------:|------:|------:|
| Random Forest | 1.0000 | 1.0000 | 1.0000 |
| SVM | 0.9994 | 1.0000 | 1.0000 |
| Logistic Regression | 0.9988 | 1.0000 | 1.0000 |

## Interpreting The Results

The engineered feature dataset is very strongly separable, so several simple models perform extremely well on this representation and made pretty much no mistakes. In other words, the differences between normal and faulty windows are very clear and notiecable. Random Forest is a sensible final choice because it combines strong performance with interpretability.


## Final Model Choice

Random Forest was selected as the final model because:

- it achieved the strongest cross-validated performance
- it is a robust baseline for small tabular feature datasets
- it provides feature importance, which helps interpret the model in an industrial monitoring setting

Even though all tested models performed extremely well, Random Forest is the most defensible final choice for this project.


## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the baseline model:

```bash
python src/train_baseline.py
```

Compare candidate models and save the best one:

```bash
python src/train_compare_models.py
```

Generate predictions with the saved model:

```bash
python src/predict_saved_model.py
```

## Inspecting Predictions

The predictions from my run of the model can be inspected in the 01_exploration notebook.

## Limitations

- The current project uses precomputed engineered features rather than implementing raw-signal feature extraction from scratch.
- The evaluation uses a random row-level train/test split.
- Many rows are windows derived from the same underlying source signals, so train and test examples are likely very similar.
- Because of that, the reported performance probably overestimates real-world generalization.
- A stricter group-based split by source file would provide a more realistic estimate.

## Future Improvements

- evaluate with group-based splitting by source file
- extend the project from binary fault detection to fault-type classification
- compare time-domain features with additional frequency-domain features
- build a simple dashboard or demo interface for prediction results