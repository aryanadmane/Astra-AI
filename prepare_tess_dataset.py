
# ============================================================
# ASTRA-AI: TESS RANDOM FOREST MODEL TRAINING
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedGroupKFold,
    GroupKFold,
    RandomizedSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance

from scipy.stats import randint


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "03_Data_preprocessing"
    / "prepared_tess_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "07_AI_Model" / "saved_models"
RESULTS_DIR = PROJECT_ROOT / "09_Results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "astra_tess_random_forest.joblib"
METADATA_PATH = MODEL_DIR / "astra_tess_model_metadata.json"


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 25

FEATURES = [
    "orbital_period",
    "transit_duration",
    "transit_depth",
    "stellar_temperature",
    "stellar_surface_gravity",
    "stellar_radius",
    "planet_radius",
    "insolation_flux",
    "equilibrium_temperature"
]

TARGET = "target"
GROUP = "tid"


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n" + "=" * 65)
print("ASTRA-AI: TESS RANDOM FOREST MODEL TRAINING")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Prepared TESS dataset not found:\n{DATA_PATH}\n"
        "Run prepare_tess_dataset.py first."
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")
print("Dataset shape:", df.shape)


# ============================================================
# 4. VALIDATE DATASET
# ============================================================

required_columns = FEATURES + [TARGET, GROUP, "toi"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Keep only records with a valid target and group identifier.
df = df.dropna(subset=[TARGET, GROUP]).copy()

# Convert feature columns to numeric.
for col in FEATURES:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Validate target labels.
df[TARGET] = df[TARGET].astype(int)

if not set(df[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if df[TARGET].nunique() != 2:
    raise ValueError("Both target classes must be present.")

print("\nTarget distribution:")
print(df[TARGET].value_counts().sort_index())

print("\nUnique host stars:", df[GROUP].nunique())

print("\nMissing values:")
print(df[FEATURES].isna().sum())


# ============================================================
# 5. DEFINE FEATURES, TARGET AND GROUPS
# ============================================================

X = df[FEATURES].copy()

y = df[TARGET].copy()

groups = df[GROUP].astype(str).copy()

print("\nFeature matrix shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# 6. GROUP-BASED TRAIN/TEST SPLIT
# ============================================================

print("\n" + "=" * 65)
print("GROUP-BASED TRAIN/TEST SPLITTING")
print("=" * 65)

# StratifiedGroupKFold attempts to preserve class proportions
# while ensuring the same TIC identifier cannot occur in
# both training and testing data.

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()
y_test = y.iloc[test_indices].copy()

groups_train = groups.iloc[train_indices].copy()
groups_test = groups.iloc[test_indices].copy()

# Verify that host stars do not overlap.
train_groups = set(groups_train)
test_groups = set(groups_test)

overlap = train_groups.intersection(test_groups)

assert len(overlap) == 0, (
    "Data leakage detected: TIC identifiers overlap!"
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nTraining host stars:", len(train_groups))
print("Testing host stars:", len(test_groups))

print("Overlapping host stars:", len(overlap))


# ============================================================
# 7. BUILD MACHINE LEARNING PIPELINE
# ============================================================

print("\n" + "=" * 65)
print("BUILDING RANDOM FOREST PIPELINE")
print("=" * 65)

# The imputer learns medians from training data during fit.
# It is never fitted on the complete dataset.

pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            add_indicator=True
        )
    ),

    (
        "classifier",
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )
])

print("\nPipeline steps:")
print(pipeline.named_steps.keys())


# ============================================================
# 8. HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 65)

parameter_distributions = {
    "classifier__n_estimators": [300, 500, 700],

    "classifier__max_depth": [
        None, 10, 20, 30, 40
    ],

    "classifier__min_samples_split": randint(2, 11),

    "classifier__min_samples_leaf": randint(1, 5),

    "classifier__max_features": [
        "sqrt", 0.5, 0.8, 1.0
    ],

    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

group_cv = GroupKFold(
    n_splits=N_SPLITS
)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_distributions,
    n_iter=N_ITER,
    scoring="roc_auc",
    cv=group_cv,
    refit=True,
    random_state=RANDOM_STATE,
    n_jobs=1,
    verbose=2,
    return_train_score=True
)

search.fit(
    X_train,
    y_train,
    groups=groups_train
)

best_model = search.best_estimator_

print("\nBest hyperparameters:")
print(search.best_params_)

print("\nBest mean group CV ROC-AUC:")
print(round(search.best_score_, 5))


# ============================================================
# 9. SAVE CROSS-VALIDATION RESULTS
# ============================================================

cv_results = pd.DataFrame(search.cv_results_)

cv_results.to_csv(
    RESULTS_DIR / "tess_random_forest_cv_results.csv",
    index=False
)

print("\nCross-validation results saved.")


# ============================================================
# 10. FINAL INDEPENDENT TEST EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("FINAL TESS MODEL EVALUATION")
print("=" * 65)

y_pred = best_model.predict(X_test)

y_probability = best_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, y_probability
)

print("\nFinal test metrics:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "False Positive",
            "Confirmed/Known Planet"
        ],
        zero_division=0
    )
)


# ============================================================
# 11. SAVE TEST METRICS
# ============================================================

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "best_group_cv_roc_auc": float(search.best_score_),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "training_host_stars": int(len(train_groups)),
    "testing_host_stars": int(len(test_groups)),
    "overlapping_host_stars": int(len(overlap))
}

with open(
    RESULTS_DIR / "tess_random_forest_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

pd.DataFrame(
    cm,
    index=["Actual_FP", "Actual_Planet"],
    columns=["Predicted_FP", "Predicted_Planet"]
).to_csv(
    RESULTS_DIR / "tess_random_forest_confusion_matrix.csv"
)


# ============================================================
# 12. SAVE FINAL TEST PREDICTIONS
# ============================================================

predictions = pd.DataFrame({
    "toi": df.iloc[test_indices]["toi"].values,
    "tid": df.iloc[test_indices]["tid"].values,
    "actual_target": y_test.values,
    "predicted_target": y_pred,
    "predicted_planet_score": y_probability
})

predictions.to_csv(
    RESULTS_DIR / "tess_random_forest_final_predictions.csv",
    index=False
)

print("\nFinal test predictions saved.")


# ============================================================
# 13. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 65)
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 65)

importance_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance_mean": importance_result.importances_mean,
    "importance_std": importance_result.importances_std
})

importance_df = importance_df.sort_values(
    by="importance_mean",
    ascending=False
)

print("\nFeature importance:")
print(importance_df.to_string(index=False))

importance_df.to_csv(
    RESULTS_DIR / "tess_random_forest_permutation_importance.csv",
    index=False
)


# ============================================================
# 14. SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\nTrained model saved:")
print(MODEL_PATH)


# ============================================================
# 15. SAVE MODEL METADATA
# ============================================================

metadata = {
    "project": "ASTRA-AI",
    "model_name": "TESS Random Forest Classifier",
    "dataset": "TESS TOI Catalogue",

    "features": FEATURES,

    "target_column": TARGET,

    "target_mapping": {
        "FP": 0,
        "CP": 1,
        "KP": 1
    },

    "grouping_column": GROUP,

    "split_method": "StratifiedGroupKFold",

    "cross_validation": "GroupKFold",

    "number_of_splits": N_SPLITS,

    "best_parameters": {
        key: (
            value.item()
            if isinstance(value, np.generic)
            else value
        )
        for key, value in search.best_params_.items()
    },

    "best_group_cv_roc_auc": float(search.best_score_),

    "test_metrics": metrics,

    "model_pipeline_steps": list(
        best_model.named_steps.keys()
    )
}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 16. RELOAD AND VERIFY MODEL
# ============================================================

print("\n" + "=" * 65)
print("MODEL RELOAD VERIFICATION")
print("=" * 65)

loaded_model = joblib.load(MODEL_PATH)

reloaded_predictions = loaded_model.predict(X_test)

assert np.array_equal(
    y_pred,
    reloaded_predictions
), "Reloaded model predictions do not match!"

print("Model reload verification successful.")
print("Predictions match original model.")


# ============================================================
# 17. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("ASTRA-AI TESS MODEL TRAINING COMPLETED!")
print("=" * 65)

print("\nSaved model:")
print(MODEL_PATH)

print("\nSaved metadata:")
print(METADATA_PATH)

print("\nResults directory:")
print(RESULTS_DIR)

print("\nModel evaluation:")
print(f"Accuracy: {accuracy:.4f}")
print(f"ROC-AUC:  {roc_auc:.4f}")

print("\nNext step:")
print("Evaluate the model on TESS Planet Candidates (PC).")
