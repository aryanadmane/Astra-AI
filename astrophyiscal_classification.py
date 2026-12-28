# ============================================================
# ASTRA-AI
# RANDOM FOREST: COMPLETE MODEL VALIDATION
#
# 1. Group-based train/final-test split
# 2. Group-based cross-validation
# 3. Hyperparameter tuning
# 4. Final model evaluation
# 5. Permutation importance
# 6. Save trained model using Joblib
# 7. Verify saved model
# ============================================================


# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import joblib
import json

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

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


# ============================================================
# STEP 2: LOAD DATASET
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR
    / "02_Dataset"
    / "cumulative_2026.12.18_01.33.31.csv"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, comment="#")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# STEP 3: FILTER THE DATASET
# ============================================================

df_clean = df[
    df["koi_disposition"].isin(
        ["CONFIRMED", "FALSE POSITIVE"]
    )
].copy()

print("\nFiltered dataset shape:", df_clean.shape)


# ============================================================
# STEP 4: SELECT ASTROPHYSICAL FEATURES
# ============================================================

astro_features = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad"
]

required_columns = (
    astro_features
    + ["koi_disposition", "kepid"]
)

missing_columns = [
    col for col in required_columns
    if col not in df_clean.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

X = df_clean[astro_features].copy()

y = df_clean["koi_disposition"].map({
    "CONFIRMED": 1,
    "FALSE POSITIVE": 0
})

groups = df_clean["kepid"].copy()


# Remove rows with invalid targets, missing host IDs,
# or no available astrophysical measurements.

valid_rows = (
    y.notna()
    & groups.notna()
    & X.notna().any(axis=1)
)

X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].astype(int).copy()
groups = groups.loc[valid_rows].copy()

print("\nASTROPHYSICAL DATASET")

print("Number of records:", len(X))
print("Number of features:", X.shape[1])

print("\nSelected features:")
print(astro_features)

print("\nClass distribution:")
print(y.value_counts())

print("\nMissing values:")
print(X.isna().sum())


# ============================================================
# STEP 5: RESERVE FINAL TEST SET
# ============================================================

# Keep 20% of host-star groups for final evaluation.
# These records will not be used for cross-validation
# or hyperparameter tuning.

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=2026
)

development_idx, final_test_idx = next(
    gss.split(X, y, groups=groups)
)

X_dev = X.iloc[development_idx].copy()
X_final_test = X.iloc[final_test_idx].copy()

y_dev = y.iloc[development_idx].copy()
y_final_test = y.iloc[final_test_idx].copy()

groups_dev = groups.iloc[development_idx].copy()
groups_final_test = groups.iloc[final_test_idx].copy()


# Verify host-star separation.

overlap = (
    set(groups_dev)
    & set(groups_final_test)
)

if overlap:
    raise ValueError(
        "Host-star overlap detected!"
    )

print("\n" + "=" * 60)
print("FINAL GROUP-BASED SPLIT")
print("=" * 60)

print("Development records:", len(X_dev))
print("Final test records:", len(X_final_test))

print("Development host stars:", groups_dev.nunique())
print("Final test host stars:", groups_final_test.nunique())

print("Host-star overlap:", len(overlap))

print("\nDevelopment class distribution:")
print(y_dev.value_counts())

print("\nFinal test class distribution:")
print(y_final_test.value_counts())


# ============================================================
# STEP 6: CREATE RANDOM FOREST PIPELINE
# ============================================================

# Imputation is inside the pipeline.
# During cross-validation, the median is calculated
# separately using each training fold.

rf_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "classifier",
        RandomForestClassifier(
            random_state=42,
            class_weight="balanced",
            n_jobs=1
        )
    )
])


# ============================================================
# STEP 7: DEFINE HYPERPARAMETER SEARCH SPACE
# ============================================================

param_distributions = {

    "classifier__n_estimators": [
        300, 500, 800
    ],

    "classifier__max_depth": [
        None, 10, 20, 30
    ],

    "classifier__min_samples_split": [
        2, 5, 10
    ],

    "classifier__min_samples_leaf": [
        1, 2, 4, 8
    ],

    "classifier__max_features": [
        "sqrt", 0.5, 1.0
    ],

    "classifier__class_weight": [
        "balanced",
        "balanced_subsample"
    ]
}


# ============================================================
# STEP 8: GROUP-BASED CROSS-VALIDATION
# ============================================================

group_cv = GroupKFold(n_splits=5)

print("\nStarting 5-fold group-based cross-validation...")


# ============================================================
# STEP 9: RANDOMIZED HYPERPARAMETER SEARCH
# ============================================================

random_search = RandomizedSearchCV(

    estimator=rf_pipeline,

    param_distributions=param_distributions,

    n_iter=30,

    scoring={
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
    },

    refit="roc_auc",

    cv=group_cv,

    random_state=42,

    n_jobs=-1,

    verbose=2,

    return_train_score=True
)


# Pass host-star groups to the CV splitter.
# Final test records are not involved in this search.

random_search.fit(
    X_dev,
    y_dev,
    groups=groups_dev
)


# ============================================================
# STEP 10: DISPLAY CROSS-VALIDATION RESULTS
# ============================================================

print("\n" + "=" * 60)
print("CROSS-VALIDATION RESULTS")
print("=" * 60)

print(
    "Best mean CV ROC-AUC:",
    round(random_search.best_score_, 4)
)

print("\nBest hyperparameters:")

for parameter, value in random_search.best_params_.items():
    print(f"{parameter}: {value}")


# Show the best configurations.

cv_results = pd.DataFrame(
    random_search.cv_results_
)

cv_results = cv_results.sort_values(
    by="mean_test_roc_auc",
    ascending=False
)

print("\nTOP 10 HYPERPARAMETER CONFIGURATIONS")

print(
    cv_results[
        [
            "mean_test_roc_auc",
            "std_test_roc_auc",
            "mean_test_accuracy",
            "mean_test_precision",
            "mean_test_recall",
            "mean_test_f1",
            "params"
        ]
    ].head(10).to_string(index=False)
)


# ============================================================
# STEP 11: SELECT BEST MODEL
# ============================================================

# RandomizedSearchCV automatically refits the best
# configuration on the complete development dataset.

best_model = random_search.best_estimator_

print("\nBest Random Forest model selected!")


# ============================================================
# STEP 12: FINAL TEST PREDICTIONS
# ============================================================

# The final test set is used only after tuning is complete.

final_predictions = best_model.predict(
    X_final_test
)

final_probabilities = best_model.predict_proba(
    X_final_test
)[:, 1]


# ============================================================
# STEP 13: FINAL MODEL EVALUATION
# ============================================================

final_accuracy = accuracy_score(
    y_final_test,
    final_predictions
)

final_precision = precision_score(
    y_final_test,
    final_predictions,
    zero_division=0
)

final_recall = recall_score(
    y_final_test,
    final_predictions,
    zero_division=0
)

final_f1 = f1_score(
    y_final_test,
    final_predictions,
    zero_division=0
)

final_roc_auc = roc_auc_score(
    y_final_test,
    final_probabilities
)

final_confusion_matrix = confusion_matrix(
    y_final_test,
    final_predictions,
    labels=[0, 1]
)

print("\n" + "=" * 60)
print("FINAL TEST SET EVALUATION")
print("=" * 60)

print("Accuracy:", round(final_accuracy, 4))
print("Precision:", round(final_precision, 4))
print("Recall:", round(final_recall, 4))
print("F1 Score:", round(final_f1, 4))
print("ROC-AUC:", round(final_roc_auc, 4))

print("\nConfusion Matrix:")
print(final_confusion_matrix)

print("\nClassification Report:")

print(
    classification_report(
        y_final_test,
        final_predictions,
        labels=[0, 1],
        target_names=[
            "FALSE POSITIVE",
            "CONFIRMED"
        ],
        zero_division=0
    )
)


# ============================================================
# STEP 14: SAVE TRAINED ASTRA-AI RANDOM FOREST MODEL
# ============================================================

print("\n" + "=" * 60)
print("SAVING ASTRA-AI RANDOM FOREST MODEL")
print("=" * 60)


# Create model storage directory.

MODEL_DIR = PROJECT_DIR / "07_AI_Model" / "saved_models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 14.1 SAVE COMPLETE TRAINED PIPELINE
# ------------------------------------------------------------

MODEL_PATH = MODEL_DIR / "astra_random_forest.joblib"

joblib.dump(
    best_model,
    MODEL_PATH,
    compress=3
)

print("\nModel saved successfully!")
print("Model path:", MODEL_PATH)


# ------------------------------------------------------------
# 14.2 SAVE MODEL METADATA
# ------------------------------------------------------------

model_metadata = {

    "model_name": "ASTRA-AI Random Forest",

    "algorithm": "RandomForestClassifier",

    "features": astro_features,

    "target_mapping": {
        "FALSE POSITIVE": 0,
        "CONFIRMED": 1
    },

    "best_hyperparameters": random_search.best_params_,

    "cross_validation_roc_auc": float(
        random_search.best_score_
    ),

    "final_test_accuracy": float(
        final_accuracy
    ),

    "final_test_precision": float(
        final_precision
    ),

    "final_test_recall": float(
        final_recall
    ),

    "final_test_f1": float(
        final_f1
    ),

    "final_test_roc_auc": float(
        final_roc_auc
    ),

    "final_test_records": int(
        len(X_final_test)
    ),

    "saved_date": datetime.now().isoformat()

}


METADATA_PATH = MODEL_DIR / "model_metadata.json"

with open(METADATA_PATH, "w", encoding="utf-8") as file:

    json.dump(
        model_metadata,
        file,
        indent=4
    )

print("\nModel metadata saved successfully!")
print("Metadata path:", METADATA_PATH)


# ------------------------------------------------------------
# 14.3 VERIFY SAVED MODEL
# ------------------------------------------------------------

loaded_model = joblib.load(MODEL_PATH)

print("\nSaved model loaded successfully!")

print(
    "Loaded model type:",
    type(loaded_model).__name__
)

print(
    "Pipeline steps:",
    list(loaded_model.named_steps.keys())
)

print("\nExpected input features:")

print(
    list(
        loaded_model.named_steps["imputer"]
        .feature_names_in_
    )
)


# Check whether the saved model produces identical predictions.

loaded_predictions = loaded_model.predict(
    X_final_test
)

if np.array_equal(
    final_predictions,
    loaded_predictions
):

    print("\nMODEL VERIFICATION PASSED!")
    print("Original and loaded model predictions match.")

else:

    raise RuntimeError(
        "Saved model verification failed!"
    )


# ============================================================
# STEP 15: PERMUTATION IMPORTANCE
# ============================================================

print("\nCalculating permutation importance...")

permutation_results = permutation_importance(

    best_model,

    X_final_test,

    y_final_test,

    n_repeats=30,

    random_state=42,

    scoring="roc_auc",

    n_jobs=-1
)


permutation_df = pd.DataFrame({

    "Feature": astro_features,

    "Importance": (
        permutation_results.importances_mean
    ),

    "Standard_Deviation": (
        permutation_results.importances_std
    )
})


permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nPERMUTATION IMPORTANCE RESULTS")

print(
    permutation_df.to_string(index=False)
)


# ============================================================
# STEP 16: PLOT PERMUTATION IMPORTANCE
# ============================================================

plt.figure(figsize=(10, 6))

plt.barh(
    permutation_df["Feature"],
    permutation_df["Importance"],
    xerr=permutation_df["Standard_Deviation"]
)

plt.xlabel("Decrease in ROC-AUC")
plt.ylabel("Astrophysical Features")

plt.title(
    "ASTRA-AI: Final Random Forest Permutation Importance"
)

plt.gca().invert_yaxis()

plt.tight_layout()

# Save graph.

IMPORTANCE_GRAPH_PATH = (
    PROJECT_DIR
    / "09_Results"
    / "random_forest_permutation_importance.png"
)

IMPORTANCE_GRAPH_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    IMPORTANCE_GRAPH_PATH,
    dpi=300,
    bbox_inches="tight"
)

print("\nPermutation importance graph saved:")
print(IMPORTANCE_GRAPH_PATH)

plt.show()


# ============================================================
# STEP 17: SAVE RESULTS
# ============================================================

RESULTS_DIR = PROJECT_DIR / "09_Results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Save cross-validation results.

cv_results.to_csv(
    RESULTS_DIR / "random_forest_cv_results.csv",
    index=False
)


# Save permutation importance.

permutation_df.to_csv(
    RESULTS_DIR / "random_forest_permutation_importance.csv",
    index=False
)


# Save final predictions.

prediction_results = pd.DataFrame({

    "Actual": y_final_test,

    "Predicted": final_predictions,

    "Probability_Confirmed": final_probabilities

}, index=X_final_test.index)

prediction_results.to_csv(
    RESULTS_DIR / "random_forest_final_predictions.csv"
)


# Save final evaluation metrics.

evaluation_results = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],

    "Value": [
        final_accuracy,
        final_precision,
        final_recall,
        final_f1,
        final_roc_auc
    ]

})

evaluation_results.to_csv(
    RESULTS_DIR / "random_forest_final_metrics.csv",
    index=False
)


# ============================================================
# FINAL COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("ASTRA-AI RANDOM FOREST VALIDATION COMPLETED!")
print("=" * 60)

print("\nTrained model:")
print(MODEL_PATH)

print("\nModel metadata:")
print(METADATA_PATH)

print("\nResults directory:")
print(RESULTS_DIR)

print("\nSaved files:")
print("- astra_random_forest.joblib")
print("- model_metadata.json")
print("- random_forest_cv_results.csv")
print("- random_forest_permutation_importance.csv")
print("- random_forest_final_predictions.csv")
print("- random_forest_final_metrics.csv")
print("- random_forest_permutation_importance.png")

print("\nModel verification: PASSED")

print("\nASTRA-AI MODEL SAVED SUCCESSFULLY!")
