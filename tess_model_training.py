# ============================================================
# ASTRA-AI: TESS RANDOM FOREST MODEL TRAINING
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import randint

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedGroupKFold,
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


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# This script must be saved inside:
# D:\ASTRA-AI\07_AI_Model\

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "03_Data_preprocessing"
    / "prepared_tess_dataset.csv"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "07_AI_Model"
    / "saved_models"
)

RESULTS_DIR = PROJECT_ROOT / "09_Results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "astra_tess_random_forest.joblib"

METADATA_PATH = (
    MODEL_DIR
    / "astra_tess_model_metadata.json"
)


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

DISPOSITION = "tfopwg_disp"

ID_COLUMN = "toi"

# Only these dispositions are used in this experiment.
#
# FP = False Positive       -> 0
# CP = Confirmed Planet     -> 1
# KP = Known Planet         -> 1
#
# PC, APC, FA and other categories are excluded.

DISPOSITION_MAPPING = {
    "FP": 0,
    "CP": 1,
    "KP": 1
}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def check_two_classes(values, description):
    """
    Verify that both target classes (0 and 1) are present.
    """

    unique_classes = set(pd.Series(values).dropna().unique())

    if unique_classes != {0, 1}:
        raise ValueError(
            f"\nBoth classes are required in {description}.\n"
            f"Classes found: {sorted(unique_classes)}"
        )


def json_safe(value):
    """
    Convert NumPy values into standard Python values
    so they can be saved in JSON files.
    """

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            str(key): json_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, list):
        return [json_safe(item) for item in value]

    if isinstance(value, tuple):
        return [json_safe(item) for item in value]

    return value


# ============================================================
# 4. START
# ============================================================

print("\n" + "=" * 70)
print("ASTRA-AI: TESS RANDOM FOREST MODEL TRAINING")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)

print("\nDataset path:")
print(DATA_PATH)


# ============================================================
# 5. LOAD DATASET
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "\nPrepared TESS dataset was not found.\n"
        f"Expected location:\n{DATA_PATH}\n\n"
        "Run prepare_tess_dataset.py first."
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully.")

print("Original dataset shape:", df.shape)

print("\nOriginal columns:")
print(df.columns.tolist())


# ============================================================
# 6. VALIDATE REQUIRED SOURCE COLUMNS
# ============================================================

# The disposition column is required because it is the
# authoritative source for constructing the binary target.

required_source_columns = (
    FEATURES
    + [GROUP, ID_COLUMN, DISPOSITION]
)

missing_source_columns = [
    column
    for column in required_source_columns
    if column not in df.columns
]

if missing_source_columns:
    raise ValueError(
        "\nThe prepared TESS dataset is missing required columns:\n"
        f"{missing_source_columns}\n\n"
        "Check the feature names and column mapping in "
        "prepare_tess_dataset.py."
    )


# ============================================================
# 7. CREATE OR VALIDATE TARGET COLUMN
# ============================================================

print("\n" + "=" * 70)
print("TARGET COLUMN VALIDATION")
print("=" * 70)

# Standardise disposition labels to avoid problems caused by
# whitespace or inconsistent letter casing.

disposition_values = (
    df[DISPOSITION]
    .astype("string")
    .str.strip()
    .str.upper()
)

# Convert catalogue dispositions into binary labels.

expected_target = disposition_values.map(
    DISPOSITION_MAPPING
)

if TARGET not in df.columns:

    print(
        "\nThe target column is missing from the CSV."
    )

    print(
        "Creating target from tfopwg_disp..."
    )

else:

    print(
        "\nTarget column already exists."
    )

    # Read the existing target as numeric for validation.

    existing_target = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    # Existing target values must be 0 or 1 when present.

    invalid_target = (
        existing_target.notna()
        & ~existing_target.isin([0, 1])
    )

    if invalid_target.any():

        raise ValueError(
            "\nThe existing target column contains values "
            "other than 0 and 1."
        )

    # Check that existing labels agree with the catalogue
    # disposition mapping.

    mismatch = (
        existing_target.notna()
        & expected_target.notna()
        & existing_target.ne(expected_target)
    )

    if mismatch.any():

        print("\nExamples of conflicting target records:")

        print(
            df.loc[
                mismatch,
                [ID_COLUMN, DISPOSITION, TARGET]
            ].head(10)
        )

        raise ValueError(
            "\nThe existing target column conflicts with "
            "the tfopwg_disp mapping.\n"
            "Correct the preprocessing dataset before training."
        )

# Keep only FP, CP and KP records.
# This excludes PC, APC, FA and missing dispositions.

supported_mask = expected_target.notna()

unsupported_count = int((~supported_mask).sum())

if unsupported_count > 0:

    print(
        f"\nExcluding {unsupported_count} records "
        "with unsupported or missing dispositions."
    )

    print("\nExcluded disposition counts:")

    print(
        disposition_values.loc[~supported_mask]
        .fillna("<missing>")
        .value_counts()
    )

df = df.loc[supported_mask].copy()

# Create the target using the authoritative disposition mapping.

df[TARGET] = (
    expected_target.loc[supported_mask]
    .astype(int)
    .to_numpy()
)

print("\nTarget column created and validated.")

print("\nTarget distribution:")

print(
    df[TARGET]
    .value_counts()
    .sort_index()
)

print("\nTarget mapping:")
print("FP = 0")
print("CP = 1")
print("KP = 1")


# ============================================================
# 8. CLEAN IDENTIFIERS AND FEATURE VALUES
# ============================================================

# Remove records without a usable TOI or TIC identifier.

df = df.dropna(
    subset=[ID_COLUMN, GROUP]
).copy()

# Remove blank identifiers as well.

df[ID_COLUMN] = (
    df[ID_COLUMN]
    .astype("string")
    .str.strip()
)

df[GROUP] = (
    df[GROUP]
    .astype("string")
    .str.strip()
)

valid_identifiers = (
    df[ID_COLUMN].notna()
    & df[ID_COLUMN].ne("")
    & df[GROUP].notna()
    & df[GROUP].ne("")
)

df = df.loc[valid_identifiers].copy()

# Convert all model features to numeric.
# Invalid strings are converted to NaN and handled by imputation.

for column in FEATURES:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Ensure target is integer-valued.

df[TARGET] = df[TARGET].astype(int)

# Reset the index so that row positions remain aligned
# throughout the train/test split and prediction export.

df = df.reset_index(drop=True)

if df.empty:
    raise ValueError(
        "No usable records remain after dataset validation."
    )

check_two_classes(
    df[TARGET],
    "the complete prepared dataset"
)

print("\nValidated dataset shape:", df.shape)

print("\nFinal target distribution:")

print(
    df[TARGET]
    .value_counts()
    .sort_index()
)

print("\nUnique TIC identifiers:", df[GROUP].nunique())

print("\nMissing feature values:")

print(df[FEATURES].isna().sum())


# ============================================================
# 9. DEFINE X, y AND GROUPS
# ============================================================

X = df[FEATURES].copy()

y = df[TARGET].copy()

groups = df[GROUP].copy()

print("\nFeature matrix shape:", X.shape)

print("Target vector shape:", y.shape)

print("Group vector shape:", groups.shape)


# ============================================================
# 10. GROUP-BASED TRAIN/TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("GROUP-BASED TRAIN/TEST SPLITTING")
print("=" * 70)

if groups.nunique() < N_SPLITS:

    raise ValueError(
        f"At least {N_SPLITS} unique TIC identifiers are "
        "required for the selected group split."
    )

outer_splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

outer_splits = list(
    outer_splitter.split(X, y, groups)
)

# Use the first fold as the independent test set.

train_indices, test_indices = outer_splits[0]

X_train = X.iloc[train_indices].copy()

X_test = X.iloc[test_indices].copy()

y_train = y.iloc[train_indices].copy()

y_test = y.iloc[test_indices].copy()

groups_train = groups.iloc[train_indices].copy()

groups_test = groups.iloc[test_indices].copy()

# Verify that both classes exist in both subsets.

check_two_classes(
    y_train,
    "the training dataset"
)

check_two_classes(
    y_test,
    "the independent test dataset"
)

# Verify that no TIC identifier appears in both sets.

train_groups = set(groups_train)

test_groups = set(groups_test)

overlap = train_groups.intersection(test_groups)

if overlap:

    raise ValueError(
        "Group leakage detected: some TIC identifiers "
        "appear in both training and testing data."
    )

print("\nTraining records:", len(X_train))

print("Testing records:", len(X_test))

print("\nTraining target distribution:")

print(y_train.value_counts().sort_index())

print("\nTesting target distribution:")

print(y_test.value_counts().sort_index())

print("\nTraining TIC identifiers:", len(train_groups))

print("Testing TIC identifiers:", len(test_groups))

print("Overlapping TIC identifiers:", len(overlap))


# ============================================================
# 11. BUILD MACHINE LEARNING PIPELINE
# ============================================================

print("\n" + "=" * 70)
print("BUILDING RANDOM FOREST PIPELINE")
print("=" * 70)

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

print(list(pipeline.named_steps.keys()))


# ============================================================
# 12. PREPARE GROUP-BASED CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("PREPARING GROUP CROSS-VALIDATION")
print("=" * 70)

inner_splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Precompute the folds so that we can validate each fold
# before starting hyperparameter tuning.

inner_cv_splits = list(
    inner_splitter.split(
        X_train,
        y_train,
        groups_train
    )
)

for fold_number, (fold_train_idx, fold_valid_idx) in enumerate(
    inner_cv_splits,
    start=1
):

    fold_train_y = y_train.iloc[fold_train_idx]

    fold_valid_y = y_train.iloc[fold_valid_idx]

    check_two_classes(
        fold_train_y,
        f"cross-validation fold {fold_number} training subset"
    )

    check_two_classes(
        fold_valid_y,
        f"cross-validation fold {fold_number} validation subset"
    )

    fold_train_groups = set(
        groups_train.iloc[fold_train_idx]
    )

    fold_valid_groups = set(
        groups_train.iloc[fold_valid_idx]
    )

    if fold_train_groups.intersection(fold_valid_groups):

        raise ValueError(
            f"Group leakage detected in cross-validation "
            f"fold {fold_number}."
        )

print(
    f"\nSuccessfully validated {len(inner_cv_splits)} "
    "group-based cross-validation folds."
)


# ============================================================
# 13. HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 70)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 70)

parameter_distributions = {

    "classifier__n_estimators": [
        300,
        500,
        700
    ],

    "classifier__max_depth": [
        None,
        10,
        20,
        30,
        40
    ],

    "classifier__min_samples_split": randint(
        2,
        11
    ),

    "classifier__min_samples_leaf": randint(
        1,
        5
    ),

    "classifier__max_features": [
        "sqrt",
        0.5,
        0.8,
        1.0
    ],

    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=parameter_distributions,

    n_iter=N_ITER,

    scoring="roc_auc",

    cv=inner_cv_splits,

    refit=True,

    random_state=RANDOM_STATE,

    n_jobs=1,

    verbose=2,

    return_train_score=True,

    error_score="raise"
)

print("\nStarting hyperparameter search...")

search.fit(
    X_train,
    y_train
)

best_model = search.best_estimator_

print("\nBest hyperparameters:")

print(search.best_params_)

print("\nBest mean group CV ROC-AUC:")

print(f"{search.best_score_:.5f}")


# ============================================================
# 14. SAVE CROSS-VALIDATION RESULTS
# ============================================================

cv_results = pd.DataFrame(
    search.cv_results_
)

cv_results = cv_results.sort_values(
    by="rank_test_score"
)

cv_results.to_csv(
    RESULTS_DIR / "tess_random_forest_cv_results.csv",
    index=False
)

print("\nCross-validation results saved.")


# ============================================================
# 15. FINAL INDEPENDENT TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL TESS MODEL EVALUATION")
print("=" * 70)

# Predict class labels.

y_pred = best_model.predict(
    X_test
)

# Predict the model score for the positive class.

y_probability = best_model.predict_proba(
    X_test
)[:, 1]

# Calculate evaluation metrics.

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)

print("\nFinal test metrics:")

print(f"Accuracy:  {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall:    {recall:.4f}")

print(f"F1 Score:  {f1:.4f}")

print(f"ROC-AUC:   {roc_auc:.4f}")


# ============================================================
# 16. CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================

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
# 17. SAVE TEST METRICS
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

    "training_tic_identifiers": int(len(train_groups)),

    "testing_tic_identifiers": int(len(test_groups)),

    "overlapping_tic_identifiers": int(len(overlap)),

    "positive_class_definition": "CP and KP",

    "negative_class_definition": "FP"
}

with open(
    RESULTS_DIR / "tess_random_forest_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )

confusion_matrix_df = pd.DataFrame(
    cm,
    index=[
        "Actual_FP",
        "Actual_Planet"
    ],
    columns=[
        "Predicted_FP",
        "Predicted_Planet"
    ]
)

confusion_matrix_df.to_csv(
    RESULTS_DIR / "tess_random_forest_confusion_matrix.csv"
)

print("\nTest metrics and confusion matrix saved.")


# ============================================================
# 18. SAVE FINAL TEST PREDICTIONS
# ============================================================

test_rows = df.iloc[test_indices].copy()

predictions = pd.DataFrame({

    "toi": test_rows[ID_COLUMN].to_numpy(),

    "tid": test_rows[GROUP].to_numpy(),

    "disposition": test_rows[DISPOSITION].to_numpy(),

    "actual_target": y_test.to_numpy(),

    "predicted_target": y_pred,

    "predicted_planet_score": y_probability
})

predictions.to_csv(
    RESULTS_DIR / "tess_random_forest_final_predictions.csv",
    index=False
)

print("\nFinal test predictions saved.")


# ============================================================
# 19. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 70)

importance_result = permutation_importance(

    estimator=best_model,

    X=X_test,

    y=y_test,

    scoring="roc_auc",

    n_repeats=10,

    random_state=RANDOM_STATE,

    # Avoid nested parallel processing because the
    # Random Forest itself uses all available CPU cores.

    n_jobs=1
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

print(
    importance_df.to_string(
        index=False
    )
)

importance_df.to_csv(
    RESULTS_DIR / "tess_random_forest_permutation_importance.csv",
    index=False
)

print("\nPermutation importance saved.")


# ============================================================
# 20. SAVE TRAINED MODEL
# ============================================================

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\nTrained model saved:")

print(MODEL_PATH)


# ============================================================
# 21. SAVE MODEL METADATA
# ============================================================

metadata = {

    "project": "ASTRA-AI",

    "model_name": "TESS Random Forest Classifier",

    "dataset": "TESS TOI Catalogue",

    "features": FEATURES,

    "target_column": TARGET,

    "target_mapping": DISPOSITION_MAPPING,

    "grouping_column": GROUP,

    "group_split_method": "StratifiedGroupKFold",

    "cross_validation_method": "StratifiedGroupKFold",

    "number_of_splits": N_SPLITS,

    "random_state": RANDOM_STATE,

    "number_of_random_search_iterations": N_ITER,

    "best_parameters": json_safe(
        search.best_params_
    ),

    "best_group_cv_roc_auc": float(
        search.best_score_
    ),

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

print("\nModel metadata saved:")

print(METADATA_PATH)


# ============================================================
# 22. RELOAD AND VERIFY MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL RELOAD VERIFICATION")
print("=" * 70)

loaded_model = joblib.load(
    MODEL_PATH
)

reloaded_predictions = loaded_model.predict(
    X_test
)

assert np.array_equal(
    y_pred,
    reloaded_predictions
), (
    "Reloaded model predictions do not match "
    "the original model predictions."
)

print("\nModel reload verification successful.")

print("Predictions match the original model.")


# ============================================================
# 23. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("ASTRA-AI TESS MODEL TRAINING COMPLETED!")
print("=" * 70)

print("\nSaved model:")
print(MODEL_PATH)

print("\nSaved metadata:")
print(METADATA_PATH)

print("\nResults directory:")
print(RESULTS_DIR)

print("\nFinal test evaluation:")

print(f"Accuracy: {accuracy:.4f}")

print(f"ROC-AUC:  {roc_auc:.4f}")

print("\nNext step:")

print(
    "Evaluate the trained model on the separate "
    "TESS Planet Candidate (PC) dataset."
)