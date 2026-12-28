# ============================================================
# ASTRA-AI: TESS PLANET CANDIDATE SCORING
# ============================================================

import json
import joblib
import numpy as np
import pandas as pd
import csv

from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "02_Dataset"
    / r"D:\ASTRA-AI\02_Dataset\TOI_2026.12.19_09.50.28.csv")

MODEL_PATH = (
    PROJECT_ROOT
    / "07_AI_Model"
    / "saved_models"
    / "astra_tess_random_forest.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "07_AI_Model"
    / "saved_models"
    / "astra_tess_model_metadata.json"
)

RESULTS_DIR = PROJECT_ROOT / "09_Results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = (
    RESULTS_DIR
    / "tess_planet_candidate_scores.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR
    / "tess_planet_candidate_scoring_summary.json"
)


# ============================================================
# 2. FEATURE MAPPING
# ============================================================

FEATURE_MAPPING = {

    "pl_orbper": "orbital_period",

    "pl_trandurh": "transit_duration",

    "pl_trandep": "transit_depth",

    "st_teff": "stellar_temperature",

    "st_logg": "stellar_surface_gravity",

    "st_rad": "stellar_radius",

    "pl_rade": "planet_radius",

    "pl_insol": "insolation_flux",

    "pl_eqt": "equilibrium_temperature"
}

FEATURES = list(FEATURE_MAPPING.values())

DISPOSITION_COLUMN = "tfopwg_disp"

POSITIVE_DISPOSITIONS = ["PC"]

RANDOM_STATE = 42


# ============================================================
# 3. START
# ============================================================

print("\n" + "=" * 70)
print("ASTRA-AI: TESS PLANET CANDIDATE SCORING")
print("=" * 70)

print("\nProject root:")
print(PROJECT_ROOT)


# ============================================================
# 4. CHECK FILES
# ============================================================

if not DATA_PATH.exists():

    raise FileNotFoundError(
        f"TESS catalogue not found:\n{DATA_PATH}"
    )

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Trained TESS model not found:\n{MODEL_PATH}"
    )

if not METADATA_PATH.exists():

    raise FileNotFoundError(
        f"Model metadata not found:\n{METADATA_PATH}"
    )


# ============================================================
# 5. LOAD MODEL AND METADATA
# ============================================================

print("\nLoading trained TESS model...")

model = joblib.load(MODEL_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    metadata = json.load(file)

saved_features = metadata.get("features")

if saved_features != FEATURES:

    raise ValueError(
        "\nFeature mismatch between the saved model metadata "
        "and the candidate-scoring script.\n"
        f"Model features: {saved_features}\n"
        f"Scoring features: {FEATURES}"
    )

print("Model loaded successfully.")

print("\nModel features verified.")

# ============================================================
# 6. LOAD ORIGINAL TESS CATALOGUE
# ============================================================

print("\nLoading original TESS catalogue...")

# Required column names that identify the actual CSV header.

expected_header_columns = {
    "toi",
    "tid",
    "tfopwg_disp",
    "pl_orbper"
}

# Automatically locate the actual header row.

header_row = None

with open(
    DATA_PATH,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.reader(file)

    for line_number, row in enumerate(reader):

        # Standardise column names for comparison.

        columns = {
            column.strip().lower()
            for column in row
        }

        # Check whether this row contains the expected columns.

        if expected_header_columns.issubset(columns):

            header_row = line_number

            break


# Stop if the actual header cannot be found.

if header_row is None:

    raise ValueError(
        "\nCould not locate the actual TESS CSV header.\n"
        "Expected columns include:\n"
        f"{expected_header_columns}\n"
        "Inspect the original CSV file."
    )


print("\nActual CSV header found.")

print("Header row (zero-based):", header_row)

print("Header line number:", header_row + 1)


# Read the CSV starting from the detected header.

df = pd.read_csv(
    DATA_PATH,
    skiprows=header_row,
    encoding="utf-8-sig",
    low_memory=False
)


# Clean column names.

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
)


# Verify the dataset.

print("\nOriginal catalogue loaded successfully.")

print("Dataset shape:", df.shape)

print("\nColumn names:")

print(df.columns.tolist())


# Confirm that the required columns exist.

required_check = [
    "toi",
    "tid",
    "tfopwg_disp",
    "pl_orbper",
    "pl_trandurh",
    "pl_trandep",
    "st_teff",
    "st_logg",
    "st_rad",
    "pl_rade",
    "pl_insol",
    "pl_eqt"
]

missing = [
    column
    for column in required_check
    if column not in df.columns
]

if missing:

    raise ValueError(
        "\nRequired columns are missing after loading:\n"
        f"{missing}"
    )

print("\nAll required TESS columns verified.")

# ============================================================
# 7. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = (
    list(FEATURE_MAPPING.keys())
    + ["toi", "tid", DISPOSITION_COLUMN]
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "\nMissing required TESS catalogue columns:\n"
        f"{missing_columns}"
    )


# ============================================================
# 8. SELECT PLANET CANDIDATES
# ============================================================

print("\nSelecting PC records...")

dispositions = (
    df[DISPOSITION_COLUMN]
    .astype("string")
    .str.strip()
    .str.upper()
)

candidate_mask = dispositions.eq("PC")

candidate_df = df.loc[
    candidate_mask
].copy()

candidate_df["tfopwg_disp"] = (
    dispositions.loc[candidate_mask]
    .to_numpy()
)

if candidate_df.empty:

    raise ValueError(
        "No records with disposition PC were found."
    )

print(
    "\nNumber of PC records:",
    len(candidate_df)
)

print(
    "Unique candidate TIC identifiers:",
    candidate_df["tid"].nunique()
)


# ============================================================
# 9. PREPARE CANDIDATE FEATURES
# ============================================================

print("\nPreparing candidate features...")

X_candidates = candidate_df[
    list(FEATURE_MAPPING.keys())
].copy()

X_candidates = X_candidates.rename(
    columns=FEATURE_MAPPING
)

# Convert each feature to numeric.

for feature in FEATURES:

    X_candidates[feature] = pd.to_numeric(
        X_candidates[feature],
        errors="coerce"
    )

# Match the physical-value cleaning approach used during
# TESS preprocessing: non-positive measurements are treated
# as missing for these positive-valued features.

for feature in FEATURES:

    invalid_values = (
        X_candidates[feature] <= 0
    )

    X_candidates.loc[
        invalid_values,
        feature
    ] = np.nan

print("\nCandidate feature matrix shape:")

print(X_candidates.shape)

print("\nMissing values in candidate features:")

print(X_candidates.isna().sum())

# Count missing features for each candidate.

missing_feature_count = (
    X_candidates.isna().sum(axis=1)
)


# ============================================================
# 10. GENERATE MODEL SCORES
# ============================================================

print("\n" + "=" * 70)
print("GENERATING CANDIDATE SCORES")
print("=" * 70)

# Identify the model's positive class explicitly.

classifier_classes = (
    model.named_steps["classifier"].classes_
)

positive_class_positions = np.where(
    classifier_classes == 1
)[0]

if len(positive_class_positions) != 1:

    raise ValueError(
        "The saved model does not contain exactly one "
        "positive class labelled 1."
    )

positive_class_index = int(
    positive_class_positions[0]
)

# Calculate scores and model-predicted classes.

probability_matrix = model.predict_proba(
    X_candidates
)

candidate_scores = probability_matrix[
    :,
    positive_class_index
]

candidate_predictions = model.predict(
    X_candidates
)

print("\nCandidate scoring completed.")

print("Candidates scored:", len(candidate_scores))


# ============================================================
# 11. BUILD RESULTS DATAFRAME
# ============================================================

results = pd.DataFrame({

    "toi": candidate_df["toi"].to_numpy(),

    "tid": candidate_df["tid"].to_numpy(),

    "disposition": candidate_df[DISPOSITION_COLUMN].to_numpy(),

    "model_score_cp_kp_like": candidate_scores,

    "model_predicted_class": candidate_predictions,

    "missing_feature_count": missing_feature_count.to_numpy()
})

# Add the nine input features for traceability.

for feature in FEATURES:

    results[feature] = (
        X_candidates[feature].to_numpy()
    )


# ============================================================
# 12. RANK CANDIDATES
# ============================================================

results = results.sort_values(
    by="model_score_cp_kp_like",
    ascending=False
).reset_index(drop=True)

results.insert(
    0,
    "candidate_rank",
    np.arange(1, len(results) + 1)
)


# ============================================================
# 13. SAVE CANDIDATE SCORES
# ============================================================

results.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nCandidate results saved:")

print(OUTPUT_PATH)


# ============================================================
# 14. DISPLAY TOP CANDIDATES
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 TESS PLANET CANDIDATES")
print("=" * 70)

display_columns = [

    "candidate_rank",

    "toi",

    "tid",

    "model_score_cp_kp_like",

    "model_predicted_class",

    "missing_feature_count"
]

print(
    results[display_columns]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 15. SUMMARY
# ============================================================

summary = {

    "project": "ASTRA-AI",

    "dataset": "TESS TOI Catalogue",

    "input_file": str(DATA_PATH),

    "model_file": str(MODEL_PATH),

    "candidate_disposition": "PC",

    "total_candidates_scored": int(len(results)),

    "unique_tic_identifiers": int(
        candidate_df["tid"].nunique()
    ),

    "model_predicted_class_1": int(
        (results["model_predicted_class"] == 1).sum()
    ),

    "model_predicted_class_0": int(
        (results["model_predicted_class"] == 0).sum()
    ),

    "mean_model_score": float(
        results["model_score_cp_kp_like"].mean()
    ),

    "median_model_score": float(
        results["model_score_cp_kp_like"].median()
    ),

    "highest_model_score": float(
        results["model_score_cp_kp_like"].max()
    ),

    "lowest_model_score": float(
        results["model_score_cp_kp_like"].min()
    )
}

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\nCandidate summary saved:")

print(SUMMARY_PATH)


# ============================================================
# 16. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("TESS PLANET CANDIDATE SCORING COMPLETED!")
print("=" * 70)

print("\nTotal candidates scored:", len(results))

print("\nHighest-ranked candidate:")

print(
    results.iloc[0][
        [
            "toi",
            "tid",
            "model_score_cp_kp_like"
        ]
    ]
)

print("\nOutput file:")

print(OUTPUT_PATH)

print("\nNext step:")

print(
    "Retrieve and analyse the light curves of "
    "the highest-ranked TESS candidates."
)