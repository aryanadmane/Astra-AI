
"""
======================================================================
ASTRA-AI: MULTI-TARGET DEMONSTRATION
======================================================================

Targets:
    1. K01804.01 - Kepler confirmed planet
    2. K05058.01 - Kepler false positive
    3. TOI 4649.01 - TESS planet candidate

Models:
    Kepler Random Forest
    TESS Random Forest

Outputs:
    09_Results/multi_target_demo/
        multi_target_demo_predictions.csv
        multi_target_demo_report.json
        multi_target_demo_report.md
        multi_target_demo_evidence_inventory.csv

Important:
    Random Forest positive-class scores are model outputs.
    They are not calibrated planet probabilities.

    The pilot CNN is inspected but not used for independent
    classification because its evaluation dataset is very small.
======================================================================
"""

from pathlib import Path
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd
import joblib


# ====================================================================
# 1. PROJECT CONFIGURATION
# ====================================================================

ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "02_Dataset"

MODEL_DIR = (
    ROOT
    / "07_AI_Model"
    / "saved_models"
)

CNN_DIR = (
    ROOT
    / "06_Lightcurve_AI"
)

RESULTS_DIR = (
    ROOT
    / "09_Results"
    / "multi_target_demo"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# Catalogue files

KEPLER_CATALOGUE = (
    DATASET_DIR
    / "cumulative_2026.12.18_01.33.31.csv"
)

TESS_CATALOGUE = (
    DATASET_DIR
    / "TOI_2026.12.19_09.50.28.csv"
)


# Saved models

KEPLER_MODEL_FILE = (
    MODEL_DIR
    / "astra_random_forest.joblib"
)

TESS_MODEL_FILE = (
    MODEL_DIR
    / "astra_tess_random_forest.joblib"
)


# Metadata

KEPLER_METADATA_FILE = (
    MODEL_DIR
    / "model_metadata.json"
)

TESS_METADATA_FILE = (
    MODEL_DIR
    / "astra_tess_model_metadata.json"
)


# Targets

KEPLER_TARGETS = [
    {
        "name": "K01804.01",
        "kepoi_name": "K01804.01",
        "expected_disposition": "CONFIRMED",
        "role": "Positive control"
    },
    {
        "name": "K05058.01",
        "kepoi_name": "K05058.01",
        "expected_disposition": "FALSE POSITIVE",
        "role": "Negative control"
    }
]

TESS_TARGET = {
    "name": "TOI 4649.01",
    "toi": 4649.01,
    "tic_id": 404713783,
    "expected_disposition": "PC",
    "role": "Planet candidate"
}


# Model feature mappings

TESS_FEATURE_MAPPING = {
    "orbital_period": "pl_orbper",
    "transit_duration": "pl_trandurh",
    "transit_depth": "pl_trandep",
    "stellar_temperature": "st_teff",
    "stellar_surface_gravity": "st_logg",
    "stellar_radius": "st_rad",
    "planet_radius": "pl_rade",
    "insolation_flux": "pl_insol",
    "equilibrium_temperature": "pl_eqt"
}


# ====================================================================
# 2. HELPER FUNCTIONS
# ====================================================================

def print_header(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75, flush=True)


def load_json(path):

    if not path.exists():
        warnings.warn(
            f"Metadata file not found: {path}"
        )
        return {}

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def require_files(file_paths):

    missing = [
        str(path)
        for path in file_paths
        if not path.exists()
    ]

    if missing:

        raise FileNotFoundError(
            "Required files are missing:\n"
            + "\n".join(missing)
        )


def get_unique_kepler_record(
    catalogue,
    target_name
):

    names = (
        catalogue["kepoi_name"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    matched = catalogue[
        names == target_name.upper()
    ]

    if len(matched) != 1:

        raise ValueError(
            f"Expected exactly one Kepler record for "
            f"{target_name}; found {len(matched)}."
        )

    return matched.iloc[0]


def get_unique_tess_record(
    catalogue,
    toi_number
):

    toi_values = pd.to_numeric(
        catalogue["toi"],
        errors="coerce"
    )

    matched = catalogue[
        np.isclose(
            toi_values,
            toi_number,
            atol=0.00001,
            equal_nan=False
        )
    ]

    if len(matched) != 1:

        raise ValueError(
            f"Expected exactly one TESS record for "
            f"TOI {toi_number}; found {len(matched)}."
        )

    return matched.iloc[0]


def positive_class_score(
    model,
    features
):

    """
    Return the predicted class and positive-class score.

    Class 1 is the positive class for both saved models.
    """

    if not hasattr(model, "classes_"):

        raise AttributeError(
            "Model does not expose classes_."
        )

    classes = list(model.classes_)

    if 1 not in classes:

        raise ValueError(
            f"Positive class 1 not found. Model classes: {classes}"
        )

    if not hasattr(model, "predict_proba"):

        raise AttributeError(
            "Model does not support predict_proba()."
        )

    prediction = int(
        model.predict(features)[0]
    )

    probabilities = model.predict_proba(
        features
    )[0]

    positive_index = classes.index(1)

    score = float(
        probabilities[positive_index]
    )

    return prediction, score


def prepare_model_input(
    model,
    record,
    feature_mapping
):

    """
    Construct a DataFrame using the model's exact expected
    feature names and feature order.
    """

    if not hasattr(model, "feature_names_in_"):

        raise AttributeError(
            "Saved model does not expose feature_names_in_."
        )

    model_features = [
        str(name)
        for name in model.feature_names_in_
    ]

    values = {}

    for model_feature in model_features:

        if model_feature not in feature_mapping:

            raise ValueError(
                f"No source-column mapping defined for "
                f"model feature: {model_feature}"
            )

        source_column = feature_mapping[
            model_feature
        ]

        if source_column not in record.index:

            raise ValueError(
                f"Catalogue column not found: {source_column}"
            )

        value = pd.to_numeric(
            pd.Series([record[source_column]]),
            errors="coerce"
        ).iloc[0]

        values[model_feature] = value

    input_frame = pd.DataFrame(
        [values],
        columns=model_features
    )

    missing_count = int(
        input_frame.isna().sum().sum()
    )

    return input_frame, missing_count


# ====================================================================
# 3. INSPECT CNN PILOT STATUS
# ====================================================================

def inspect_cnn_pilot():

    print_header("CNN PILOT MODEL INSPECTION")

    model_file = (
        CNN_DIR
        / "results"
        / "models"
        / "astra_kepler_cnn.keras"
    )

    split_file = (
        CNN_DIR
        / "results"
        / "kepler_cnn_data_split.csv"
    )

    evaluation_file = (
        CNN_DIR
        / "results"
        / "kepler_cnn_evaluation.json"
    )

    info = {
        "model_exists": model_file.exists(),
        "split_file_exists": split_file.exists(),
        "evaluation_file_exists": evaluation_file.exists(),
        "test_accuracy": None,
        "target_split_membership": {},
        "cnn_used_for_final_demo": False,
        "reason": (
            "Pilot CNN evaluation is too small for a reliable "
            "independent classification claim."
        )
    }

    print("CNN model exists:", info["model_exists"])
    print("Split file exists:", info["split_file_exists"])
    print("Evaluation file exists:", info["evaluation_file_exists"])

    if evaluation_file.exists():

        try:

            evaluation = load_json(
                evaluation_file
            )

            info["test_accuracy"] = evaluation.get(
                "accuracy"
            )

            if info["test_accuracy"] is None:
                info["test_accuracy"] = evaluation.get(
                    "test_accuracy"
                )

            print(
                "CNN pilot test accuracy:",
                info["test_accuracy"]
            )

        except Exception as exc:

            print(
                "Could not read CNN evaluation:",
                repr(exc)
            )

    if split_file.exists():

        try:

            split_df = pd.read_csv(
                split_file
            )

            print(
                "CNN split columns:",
                split_df.columns.tolist()
            )

            normalized_columns = {
                str(column).strip().lower(): column
                for column in split_df.columns
            }

            id_column = None

            for candidate in [
                "koi_name",
                "kepoi_name",
                "target_name",
                "object_id"
            ]:

                if candidate in normalized_columns:

                    id_column = normalized_columns[
                        candidate
                    ]

                    break

            split_column = None

            for column in split_df.columns:

                name = str(column).lower()

                if any(
                    term in name
                    for term in [
                        "split",
                        "subset",
                        "partition"
                    ]
                ):

                    split_column = column
                    break

            if id_column is not None:

                for target in KEPLER_TARGETS:

                    matches = split_df[
                        split_df[id_column]
                        .astype(str)
                        .str.strip()
                        .str.upper()
                        == target["kepoi_name"].upper()
                    ]

                    if len(matches) == 0:

                        info["target_split_membership"][
                            target["name"]
                        ] = "NOT_FOUND_IN_SPLIT_FILE"

                    elif split_column is not None:

                        info["target_split_membership"][
                            target["name"]
                        ] = str(
                            matches.iloc[0][split_column]
                        )

                    else:

                        info["target_split_membership"][
                            target["name"]
                        ] = "PRESENT_SPLIT_COLUMN_NOT_IDENTIFIED"

            else:

                print(
                    "Could not identify target ID column "
                    "in CNN split file."
                )

        except Exception as exc:

            print(
                "CNN split inspection failed:",
                repr(exc)
            )

    print(
        "CNN predictions will not be used as independent "
        "evidence in this demonstration."
    )

    return info


# ====================================================================
# 4. LOAD CATALOGUES AND MODELS
# ====================================================================

print_header("ASTRA-AI MULTI-TARGET DEMONSTRATION")

print("Project root:", ROOT)
print("Results directory:", RESULTS_DIR)

require_files([
    KEPLER_CATALOGUE,
    TESS_CATALOGUE,
    KEPLER_MODEL_FILE,
    TESS_MODEL_FILE,
])

print_header("LOADING CATALOGUES")

kepler_catalogue = pd.read_csv(
    KEPLER_CATALOGUE,
    skiprows=53,
    low_memory=False
)

tess_catalogue = pd.read_csv(
    TESS_CATALOGUE,
    comment="#",
    low_memory=False
)

print(
    "Kepler catalogue:",
    kepler_catalogue.shape
)

print(
    "TESS catalogue:",
    tess_catalogue.shape
)

print_header("LOADING RANDOM FOREST MODELS")

kepler_model = joblib.load(
    KEPLER_MODEL_FILE
)

tess_model = joblib.load(
    TESS_MODEL_FILE
)

print(
    "Kepler model:",
    type(kepler_model).__name__
)

print(
    "TESS model:",
    type(tess_model).__name__
)

kepler_metadata = load_json(
    KEPLER_METADATA_FILE
)

tess_metadata = load_json(
    TESS_METADATA_FILE
)


# ====================================================================
# 5. CHECK MODEL FEATURE COMPATIBILITY
# ====================================================================

print_header("CHECKING MODEL FEATURES")

kepler_features = [
    str(value)
    for value in kepler_model.feature_names_in_
]

tess_features = [
    str(value)
    for value in tess_model.feature_names_in_
]

print("Kepler expected features:")
print(kepler_features)

print("\nTESS expected features:")
print(tess_features)

if len(kepler_features) != 8:
    raise ValueError(
        f"Expected 8 Kepler features; found {len(kepler_features)}"
    )

if len(tess_features) != 9:
    raise ValueError(
        f"Expected 9 TESS features; found {len(tess_features)}"
    )

# Check that every feature has a valid mapping.
for feature in tess_features:

    if feature not in TESS_FEATURE_MAPPING:

        raise ValueError(
            f"Missing TESS feature mapping: {feature}"
        )


# ====================================================================
# 6. KEPLER TARGET PREDICTIONS
# ====================================================================

print_header("KEPLER TARGET ANALYSIS")

prediction_rows = []

for target in KEPLER_TARGETS:

    target_name = target["name"]

    print("\nTarget:", target_name)
    print("Role:", target["role"])

    record = get_unique_kepler_record(
        kepler_catalogue,
        target["kepoi_name"]
    )

    actual_disposition = str(
        record["koi_disposition"]
    ).strip().upper()

    expected_disposition = (
        target["expected_disposition"]
    )

    if actual_disposition != expected_disposition:

        raise ValueError(
            f"Disposition mismatch for {target_name}. "
            f"Expected {expected_disposition}; "
            f"catalogue reports {actual_disposition}."
        )

    feature_mapping = {
        feature: feature
        for feature in kepler_features
    }

    X, missing_features = prepare_model_input(
        kepler_model,
        record,
        feature_mapping
    )

    prediction, score = positive_class_score(
        kepler_model,
        X
    )

    predicted_label = (
        "CONFIRMED_CLASS"
        if prediction == 1
        else "FALSE_POSITIVE_CLASS"
    )

    expected_binary = (
        1
        if actual_disposition == "CONFIRMED"
        else 0
    )

    comparison = (
        "MATCH"
        if prediction == expected_binary
        else "MISMATCH"
    )

    result = {
        "target": target_name,
        "mission": "Kepler",
        "catalogue_identifier": str(
            record["kepid"]
        ),
        "role": target["role"],
        "reference_disposition": actual_disposition,
        "model_name": "Kepler Random Forest",
        "predicted_class": predicted_label,
        "predicted_numeric_class": prediction,
        "positive_class_score": score,
        "positive_class_definition": "CONFIRMED",
        "reference_comparison": comparison,
        "missing_input_features": missing_features,
        "feature_count": len(kepler_features),
        "cnn_status": (
            "PILOT_MODEL_NOT_USED_AS_INDEPENDENT_EVIDENCE"
        ),
        "notes": (
            "Catalogue-based classification. "
            "This is not independent physical confirmation."
        )
    }

    prediction_rows.append(result)

    print("Reference disposition:", actual_disposition)
    print("Predicted class:", predicted_label)
    print(
        "Positive-class model score:",
        f"{score:.6f}"
    )
    print("Reference comparison:", comparison)
    print("Missing features:", missing_features)


# ====================================================================
# 7. TESS TARGET PREDICTION
# ====================================================================

print_header("TESS TARGET ANALYSIS")

tess_record = get_unique_tess_record(
    tess_catalogue,
    TESS_TARGET["toi"]
)

actual_tess_disposition = str(
    tess_record["tfopwg_disp"]
).strip().upper()

if actual_tess_disposition != TESS_TARGET[
    "expected_disposition"
]:

    raise ValueError(
        "TESS disposition mismatch. "
        f"Expected {TESS_TARGET['expected_disposition']}; "
        f"found {actual_tess_disposition}."
    )

actual_tic = int(
    pd.to_numeric(
        tess_record["tid"],
        errors="raise"
    )
)

if actual_tic != TESS_TARGET["tic_id"]:

    raise ValueError(
        f"TIC mismatch: expected {TESS_TARGET['tic_id']}, "
        f"found {actual_tic}."
    )

X_tess, tess_missing_features = prepare_model_input(
    tess_model,
    tess_record,
    TESS_FEATURE_MAPPING
)

tess_prediction, tess_score = positive_class_score(
    tess_model,
    X_tess
)

tess_predicted_label = (
    "CP_KP_LIKE"
    if tess_prediction == 1
    else "FALSE_POSITIVE_LIKE"
)

tess_result = {
    "target": TESS_TARGET["name"],
    "mission": "TESS",
    "catalogue_identifier": str(actual_tic),
    "role": TESS_TARGET["role"],
    "reference_disposition": actual_tess_disposition,
    "model_name": "TESS Random Forest",
    "predicted_class": tess_predicted_label,
    "predicted_numeric_class": tess_prediction,
    "positive_class_score": tess_score,
    "positive_class_definition": "CP_OR_KP",
    "reference_comparison": (
        "NOT_A_BINARY_GROUND_TRUTH: PC WAS EXCLUDED FROM TRAINING"
    ),
    "missing_input_features": tess_missing_features,
    "feature_count": len(tess_features),
    "cnn_status": (
        "NO_VALIDATED_TESS_CNN_AVAILABLE"
    ),
    "notes": (
        "The model was trained using confirmed/known planets "
        "versus false positives. The PC disposition is a "
        "candidate classification, not a confirmed label."
    )
}

prediction_rows.append(
    tess_result
)

print("TOI:", TESS_TARGET["toi"])
print("TIC:", actual_tic)
print("Reference disposition:", actual_tess_disposition)
print("Predicted class:", tess_predicted_label)
print(
    "Positive-class model score:",
    f"{tess_score:.6f}"
)
print("Missing features:", tess_missing_features)


# ====================================================================
# 8. INSPECT CNN PILOT
# ====================================================================

cnn_info = inspect_cnn_pilot()

for result in prediction_rows:

    if result["mission"] == "Kepler":

        result["cnn_split_membership"] = (
            cnn_info["target_split_membership"].get(
                result["target"],
                "NOT_VERIFIED"
            )
        )


# ====================================================================
# 9. INVENTORY EXISTING SCIENTIFIC EVIDENCE
# ====================================================================

print_header("TOI 4649.01 SCIENTIFIC EVIDENCE INVENTORY")

evidence_files = [
    {
        "name": "Original combined SPOC light curve",
        "path": (
            ROOT
            / "05_Lightcurve_Analysis"
            / "transit_verification"
            / "combined_spoc_lightcurve.csv"
        )
    },
    {
        "name": "Detrended combined light curve",
        "path": (
            ROOT
            / "09_Results"
            / "module_tests"
            / "detrending"
            / "combined_spoc_detrended.csv"
        )
    },
    {
        "name": "Transit midpoint fitting results",
        "path": (
            ROOT
            / "05_Lightcurve_Analysis"
            / "transit_verification"
            / "midpoint_fitting"
            / "transit_midpoint_fit_results.csv"
        )
    },
    {
        "name": "Reusable transit measurement module results",
        "path": (
            ROOT
            / "09_Results"
            / "module_tests"
            / "transit_measurement"
            / "transit_measurement_module_results.csv"
        )
    },
    {
        "name": "Injection-recovery summary",
        "path": (
            ROOT
            / "09_Results"
            / "injection_recovery"
            / "injection_recovery_summary.csv"
        )
    },
    {
        "name": "Injection-recovery plot",
        "path": (
            ROOT
            / "09_Results"
            / "injection_recovery"
            / "injection_recovery_plot.png"
        )
    },
    {
        "name": "TOI candidate scoring results",
        "path": (
            ROOT
            / "09_Results"
            / "tess_planet_candidate_scores.csv"
        )
    }
]

evidence_rows = []

for item in evidence_files:

    exists = item["path"].exists()

    evidence_rows.append({
        "evidence_name": item["name"],
        "file_path": str(item["path"]),
        "available": exists
    })

    print(
        item["name"],
        ":", "AVAILABLE" if exists else "NOT FOUND"
    )

evidence_df = pd.DataFrame(
    evidence_rows
)

evidence_file = (
    RESULTS_DIR
    / "multi_target_demo_evidence_inventory.csv"
)

evidence_df.to_csv(
    evidence_file,
    index=False
)


# ====================================================================
# 10. MODEL PERFORMANCE CONTEXT
# ====================================================================

print_header("EXISTING MODEL PERFORMANCE")

kepler_metrics = {
    "cross_validation_roc_auc": (
        kepler_metadata.get("cross_validation_roc_auc")
    ),
    "test_accuracy": (
        kepler_metadata.get("final_test_accuracy")
    ),
    "test_precision": (
        kepler_metadata.get("final_test_precision")
    ),
    "test_recall": (
        kepler_metadata.get("final_test_recall")
    ),
    "test_f1": (
        kepler_metadata.get("final_test_f1")
    ),
    "test_roc_auc": (
        kepler_metadata.get("final_test_roc_auc")
    ),
    "test_records": (
        kepler_metadata.get("final_test_records")
    )
}

tess_test_metrics = tess_metadata.get(
    "test_metrics",
    {}
)

tess_metrics = {
    "cross_validation_roc_auc": (
        tess_metadata.get("best_group_cv_roc_auc")
    ),
    "test_accuracy": (
        tess_test_metrics.get("accuracy")
    ),
    "test_precision": (
        tess_test_metrics.get("precision")
    ),
    "test_recall": (
        tess_test_metrics.get("recall")
    ),
    "test_f1": (
        tess_test_metrics.get("f1_score")
    ),
    "test_roc_auc": (
        tess_test_metrics.get("roc_auc")
    ),
    "test_records": (
        tess_test_metrics.get("testing_records")
    )
}

print("Kepler metrics:")
print(json.dumps(kepler_metrics, indent=2))

print("\nTESS metrics:")
print(json.dumps(tess_metrics, indent=2))


# ====================================================================
# 11. SAVE PREDICTION RESULTS
# ====================================================================

print_header("SAVING MULTI-TARGET RESULTS")

predictions_df = pd.DataFrame(
    prediction_rows
)

predictions_file = (
    RESULTS_DIR
    / "multi_target_demo_predictions.csv"
)

predictions_df.to_csv(
    predictions_file,
    index=False
)

print("Saved predictions:", predictions_file)


# ====================================================================
# 12. CREATE JSON REPORT
# ====================================================================

report = {
    "project": "ASTRA-AI",
    "demonstration": "Three-target multi-mission demonstration",
    "created": datetime.now().isoformat(timespec="seconds"),
    "project_root": str(ROOT),

    "targets": prediction_rows,

    "model_evaluation_context": {
        "kepler_random_forest": kepler_metrics,
        "tess_random_forest": tess_metrics
    },

    "cnn_pilot": cnn_info,

    "scientific_evidence_files": evidence_rows,

    "methodological_notes": [
        "Kepler targets were evaluated using the Kepler Random Forest.",
        "TOI 4649.01 was evaluated using the TESS Random Forest.",
        "The TESS model's positive class represents CP/KP-like "
        "catalogue records, not confirmed status for a PC target.",
        "Random Forest positive-class scores are not calibrated "
        "planet probabilities.",
        "The pilot CNN was not used as independent evidence.",
        "Catalogue predictions and scientific vetting are separate "
        "evidence streams.",
        "The TESS evidence inventory records file availability; "
        "it does not independently rerun the scientific tests.",
        "ASTRA-AI provides candidate assessment and does not "
        "independently confirm planets."
    ]
}

json_file = (
    RESULTS_DIR
    / "multi_target_demo_report.json"
)

with open(
    json_file,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4,
        allow_nan=False
    )


# ====================================================================
# 13. CREATE MARKDOWN REPORT
# ====================================================================

markdown_lines = []

markdown_lines.append(
    "# ASTRA-AI: Multi-Target Demonstration"
)

markdown_lines.append("")

markdown_lines.append(
    f"**Generated:** {report['created']}"
)

markdown_lines.append("")

markdown_lines.append(
    "## 1. Demonstration targets"
)

markdown_lines.append("")

markdown_lines.append(
    "| Target | Mission | Reference disposition | "
    "Model prediction | Positive-class score | Comparison |"
)

markdown_lines.append(
    "|---|---|---|---|---:|---|"
)

for row in prediction_rows:

    markdown_lines.append(
        f"| {row['target']} "
        f"| {row['mission']} "
        f"| {row['reference_disposition']} "
        f"| {row['predicted_class']} "
        f"| {row['positive_class_score']:.6f} "
        f"| {row['reference_comparison']} |"
    )

markdown_lines.append("")

markdown_lines.append(
    "## 2. Model performance context"
)

markdown_lines.append("")

markdown_lines.append(
    "### Kepler Random Forest"
)

markdown_lines.append("")

for key, value in kepler_metrics.items():

    markdown_lines.append(
        f"- {key}: {value}"
    )

markdown_lines.append("")

markdown_lines.append(
    "### TESS Random Forest"
)

markdown_lines.append("")

for key, value in tess_metrics.items():

    markdown_lines.append(
        f"- {key}: {value}"
    )

markdown_lines.append("")

markdown_lines.append(
    "## 3. CNN pilot status"
)

markdown_lines.append("")

markdown_lines.append(
    f"- CNN model available: {cnn_info['model_exists']}"
)

markdown_lines.append(
    f"- CNN test accuracy: {cnn_info['test_accuracy']}"
)

markdown_lines.append(
    f"- Split membership: "
    f"{cnn_info['target_split_membership']}"
)

markdown_lines.append(
    "- CNN predictions were not used as independent evidence "
    "in this demonstration."
)

markdown_lines.append("")

markdown_lines.append(
    "## 4. TOI 4649.01 scientific evidence files"
)

markdown_lines.append("")

markdown_lines.append(
    "| Evidence | Available | Path |"
)

markdown_lines.append(
    "|---|---|---|"
)

for item in evidence_rows:

    markdown_lines.append(
        f"| {item['evidence_name']} "
        f"| {'Yes' if item['available'] else 'No'} "
        f"| `{item['file_path']}` |"
    )

markdown_lines.append("")

markdown_lines.append(
    "## 5. Scientific interpretation and limitations"
)

markdown_lines.append("")

markdown_lines.append(
    "- The catalogue models perform binary classification using "
    "mission-specific features."
)

markdown_lines.append(
    "- Their positive-class scores are model outputs, not "
    "calibrated probabilities."
)

markdown_lines.append(
    "- The TESS target retains its catalogue disposition of PC. "
    "A CP/KP-like score does not change that disposition."
)

markdown_lines.append(
    "- The CNN pilot remains experimental and is not treated "
    "as independently validated."
)

markdown_lines.append(
    "- The scientific evidence inventory checks that files exist; "
    "it does not replace examination of their measurements."
)

markdown_lines.append(
    "- ASTRA-AI is an exoplanet candidate detection and assessment "
    "system, not an independent planet-confirmation authority."
)

markdown_lines.append("")

markdown_lines.append(
    "## 6. Outputs"
)

markdown_lines.append("")

markdown_lines.append(
    "- `multi_target_demo_predictions.csv`"
)

markdown_lines.append(
    "- `multi_target_demo_report.json`"
)

markdown_lines.append(
    "- `multi_target_demo_report.md`"
)

markdown_lines.append(
    "- `multi_target_demo_evidence_inventory.csv`"
)

markdown_file = (
    RESULTS_DIR
    / "multi_target_demo_report.md"
)

markdown_file.write_text(
    "\n".join(markdown_lines),
    encoding="utf-8"
)


# ====================================================================
# 14. FINAL SUMMARY
# ====================================================================

print_header("MULTI-TARGET DEMONSTRATION COMPLETED")

print(
    predictions_df[
        [
            "target",
            "mission",
            "reference_disposition",
            "predicted_class",
            "positive_class_score",
            "reference_comparison"
        ]
    ].to_string(index=False)
)

print("\nOUTPUT FILES")

print(predictions_file)
print(json_file)
print(markdown_file)
print(evidence_file)

print_header("ASTRA-AI MULTI-TARGET DEMONSTRATION FINISHED")
