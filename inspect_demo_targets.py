
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

print("=" * 75)
print("ASTRA-AI: MULTI-TARGET DEMONSTRATION PREFLIGHT")
print("=" * 75)

# ---------------------------------------------------------
# 1. FILE LOCATIONS
# ---------------------------------------------------------

files = {
    "Kepler catalogue": ROOT / "02_Dataset" /
        "cumulative_2026.12.18_01.33.31.csv",

    "TESS catalogue": ROOT / "02_Dataset" /
        "TOI_2026.12.19_09.50.28.csv",

    "Kepler model": ROOT / "07_AI_Model" /
        "saved_models" / "astra_random_forest.joblib",

    "TESS model": ROOT / "07_AI_Model" /
        "saved_models" / "astra_tess_random_forest.joblib",

    "Kepler metadata": ROOT / "07_AI_Model" /
        "saved_models" / "model_metadata.json",

    "TESS metadata": ROOT / "07_AI_Model" /
        "saved_models" / "astra_tess_model_metadata.json",
}

for name, path in files.items():
    print(f"\n{name}: {path}")
    print("Exists:", path.exists())

# ---------------------------------------------------------
# 2. CHECK KEPLER CATALOGUE
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("KEPLER TARGET INSPECTION")
print("=" * 75)

kp_path = files["Kepler catalogue"]

if not kp_path.exists():
    raise FileNotFoundError(kp_path)

kepler = pd.read_csv(
    kp_path,
    skiprows=53,
    low_memory=False
)

print("Catalogue shape:", kepler.shape)
print("Columns:", kepler.columns.tolist())

kepler_targets = [
    "K01804.01",
    "K05058.01",
]

kepler_features = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
]

for target in kepler_targets:

    matched = kepler[
        kepler["kepoi_name"].astype(str).str.strip().str.upper()
        == target
    ]

    print("\nTARGET:", target)
    print("Matching records:", len(matched))

    if len(matched) == 0:
        continue

    columns = [
        "kepoi_name",
        "kepid",
        "koi_disposition",
    ] + kepler_features

    available = [
        c for c in columns
        if c in matched.columns
    ]

    print(
        matched[available].head(1).to_string(index=False)
    )

    missing = [
        c for c in kepler_features
        if c not in matched.columns
    ]

    print("Missing feature columns:", missing)

# ---------------------------------------------------------
# 3. CHECK TESS CATALOGUE
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("TESS TARGET INSPECTION")
print("=" * 75)

tess_path = files["TESS catalogue"]

if not tess_path.exists():
    raise FileNotFoundError(tess_path)

tess = pd.read_csv(
    tess_path,
    comment="#",
    low_memory=False
)

print("Catalogue shape:", tess.shape)
print("Columns:", tess.columns.tolist())

def find_column(dataframe, possibilities):

    mapping = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for possibility in possibilities:
        if possibility.lower() in mapping:
            return mapping[possibility.lower()]

    return None


toi_column = find_column(
    tess,
    ["toi", "toi_id", "toi_number"]
)

tic_column = find_column(
    tess,
    ["tid", "tic_id", "tic"]
)

disposition_column = find_column(
    tess,
    ["tfopwg_disp", "disposition", "toi_disposition"]
)

print("\nDetected TOI column:", toi_column)
print("Detected TIC column:", tic_column)
print("Detected disposition column:", disposition_column)

if toi_column is not None:

    toi_numeric = pd.to_numeric(
        tess[toi_column],
        errors="coerce"
    )

    selected = tess[
        np.isclose(
            toi_numeric,
            4649.01,
            atol=0.0001,
            equal_nan=False
        )
    ]

elif tic_column is not None:

    tic_numeric = pd.to_numeric(
        tess[tic_column],
        errors="coerce"
    )

    selected = tess[
        tic_numeric == 404713783
    ]

else:
    selected = pd.DataFrame()

print("\nTOI 4649.01 matching records:", len(selected))

tess_features = [
    "pl_orbper",
    "pl_trandurh",
    "pl_trandep",
    "st_teff",
    "st_logg",
    "st_rad",
    "pl_rade",
    "pl_insol",
    "pl_eqt",
]

if len(selected) > 0:

    columns = [
        c for c in [
            toi_column,
            tic_column,
            disposition_column,
        ] + tess_features
        if c is not None and c in selected.columns
    ]

    print(
        selected[columns].head(1).to_string(index=False)
    )

    missing = [
        c for c in tess_features
        if c not in selected.columns
    ]

    print("Missing feature columns:", missing)

# ---------------------------------------------------------
# 4. INSPECT SAVED MODELS
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("MODEL INSPECTION")
print("=" * 75)

for name in ["Kepler model", "TESS model"]:

    path = files[name]

    print("\nMODEL:", name)

    if not path.exists():
        print("MODEL FILE MISSING")
        continue

    try:

        model = joblib.load(path)

        print("Model type:", type(model).__name__)

        print(
            "Number of input features:",
            getattr(model, "n_features_in_", "Not exposed")
        )

        print(
            "Feature names:",
            getattr(model, "feature_names_in_", "Not exposed")
        )

        if hasattr(model, "named_steps"):
            print("Pipeline steps:", list(model.named_steps.keys()))

    except Exception as exc:
        print("MODEL LOAD ERROR:", repr(exc))

# ---------------------------------------------------------
# 5. INSPECT METADATA
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("MODEL METADATA INSPECTION")
print("=" * 75)

for name in ["Kepler metadata", "TESS metadata"]:

    path = files[name]

    print("\n", name)

    if not path.exists():
        print("Metadata file missing")
        continue

    try:

        with open(path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        print(json.dumps(metadata, indent=2))

    except Exception as exc:
        print("METADATA ERROR:", repr(exc))

print("\n" + "=" * 75)
print("MULTI-TARGET PREFLIGHT COMPLETED")
print("=" * 75)
