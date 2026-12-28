"""ASTRA-AI application prototype.

Save this file as: D:\\ASTRA-AI\\08_Application\\astra_ai.py
Run from the project root with: streamlit run .\\08_Application\\astra_ai.py

Scope of this version:
- Kepler and TESS catalogue lookup and Random Forest scoring.
- Optional light-curve CSV upload and phase-folded visualization.
- Default local TOI 4649.01 light curve when no file is uploaded.
- Display of existing TOI 4649.01 transit-measurement and
  injection-recovery outputs when they are present.

The CNN pilot and pixel-image analysis are deliberately not presented
as validated, general-purpose application components in this version.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
from streamlit.runtime.scriptrunner import get_script_run_ctx


# ---------------------------------------------------------------------
# Project paths and imports
# ---------------------------------------------------------------------

APP_DIR = Path(__file__).resolve().parent

# Support either location:
#   D:/ASTRA-AI/astra_ai.py
#   D:/ASTRA-AI/08_Application/astra_ai.py
if (APP_DIR / "02_Dataset").is_dir() and (APP_DIR / "07_AI_Model").is_dir():
    ROOT = APP_DIR
elif (
    (APP_DIR.parent / "02_Dataset").is_dir()
    and (APP_DIR.parent / "07_AI_Model").is_dir()
):
    ROOT = APP_DIR.parent
else:
    raise FileNotFoundError(
        "Could not locate the ASTRA-AI project root. "
        "The application must be inside the project root or its 08_Application folder."
    )

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Prevent the confusing 'assessment is None' crash when this file is
# executed with plain Python instead of Streamlit's application runner.
if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        "ASTRA-AI is a Streamlit application. Do not run it with python astra_ai.py.\n"
        "From D:\\ASTRA-AI, run:\n"
        r".\.venv\Scripts\python.exe -m streamlit run .\08_Application\astra_ai.py"
    )

try:
    from src.detrending import detrend_lightcurve
except Exception as exc:  # Keep catalogue scoring usable if optional import fails.
    detrend_lightcurve = None
    DETREND_IMPORT_ERROR = repr(exc)
else:
    DETREND_IMPORT_ERROR = None

DATASET_DIR = ROOT / "02_Dataset"
MODEL_DIR = ROOT / "07_AI_Model" / "saved_models"
RESULTS_DIR = ROOT / "09_Results"

KEPLER_CATALOGUE = DATASET_DIR / "cumulative_2026.12.18_01.33.31.csv"
TESS_CATALOGUE = DATASET_DIR / "TOI_2026.12.19_09.50.28.csv"
KEPLER_MODEL_FILE = MODEL_DIR / "astra_random_forest.joblib"
TESS_MODEL_FILE = MODEL_DIR / "astra_tess_random_forest.joblib"
KEPLER_METADATA_FILE = MODEL_DIR / "model_metadata.json"
TESS_METADATA_FILE = MODEL_DIR / "astra_tess_model_metadata.json"

DEFAULT_TOI_LIGHTCURVE = (
    ROOT
    / "05_Lightcurve_Analysis"
    / "transit_verification"
    / "combined_spoc_lightcurve.csv"
)

TOI_MIDPOINT_RESULTS = (
    ROOT
    / "05_Lightcurve_Analysis"
    / "transit_verification"
    / "midpoint_fitting"
    / "transit_midpoint_fit_results.csv"
)

TRANSIT_MODULE_RESULTS = (
    ROOT
    / "09_Results"
    / "module_tests"
    / "transit_measurement"
    / "transit_measurement_module_results.csv"
)

INJECTION_SUMMARY = (
    ROOT
    / "09_Results"
    / "injection_recovery"
    / "injection_recovery_summary.csv"
)

INJECTION_PLOT = (
    ROOT
    / "09_Results"
    / "injection_recovery"
    / "injection_recovery_plot.png"
)

CANDIDATE_SCORES = ROOT / "09_Results" / "tess_planet_candidate_scores.csv"

KEPLER_FEATURES = [
    "koi_period",
    "koi_impact",
    "koi_duration",
    "koi_depth",
    "koi_model_snr",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
]

TESS_FEATURE_MAPPING = {
    "orbital_period": "pl_orbper",
    "transit_duration": "pl_trandurh",
    "transit_depth": "pl_trandep",
    "stellar_temperature": "st_teff",
    "stellar_surface_gravity": "st_logg",
    "stellar_radius": "st_rad",
    "planet_radius": "pl_rade",
    "insolation_flux": "pl_insol",
    "equilibrium_temperature": "pl_eqt",
}

KEPLER_COLUMNS = list(dict.fromkeys([
    "kepid", "kepoi_name", "kepler_name", "koi_disposition",
    "koi_time0bk", "koi_period", "koi_duration", *KEPLER_FEATURES
]))

TESS_COLUMNS = list(dict.fromkeys([
    "toi", "tid", "tfopwg_disp", "pl_tranmid",
    *TESS_FEATURE_MAPPING.values()
]))


# ---------------------------------------------------------------------
# Streamlit page setup
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="ASTRA-AI | Exoplanet Assessment",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("ASTRA-AI")
st.caption("Exoplanet candidate detection and assessment prototype")
st.markdown(
    "Catalogue-based machine-learning scores, light-curve inspection, "
    "and available scientific-validation evidence are shown as separate outputs."
)


# ---------------------------------------------------------------------
# Cached data/model loading
# ---------------------------------------------------------------------

@st.cache_data(show_spinner="Loading Kepler catalogue...")
def load_kepler_catalogue(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Kepler catalogue not found: {file_path}")
    return pd.read_csv(
        file_path,
        skiprows=53,
        usecols=lambda col: col in KEPLER_COLUMNS,
        low_memory=False,
    )


@st.cache_data(show_spinner="Loading TESS catalogue...")
def load_tess_catalogue(path: str) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"TESS catalogue not found: {file_path}")
    return pd.read_csv(
        file_path,
        comment="#",
        usecols=lambda col: col in TESS_COLUMNS,
        low_memory=False,
    )


@st.cache_resource(show_spinner="Loading Kepler Random Forest...")
def load_kepler_model(path: str):
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Kepler model not found: {file_path}")
    return joblib.load(file_path)


@st.cache_resource(show_spinner="Loading TESS Random Forest...")
def load_tess_model(path: str):
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"TESS model not found: {file_path}")
    return joblib.load(file_path)


@st.cache_data(show_spinner=False)
def load_json_file(path: str) -> dict:
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def format_number(value: Any, digits: int = 5) -> str:
    number = safe_float(value)
    return "Not available" if number is None else f"{number:.{digits}f}"


def positive_class_prediction(model, features: pd.DataFrame) -> tuple[int, float]:
    """Predict class and score for numeric positive class 1."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise ValueError("The saved model does not expose its class labels.")
    classes = list(classes)
    if 1 not in classes:
        raise ValueError(f"Positive class 1 is not present in model classes: {classes}")
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support predict_proba().")
    predicted = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    score = float(probabilities[classes.index(1)])
    if not np.isfinite(score):
        raise ValueError("The model returned a non-finite score.")
    return predicted, score


def find_kepler_record(catalogue: pd.DataFrame, identifier: str) -> pd.Series:
    query = identifier.strip().upper()
    if not query:
        raise ValueError("Enter a Kepler KOI name or KIC identifier.")

    if query.startswith("KIC"):
        query = query[3:].strip()

    if re.fullmatch(r"\d+", query):
        kepid = pd.to_numeric(catalogue["kepid"], errors="coerce")
        matches = catalogue[kepid == int(query)]
    else:
        names = catalogue["kepoi_name"].astype(str).str.strip().str.upper()
        matches = catalogue[names == query]

    if len(matches) == 0:
        raise ValueError(f"No Kepler catalogue record found for '{identifier}'.")
    if len(matches) > 1:
        st.warning(f"Found {len(matches)} Kepler rows. Select the intended KOI below.")
        options = matches["kepoi_name"].astype(str).tolist()
        selected = st.selectbox("Select KOI", options, key="kepler_duplicate_choice")
        matches = matches[matches["kepoi_name"].astype(str) == selected]
    return matches.iloc[0]


def find_tess_record(catalogue: pd.DataFrame, identifier: str) -> pd.Series:
    query = identifier.strip().upper()
    if not query:
        raise ValueError("Enter a TOI number or TIC identifier.")

    if query.startswith("TOI"):
        value = query[3:].strip()
        numeric = safe_float(value)
        if numeric is None:
            raise ValueError("TOI identifier must contain a numeric value, e.g. 4649.01.")
        toi_values = pd.to_numeric(catalogue["toi"], errors="coerce")
        matches = catalogue[np.isclose(toi_values, numeric, rtol=0, atol=1e-6, equal_nan=False)]
    elif query.startswith("TIC") or re.fullmatch(r"\d+", query):
        value = query[3:].strip() if query.startswith("TIC") else query
        if not value.isdigit():
            raise ValueError("TIC identifier must be an integer.")
        tic_values = pd.to_numeric(catalogue["tid"], errors="coerce")
        matches = catalogue[tic_values == int(value)]
    else:
        numeric = safe_float(query)
        if numeric is None:
            raise ValueError("Enter an identifier such as TOI 4649.01 or TIC 404713783.")
        toi_values = pd.to_numeric(catalogue["toi"], errors="coerce")
        matches = catalogue[np.isclose(toi_values, numeric, rtol=0, atol=1e-6, equal_nan=False)]

    if len(matches) == 0:
        raise ValueError(f"No TESS catalogue record found for '{identifier}'.")
    if len(matches) > 1:
        st.warning(f"Found {len(matches)} TESS rows for this TIC. Select the intended TOI below.")
        options = matches["toi"].astype(str).tolist()
        selected = st.selectbox("Select TOI", options, key="tess_duplicate_choice")
        matches = matches[matches["toi"].astype(str) == selected]
    return matches.iloc[0]


def make_kepler_features(record: pd.Series, model) -> tuple[pd.DataFrame, int]:
    model_features = list(model.feature_names_in_)
    values = {}
    for feature in model_features:
        values[feature] = safe_float(record.get(feature))
    frame = pd.DataFrame([values], columns=model_features)
    return frame, int(frame.isna().sum().sum())


def make_tess_features(record: pd.Series, model) -> tuple[pd.DataFrame, int]:
    model_features = list(model.feature_names_in_)
    values = {}
    for feature in model_features:
        source = TESS_FEATURE_MAPPING.get(feature)
        if source is None:
            raise ValueError(f"No TESS catalogue mapping exists for model feature '{feature}'.")
        values[feature] = safe_float(record.get(source))
    frame = pd.DataFrame([values], columns=model_features)
    return frame, int(frame.isna().sum().sum())


def get_ephemeris(mission: str, record: pd.Series) -> dict:
    if mission == "TESS":
        period = safe_float(record.get("pl_orbper"))
        epoch = safe_float(record.get("pl_tranmid"))
        duration_hours = safe_float(record.get("pl_trandurh"))
        epoch_reference = "Catalogue transit midpoint; converted to BTJD when needed"
    else:
        period = safe_float(record.get("koi_period"))
        epoch = safe_float(record.get("koi_time0bk"))
        duration_hours = safe_float(record.get("koi_duration"))
        epoch_reference = "Kepler catalogue time zero (BKJD convention)"
    return {
        "period_days": period,
        "epoch_catalogue": epoch,
        "duration_hours": duration_hours,
        "epoch_reference": epoch_reference,
    }


# ---------------------------------------------------------------------
# Sidebar: mission and target selection
# ---------------------------------------------------------------------

with st.sidebar:
    st.header("Target selection")
    mission = st.radio("Mission", ["TESS", "Kepler"], index=0)

    if mission == "TESS":
        identifier = st.text_input(
            "TOI or TIC identifier",
            value="4649.01",
            help="Examples: 4649.01, TOI 4649.01, TIC 404713783",
        )
        st.caption("TESS model: CP/KP-like versus false-positive-like catalogue classes.")
    else:
        identifier = st.text_input(
            "KOI or KIC identifier",
            value="K01804.01",
            help="Examples: K01804.01, 11187436, KIC 11187436",
        )
        st.caption("Kepler model: confirmed versus false-positive catalogue classes.")

    run_assessment = st.button("Run target assessment", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Model evaluation context")
    st.caption("These are held-out catalogue test metrics, not the score for the selected target.")

    try:
        if mission == "Kepler":
            metrics = load_json_file(str(KEPLER_METADATA_FILE))
            st.metric("Test ROC-AUC", format_number(metrics.get("final_test_roc_auc"), 4))
            st.metric("Test accuracy", format_number(metrics.get("final_test_accuracy"), 4))
        else:
            metrics = load_json_file(str(TESS_METADATA_FILE)).get("test_metrics", {})
            st.metric("Test ROC-AUC", format_number(metrics.get("roc_auc"), 4))
            st.metric("Test accuracy", format_number(metrics.get("accuracy"), 4))
    except Exception as exc:
        st.warning(f"Model metrics unavailable: {exc}")


# ---------------------------------------------------------------------
# Load resources only when needed
# ---------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def read_csv_upload(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


def run_catalogue_assessment(mission_choice: str, target_identifier: str) -> dict:
    if mission_choice == "Kepler":
        catalogue = load_kepler_catalogue(str(KEPLER_CATALOGUE))
        model = load_kepler_model(str(KEPLER_MODEL_FILE))
        record = find_kepler_record(catalogue, target_identifier)
        features, missing = make_kepler_features(record, model)
        prediction, score = positive_class_prediction(model, features)
        disposition = str(record.get("koi_disposition", "Unknown")).strip().upper()
        predicted_label = "CONFIRMED_CLASS" if prediction == 1 else "FALSE_POSITIVE_CLASS"
        reference_comparison = (
            "MATCH" if
            ((prediction == 1 and disposition == "CONFIRMED") or
             (prediction == 0 and disposition == "FALSE POSITIVE"))
            else "MISMATCH"
        )
        target_name = str(record.get("kepoi_name", target_identifier))
        tic_or_kic = str(record.get("kepid", ""))
    else:
        catalogue = load_tess_catalogue(str(TESS_CATALOGUE))
        model = load_tess_model(str(TESS_MODEL_FILE))
        record = find_tess_record(catalogue, target_identifier)
        features, missing = make_tess_features(record, model)
        prediction, score = positive_class_prediction(model, features)
        disposition = str(record.get("tfopwg_disp", "Unknown")).strip().upper()
        predicted_label = "CP_KP_LIKE" if prediction == 1 else "FALSE_POSITIVE_LIKE"
        reference_comparison = (
            "NOT A BINARY GROUND-TRUTH COMPARISON: PC/APC dispositions were excluded from training"
            if disposition in {"PC", "APC"}
            else "Disposition and model class can be compared only after checking the training label mapping"
        )
        target_name = f"TOI {safe_float(record.get('toi')):.2f}" if safe_float(record.get("toi")) is not None else target_identifier
        tic_or_kic = str(record.get("tid", ""))

    ephemeris = get_ephemeris(mission_choice, record)
    return {
        "mission": mission_choice,
        "requested_identifier": target_identifier.strip(),
        "target_name": target_name,
        "catalogue_identifier": tic_or_kic,
        "reference_disposition": disposition,
        "predicted_numeric_class": prediction,
        "predicted_label": predicted_label,
        "positive_class_score": score,
        "missing_features": missing,
        "feature_frame": features,
        "record": record,
        "ephemeris": ephemeris,
        "reference_comparison": reference_comparison,
    }


if run_assessment:
    try:
        with st.spinner("Retrieving target and running catalogue model..."):
            st.session_state["astra_assessment"] = run_catalogue_assessment(mission, identifier)
            st.session_state["astra_assessment_error"] = None
    except Exception as exc:
        st.session_state["astra_assessment"] = None
        st.session_state["astra_assessment_error"] = str(exc)

if st.session_state.get("astra_assessment_error"):
    st.error(st.session_state["astra_assessment_error"])

assessment = st.session_state.get("astra_assessment")

# Do not display a previous target's results after the user changes
# the mission or identifier without running a new assessment.
if assessment is not None:
    if (
        assessment.get("mission") != mission
        or assessment.get("requested_identifier") != identifier.strip()
    ):
        assessment = None

if assessment is None:
    st.info("Select a mission, enter a target identifier, and select **Run target assessment**.")
    st.markdown("### Supported identifiers")
    st.write("**Kepler:** KOI identifier (for example, `K01804.01`) or KIC identifier (for example, `11187436`).")
    st.write("**TESS:** TOI identifier (for example, `4649.01`) or TIC identifier (for example, `404713783`).")
    st.markdown("### Current application scope")
    st.write("Catalogue Random Forest scoring and optional light-curve inspection are implemented in this version.")
    st.write("The CNN pilot is not presented as validated evidence. General TPF/difference-image processing is not yet integrated into this interface.")
    st.stop()


# ---------------------------------------------------------------------
# Assessment summary
# ---------------------------------------------------------------------

st.header(f"Assessment: {assessment['target_name']}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Mission", assessment["mission"])
col2.metric("Catalogue disposition", assessment["reference_disposition"])
col3.metric("Model class", assessment["predicted_label"])
col4.metric("Positive-class model score", f"{assessment['positive_class_score']:.4f}")

st.caption(
    "The positive-class model score is a Random Forest output, not a calibrated probability "
    "that this object is a planet."
)

if assessment["mission"] == "Kepler":
    if assessment["reference_comparison"] == "MATCH":
        st.success("The prediction matches the selected Kepler catalogue disposition.")
    else:
        st.warning("The prediction does not match the catalogue disposition. Review the input features and model output.")
else:
    st.info(assessment["reference_comparison"])

if assessment["missing_features"]:
    st.warning(
        f"{assessment['missing_features']} input feature(s) are missing. "
        "The model pipeline may impute missing values; inspect the target record before interpreting the score."
    )
else:
    st.success("All model input features are present.")

with st.expander("Catalogue record and model input features"):
    display_record = assessment["record"].to_frame("Catalogue value")
    st.dataframe(display_record, use_container_width=True)
    st.write("Model input:")
    st.dataframe(assessment["feature_frame"], use_container_width=True)


# ---------------------------------------------------------------------
# Ephemeris panel
# ---------------------------------------------------------------------

st.subheader("Catalogue ephemeris")
ephem = assessment["ephemeris"]
e1, e2, e3 = st.columns(3)
e1.metric("Period (days)", format_number(ephem["period_days"], 6))
e2.metric("Transit epoch (catalogue value)", format_number(ephem["epoch_catalogue"], 6))
e3.metric("Duration (hours)", format_number(ephem["duration_hours"], 3))
st.caption(ephem["epoch_reference"])


# ---------------------------------------------------------------------
# Light-curve input and plotting
# ---------------------------------------------------------------------

st.header("Light-curve analysis")
st.write(
    "Upload a CSV with a `time` column and a flux column such as "
    "`normalized_flux`, `flux`, or `detrended_flux`. For TOI 4649.01, "
    "the existing combined SPOC light curve is loaded automatically when no file is uploaded."
)

uploaded_lc = st.file_uploader(
    "Upload light-curve CSV (optional)",
    type=["csv"],
    key="astra_lightcurve_upload",
)

use_detrending = st.checkbox(
    "Apply ASTRA-AI running-median detrending when normalized flux is available",
    value=True,
)

lightcurve_df = None
lightcurve_source = None

if uploaded_lc is not None:
    try:
        lightcurve_df = read_csv_upload(uploaded_lc.getvalue())
        lightcurve_source = f"Uploaded file: {uploaded_lc.name}"
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
elif (
    assessment["mission"] == "TESS"
    and str(assessment["catalogue_identifier"]) == "404713783"
    and DEFAULT_TOI_LIGHTCURVE.is_file()
):
    try:
        lightcurve_df = pd.read_csv(DEFAULT_TOI_LIGHTCURVE)
        lightcurve_source = str(DEFAULT_TOI_LIGHTCURVE)
    except Exception as exc:
        st.error(f"Could not load the default TOI light curve: {exc}")

if lightcurve_df is None:
    st.info(
        "No light curve is currently loaded for this target. "
        "Upload the target's light-curve CSV to enable plotting and folding. "
        "Catalogue model assessment above remains available."
    )
else:
    st.caption(lightcurve_source)

    if "time" not in lightcurve_df.columns:
        st.error("The light-curve CSV must contain a `time` column.")
        lightcurve_df = None
    else:
        available_flux_columns = [
            col for col in ["normalized_flux", "detrended_flux", "flux"]
            if col in lightcurve_df.columns
        ]
        if not available_flux_columns:
            st.error("No supported flux column found. Expected normalized_flux, detrended_flux, or flux.")
            lightcurve_df = None

if lightcurve_df is not None:
    lc = lightcurve_df.copy()
    lc["time"] = pd.to_numeric(lc["time"], errors="coerce")

    if "normalized_flux" in lc.columns:
        chosen_flux = "normalized_flux"
    elif "detrended_flux" in lc.columns:
        chosen_flux = "detrended_flux"
    else:
        chosen_flux = "flux"

    lc[chosen_flux] = pd.to_numeric(lc[chosen_flux], errors="coerce")
    lc = lc.replace([np.inf, -np.inf], np.nan).dropna(subset=["time", chosen_flux])
    lc = lc.sort_values("time").reset_index(drop=True)

    if len(lc) < 20:
        st.warning("The light curve contains fewer than 20 usable observations.")
    else:
        plot_flux_col = chosen_flux
        analysis_lc = lc.copy()

        if use_detrending and "normalized_flux" in lc.columns and detrend_lightcurve is not None:
            try:
                with st.spinner("Running ASTRA-AI detrending..."):
                    analysis_lc = detrend_lightcurve(
                        lc,
                        time_column="time",
                        flux_column="normalized_flux",
                        group_column="sector" if "sector" in lc.columns else None,
                        window_days=1.5,
                        max_gap_days=0.5,
                    )
                plot_flux_col = "detrended_flux"
                st.success("Running-median detrending completed.")
            except Exception as exc:
                st.warning(f"Detrending failed; displaying the available flux column instead. Details: {exc}")
                analysis_lc = lc.copy()
                plot_flux_col = chosen_flux
        elif use_detrending and detrend_lightcurve is None:
            st.warning(f"ASTRA-AI detrending module could not be imported: {DETREND_IMPORT_ERROR}")

        analysis_lc[plot_flux_col] = pd.to_numeric(analysis_lc[plot_flux_col], errors="coerce")
        analysis_lc = analysis_lc.replace([np.inf, -np.inf], np.nan).dropna(subset=["time", plot_flux_col])

        st.write(
            f"Usable observations: **{len(analysis_lc):,}** | "
            f"Time range: **{analysis_lc['time'].min():.5f}–{analysis_lc['time'].max():.5f}**"
        )

        with st.expander("Light-curve data preview"):
            st.dataframe(analysis_lc.head(20), use_container_width=True)

        fig, ax = plt.subplots(figsize=(11, 4))
        ax.scatter(
            analysis_lc["time"],
            analysis_lc[plot_flux_col],
            s=2,
            alpha=0.45,
        )
        ax.set_xlabel("Time (as supplied in CSV)")
        ax.set_ylabel(plot_flux_col)
        ax.set_title(f"{assessment['target_name']} — light curve")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Convert catalogue epoch into the same time coordinate as the input data.
        period = ephem["period_days"]
        epoch = ephem["epoch_catalogue"]
        time_median = float(analysis_lc["time"].median())
        epoch_used = epoch
        epoch_conversion_note = "No automatic epoch conversion applied."

        if period is not None and epoch is not None:
            if assessment["mission"] == "TESS" and time_median < 100000 and epoch > 100000:
                epoch_used = epoch - 2457000.0
                epoch_conversion_note = "Converted catalogue BJD epoch to BTJD by subtracting 2457000."
            elif assessment["mission"] == "Kepler" and time_median > 1000000 and epoch < 100000:
                epoch_used = epoch + 2454833.0
                epoch_conversion_note = "Converted catalogue BKJD epoch to BJD by adding 2454833."
            elif assessment["mission"] == "Kepler" and time_median < 100000 and epoch > 100000:
                epoch_used = epoch - 2454833.0
                epoch_conversion_note = "Converted catalogue BJD epoch to BKJD by subtracting 2454833."

        st.caption(epoch_conversion_note)

        if period is not None and epoch_used is not None and period > 0:
            phase = ((analysis_lc["time"].to_numpy() - epoch_used + 0.5 * period) % period) / period - 0.5
            phase_hours = phase * period * 24.0
            order = np.argsort(phase_hours)

            fig_fold, ax_fold = plt.subplots(figsize=(11, 4))
            ax_fold.scatter(
                phase_hours[order],
                analysis_lc[plot_flux_col].to_numpy()[order],
                s=2,
                alpha=0.4,
            )
            ax_fold.set_xlabel("Time from transit centre (hours)")
            ax_fold.set_ylabel(plot_flux_col)
            ax_fold.set_title(f"{assessment['target_name']} — phase-folded light curve")
            ax_fold.set_xlim(-0.5 * period * 24, 0.5 * period * 24)
            ax_fold.grid(alpha=0.2)
            fig_fold.tight_layout()
            st.pyplot(fig_fold, use_container_width=True)
            plt.close(fig_fold)
            st.caption(
                "This fold uses the catalogue ephemeris. It is a visualization, "
                "not an independent period confirmation. Check the time standard "
                "and epoch conversion for uploaded data."
            )
        else:
            st.info("A complete positive period and transit epoch are not available; phase folding is skipped.")


# ---------------------------------------------------------------------
# Existing TOI 4649.01 evidence panels
# ---------------------------------------------------------------------

if assessment["mission"] == "TESS" and str(assessment["catalogue_identifier"]) == "404713783":
    st.header("Existing TOI 4649.01 validation evidence")

    evidence_tabs = st.tabs([
        "Transit measurements",
        "Injection-recovery",
        "Candidate score",
        "CNN and pixel analysis status",
    ])

    with evidence_tabs[0]:
        if TRANSIT_MODULE_RESULTS.is_file():
            try:
                transit_df = pd.read_csv(TRANSIT_MODULE_RESULTS)
                st.write("Reusable transit-measurement module results")
                st.dataframe(transit_df, use_container_width=True)
            except Exception as exc:
                st.warning(f"Could not read transit-measurement results: {exc}")
        elif TOI_MIDPOINT_RESULTS.is_file():
            try:
                transit_df = pd.read_csv(TOI_MIDPOINT_RESULTS)
                st.dataframe(transit_df, use_container_width=True)
            except Exception as exc:
                st.warning(f"Could not read midpoint results: {exc}")
        else:
            st.info("No saved transit-measurement results were found at the configured paths.")

    with evidence_tabs[1]:
        if INJECTION_SUMMARY.is_file():
            try:
                injection_df = pd.read_csv(INJECTION_SUMMARY)
                st.dataframe(injection_df, use_container_width=True)
                if {"injected_depth_ppm", "recovery_rate_percent"}.issubset(injection_df.columns):
                    chart_df = injection_df.set_index("injected_depth_ppm")[["recovery_rate_percent"]]
                    st.bar_chart(chart_df)
                st.warning(
                    "Preliminary experiment: five injections per depth, one target, "
                    "and a coarse BLS frequency grid. These rates are not a universal sensitivity threshold."
                )
            except Exception as exc:
                st.warning(f"Could not read injection-recovery summary: {exc}")
        else:
            st.info("Injection-recovery summary not found.")
        if INJECTION_PLOT.is_file():
            st.image(str(INJECTION_PLOT), caption="Saved injection-recovery plot")

    with evidence_tabs[2]:
        if CANDIDATE_SCORES.is_file():
            try:
                scores = pd.read_csv(CANDIDATE_SCORES)
                id_column = next((c for c in ["tid", "tic_id", "TIC ID", "tic"] if c in scores.columns), None)
                if id_column is not None:
                    tic_values = pd.to_numeric(scores[id_column], errors="coerce")
                    target_score = scores[tic_values == 404713783]
                else:
                    target_score = pd.DataFrame()
                if not target_score.empty:
                    st.dataframe(target_score, use_container_width=True)
                else:
                    st.info("The candidate-score file exists, but a matching TIC row or recognized TIC column was not found.")
            except Exception as exc:
                st.warning(f"Could not inspect candidate-score file: {exc}")
        else:
            st.info("Candidate score file not found.")

    with evidence_tabs[3]:
        cnn_eval = load_json_file(str(CNN_DIR / "results" / "kepler_cnn_evaluation.json"))
        cnn_accuracy = cnn_eval.get("accuracy", cnn_eval.get("test_accuracy"))
        st.warning(
            f"Kepler CNN pilot test accuracy: {cnn_accuracy}. "
            "The pilot had only two held-out targets and is not treated as a validated classifier."
        )
        st.info(
            "General-purpose TESS TPF and difference-image reprocessing are not yet connected "
            "to this interface. Existing scientific analyses should be reviewed in their saved "
            "project outputs; file presence alone is not a blend-exclusion result."
        )


# ---------------------------------------------------------------------
# Footer and scope statement
# ---------------------------------------------------------------------

st.divider()
st.caption(
    "ASTRA-AI is an exoplanet candidate detection and assessment system. "
    "Catalogue model scores, light-curve visualizations, and scientific vetting "
    "are distinct evidence streams. This application does not independently confirm planets."
)
