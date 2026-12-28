"""Prediction wrappers for ASTRA-AI's existing Kepler and TESS Random Forest models."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

try:
    from config.settings import KEPLER_RF_MODEL_PATH, TESS_RF_MODEL_PATH
except ImportError:
    ROOT = Path(__file__).resolve().parents[1]
    KEPLER_RF_MODEL_PATH = ROOT / "07_AI_Model" / "saved_models" / "astra_random_forest.joblib"
    TESS_RF_MODEL_PATH = ROOT / "07_AI_Model" / "saved_models" / "astra_tess_random_forest.joblib"

KEPLER_FEATURES = [
    "koi_period", "koi_impact", "koi_duration", "koi_depth",
    "koi_model_snr", "koi_steff", "koi_slogg", "koi_srad",
]

TESS_FEATURES = [
    "pl_orbper", "pl_trandurh", "pl_trandep", "st_teff", "st_logg",
    "st_rad", "pl_rade", "pl_insol", "pl_eqt",
]


def load_random_forest(model_path: Path):
    """Load an existing joblib model and verify that it exposes predict()."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model = joblib.load(model_path)
    if not hasattr(model, "predict"):
        raise TypeError(f"Loaded object does not implement predict(): {model_path}")
    return model


def _predict(model, candidates: pd.DataFrame, feature_columns: list[str], model_name: str) -> pd.DataFrame:
    if not isinstance(candidates, pd.DataFrame) or candidates.empty:
        raise ValueError("candidates must be a non-empty pandas DataFrame.")
    missing = [c for c in feature_columns if c not in candidates.columns]
    if missing:
        raise KeyError(f"{model_name} input is missing required features: {missing}")
    X = candidates.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce")
    invalid = X.isna().any(axis=1)
    if invalid.any():
        bad_rows = candidates.index[invalid].tolist()
        raise ValueError(f"Missing or non-numeric model features in candidate rows: {bad_rows}")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Candidate features contain non-finite values.")

    predicted = np.asarray(model.predict(X))
    output = candidates.copy()
    output["model_predicted_class"] = predicted
    output["model_name"] = model_name
    output["model_score_class_1"] = np.nan

    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X), dtype=float)
        classes = list(getattr(model, "classes_", range(probabilities.shape[1])))
        if 1 in classes:
            positive_index = classes.index(1)
            output["model_score_class_1"] = probabilities[:, positive_index]
        else:
            raise ValueError(f"Model classes do not contain positive class 1: {classes}")
    else:
        raise TypeError("The stored model does not implement predict_proba().")

    output["score_interpretation"] = (
        "Random Forest class-1 score; not a calibrated probability of a planet."
    )
    return output


def predict_kepler_candidates(candidates: pd.DataFrame, model_path: Path = KEPLER_RF_MODEL_PATH) -> pd.DataFrame:
    """Predict CONFIRMED-like (1) versus FALSE-POSITIVE-like (0) class for Kepler inputs."""
    model = load_random_forest(model_path)
    return _predict(model, candidates, KEPLER_FEATURES, "ASTRA-AI Kepler Random Forest")


def predict_tess_candidates(candidates: pd.DataFrame, model_path: Path = TESS_RF_MODEL_PATH) -> pd.DataFrame:
    """Predict CP/KP-like (1) versus FP-like (0) class for TESS inputs."""
    model = load_random_forest(model_path)
    return _predict(model, candidates, TESS_FEATURES, "ASTRA-AI TESS Random Forest")
