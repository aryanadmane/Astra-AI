"""Reusable access utilities for the NASA Exoplanet Archive catalogues used by ASTRA-AI."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
import re
import pandas as pd

try:
    from config.settings import DATASET_DIR
except ImportError:  # Allows standalone use outside the ASTRA-AI project.
    DATASET_DIR = Path(__file__).resolve().parents[1] / "02_Dataset"


def _resolve_single_file(pattern: str, directory: Path) -> Path:
    directory = Path(directory)
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern!r} found in {directory}")
    if len(matches) > 1:
        raise RuntimeError(
            f"More than one file matches {pattern!r} in {directory}. "
            "Pass an explicit path to avoid selecting the wrong catalogue: "
            + ", ".join(str(p) for p in matches)
        )
    return matches[0]


def load_kepler_catalogue(
    path: Optional[Path] = None,
    skiprows: int = 53,
) -> pd.DataFrame:
    """Load the Kepler cumulative catalogue CSV (known archive export has 53 preamble lines)."""
    if path is None:
        path = _resolve_single_file("cumulative_*.csv", DATASET_DIR)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, skiprows=skiprows, low_memory=False)
    if df.empty:
        raise ValueError(f"Kepler catalogue is empty: {path}")
    # Keep the source column names intact; the archive uses kepoi_name, not koi_name.
    return df


def load_tess_catalogue(path: Optional[Path] = None) -> pd.DataFrame:
    """Load a TESS TOI catalogue CSV from the dataset directory or an explicit path."""
    if path is None:
        path = _resolve_single_file("TOI_*.csv", DATASET_DIR)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        raise ValueError(f"TESS TOI catalogue is empty: {path}")
    return df


def _normalise_column_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str:
    lookup = {_normalise_column_name(c): c for c in df.columns}
    for candidate in candidates:
        key = _normalise_column_name(candidate)
        if key in lookup:
            return lookup[key]
    raise KeyError(
        f"Could not locate any of these columns: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def find_kepler_target(
    catalogue: pd.DataFrame,
    koi_name: Optional[str] = None,
    kepid: Optional[int] = None,
) -> pd.DataFrame:
    """Return matching Kepler row(s), accepting either KOI name or KIC/KepID."""
    if (koi_name is None) == (kepid is None):
        raise ValueError("Provide exactly one of koi_name or kepid.")
    if koi_name is not None:
        col = _find_column(catalogue, ["kepoi_name", "koi_name", "KOI Name"])
        target = str(koi_name).strip().casefold()
        mask = catalogue[col].astype(str).str.strip().str.casefold() == target
    else:
        col = _find_column(catalogue, ["kepid", "kic", "kic_id"])
        values = pd.to_numeric(catalogue[col], errors="coerce")
        mask = values == int(kepid)
    result = catalogue.loc[mask].copy()
    if result.empty:
        raise LookupError(f"Kepler target not found: koi_name={koi_name}, kepid={kepid}")
    return result


def find_tess_target(
    catalogue: pd.DataFrame,
    tic_id: Optional[int] = None,
    toi: Optional[str] = None,
) -> pd.DataFrame:
    """Return matching TESS TOI row(s), accommodating common TOI-export column names."""
    if (tic_id is None) == (toi is None):
        raise ValueError("Provide exactly one of tic_id or toi.")
    if tic_id is not None:
        col = _find_column(catalogue, ["TIC ID", "TIC", "tid", "tic_id"])
        values = pd.to_numeric(catalogue[col], errors="coerce")
        mask = values == int(tic_id)
    else:
        col = _find_column(catalogue, ["TOI", "toi", "Full TOI ID", "toi_id"])
        target = str(toi).strip().casefold()
        mask = catalogue[col].astype(str).str.strip().str.casefold() == target
    result = catalogue.loc[mask].copy()
    if result.empty:
        raise LookupError(f"TESS target not found: tic_id={tic_id}, toi={toi}")
    return result
