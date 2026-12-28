"""Evidence summaries for transit-candidate vetting; never returns a planet probability."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_distribution


def weighted_depth_summary(measurements: pd.DataFrame) -> dict:
    required = {"depth_ppm", "depth_uncertainty_ppm"}
    missing = required - set(measurements.columns)
    if missing:
        raise KeyError(f"Transit measurements missing columns: {sorted(missing)}")
    depth = pd.to_numeric(measurements["depth_ppm"], errors="coerce").to_numpy(float)
    sigma = pd.to_numeric(measurements["depth_uncertainty_ppm"], errors="coerce").to_numpy(float)
    valid = np.isfinite(depth) & np.isfinite(sigma) & (sigma > 0)
    if valid.sum() < 2:
        raise ValueError("At least two valid depth measurements are required.")
    depth, sigma = depth[valid], sigma[valid]
    weights = 1.0 / sigma**2
    mean = float(np.sum(weights * depth) / np.sum(weights))
    mean_error = float(np.sqrt(1.0 / np.sum(weights)))
    chi_square = float(np.sum(((depth - mean) / sigma) ** 2))
    dof = int(len(depth) - 1)
    reduced = chi_square / dof
    p_value = float(chi2_distribution.sf(chi_square, dof))
    return {
        "n_events": int(len(depth)),
        "weighted_mean_depth_ppm": mean,
        "formal_weighted_mean_error_ppm": mean_error,
        "chi_square": chi_square,
        "degrees_of_freedom": dof,
        "reduced_chi_square": float(reduced),
        "chi_square_p_value": p_value,
        "interpretation": "DEPTHS_CONSISTENT" if p_value >= 0.01 else "DEPTH_SCATTER_WARNING",
    }


def compare_odd_even_depths(measurements: pd.DataFrame) -> dict:
    required = {"transit_number", "depth_ppm", "depth_uncertainty_ppm"}
    missing = required - set(measurements.columns)
    if missing:
        raise KeyError(f"Odd/even analysis requires columns: {sorted(missing)}")
    df = measurements.copy()
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(required))
    df = df[df["depth_uncertainty_ppm"] > 0]
    groups = {"even": df[df["transit_number"].astype(int) % 2 == 0],
              "odd": df[df["transit_number"].astype(int) % 2 != 0]}
    if min(len(groups["even"]), len(groups["odd"])) < 2:
        return {"status": "NOT_ASSESSED", "reason": "At least two events per parity are required."}

    def mean_and_error(group):
        d = group["depth_ppm"].to_numpy(float)
        s = group["depth_uncertainty_ppm"].to_numpy(float)
        w = 1.0 / s**2
        return float(np.sum(w * d) / np.sum(w)), float(np.sqrt(1.0 / np.sum(w)))

    even_mean, even_error = mean_and_error(groups["even"])
    odd_mean, odd_error = mean_and_error(groups["odd"])
    difference = odd_mean - even_mean
    combined_error = float(np.hypot(odd_error, even_error))
    significance = float(abs(difference) / combined_error) if combined_error > 0 else np.inf
    return {
        "status": "CONSISTENT_WITHIN_THRESHOLD" if significance < 3.0 else "ODD_EVEN_WARNING",
        "even_depth_ppm": even_mean,
        "even_error_ppm": even_error,
        "odd_depth_ppm": odd_mean,
        "odd_error_ppm": odd_error,
        "odd_minus_even_ppm": float(difference),
        "difference_significance_sigma": significance,
        "events_even": int(len(groups["even"])),
        "events_odd": int(len(groups["odd"])),
        "threshold_sigma": 3.0,
    }


def assess_secondary_eclipse(depth_ppm=None, uncertainty_ppm=None, threshold_sigma: float = 3.0) -> dict:
    if depth_ppm is None or uncertainty_ppm is None:
        return {"status": "NOT_ASSESSED", "reason": "Secondary-eclipse measurement not supplied."}
    depth_ppm = float(depth_ppm)
    uncertainty_ppm = float(uncertainty_ppm)
    if not np.isfinite([depth_ppm, uncertainty_ppm]).all() or uncertainty_ppm <= 0:
        raise ValueError("Secondary-eclipse depth and uncertainty must be finite; uncertainty must be positive.")
    significance = abs(depth_ppm) / uncertainty_ppm
    return {
        "status": "SIGNIFICANT_SECONDARY_SIGNAL" if significance >= threshold_sigma else "NO_SIGNIFICANT_SECONDARY_SIGNAL_DETECTED",
        "depth_ppm": depth_ppm,
        "uncertainty_ppm": uncertainty_ppm,
        "absolute_significance_sigma": float(significance),
        "threshold_sigma": float(threshold_sigma),
        "interpretation": "A non-detection does not prove that all false-positive scenarios are excluded.",
    }


def assess_centroid_offsets(offsets_arcsec=None, threshold_arcsec: float = 5.0) -> dict:
    if offsets_arcsec is None:
        return {"status": "NOT_ASSESSED", "reason": "No centroid offsets supplied."}
    values = np.asarray(offsets_arcsec, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Centroid offsets must be a non-empty array of finite non-negative values.")
    return {
        "status": "OFFSET_REQUIRES_INVESTIGATION" if np.any(values > threshold_arcsec) else "NO_LARGE_OFFSET_IN_SUPPLIED_MEASUREMENTS",
        "offsets_arcsec": values.tolist(),
        "maximum_offset_arcsec": float(np.max(values)),
        "threshold_arcsec": float(threshold_arcsec),
        "interpretation": "The threshold is a configurable screening value, not a universal validation criterion.",
    }


def vet_candidate(
    transit_measurements: pd.DataFrame,
    secondary_eclipse: dict | None = None,
    centroid_offsets_arcsec=None,
) -> dict:
    """Summarize separate evidence channels; does not classify or confirm a planet."""
    depth = weighted_depth_summary(transit_measurements)
    odd_even = compare_odd_even_depths(transit_measurements)
    if secondary_eclipse is None:
        secondary = assess_secondary_eclipse()
    else:
        secondary = assess_secondary_eclipse(
            secondary_eclipse.get("depth_ppm"),
            secondary_eclipse.get("uncertainty_ppm"),
            secondary_eclipse.get("threshold_sigma", 3.0),
        )
    centroid = assess_centroid_offsets(centroid_offsets_arcsec)
    return {
        "depth_consistency": depth,
        "odd_even_test": odd_even,
        "secondary_eclipse_test": secondary,
        "centroid_test": centroid,
        "overall_interpretation": (
            "Evidence summary only. Review each test and its limitations; "
            "this function does not confirm a planet or calculate a planet probability."
        ),
    }
