
"""
ASTRA-AI: Reusable Transit Measurement Module

Functions:
1. fit_transit_midpoint()
2. trapezoid_transit_shape() [internal]

Measurements:
- Transit midpoint
- Transit depth
- Approximate midpoint uncertainty
- Approximate depth uncertainty
- Reduced chi-square

Model:
Trapezoidal transit profile with a local linear baseline.

Input flux:
Normalized flux, expected to have an out-of-transit baseline
near 1.0.

Time:
BTJD or another consistent time unit in days.
"""

import numpy as np
import pandas as pd

from scipy.optimize import least_squares


# ================================================================
# 1. INTERNAL FUNCTION: TRAPEZOID TRANSIT SHAPE
# ================================================================

def trapezoid_transit_shape(
    time_hours,
    midpoint_offset_hours,
    duration_hours,
    ingress_hours
):
    """
    Calculate a unit-depth trapezoidal transit profile.

    Parameters
    ----------
    time_hours : array
        Time relative to the predicted transit centre, in hours.

    midpoint_offset_hours : float
        Fitted midpoint displacement from predicted midpoint.

    duration_hours : float
        Total transit duration, including ingress and egress.

    ingress_hours : float
        Duration of each ingress and egress.

    Returns
    -------
    numpy.ndarray
        Transit shape between zero and one.
    """

    relative_time = (
        np.asarray(time_hours, dtype=float)
        - midpoint_offset_hours
    )

    half_duration = duration_hours / 2.0
    flat_half_duration = half_duration - ingress_hours

    absolute_time = np.abs(relative_time)

    shape = np.zeros_like(absolute_time)

    # Full transit depth during the flat-bottom section.
    flat = absolute_time <= flat_half_duration

    shape[flat] = 1.0

    # Linear ingress and egress.
    ramp = (
        (absolute_time > flat_half_duration)
        & (absolute_time < half_duration)
    )

    shape[ramp] = (
        half_duration - absolute_time[ramp]
    ) / ingress_hours

    return np.clip(shape, 0.0, 1.0)


# ================================================================
# 2. FIT AN INDIVIDUAL TRANSIT MIDPOINT
# ================================================================

def fit_transit_midpoint(
    lightcurve,
    predicted_centre_BTJD,
    duration_hours,
    sector=None,
    time_column="time",
    flux_column="normalized_flux",
    error_column="normalized_flux_error",
    sector_column="sector",
    window_hours=6.0,
    ingress_hours=0.35,
    max_centre_shift_hours=3.0,
    max_depth=0.05
):
    """
    Fit an individual transit using a trapezoidal model.

    The model contains:
    - Local baseline level.
    - Local linear baseline slope.
    - Transit depth.
    - Transit midpoint displacement.

    Transit duration and ingress duration are fixed.

    Parameters
    ----------
    lightcurve : pandas.DataFrame
        Lightcurve containing normalized flux.

    predicted_centre_BTJD : float
        Predicted transit centre in days.

    duration_hours : float
        Total transit duration in hours.

    sector : int or None
        Optional sector restriction.

    time_column : str
        Observation-time column.

    flux_column : str
        Normalized flux column.

    error_column : str or None
        Normalized flux uncertainty column.
        Set to None to estimate the noise from fit residuals.

    sector_column : str
        Sector identifier column.

    window_hours : float
        Half-width of the fitting window around the predicted centre.

    ingress_hours : float
        Fixed ingress and egress duration.

    max_centre_shift_hours : float
        Maximum permitted midpoint displacement.

    max_depth : float
        Maximum allowed fractional transit depth.

    Returns
    -------
    dict
        Fitted transit parameters and diagnostics.
    """

    # ------------------------------------------------------------
    # Validate parameters.
    # ------------------------------------------------------------

    numeric_parameters = [
        predicted_centre_BTJD,
        duration_hours,
        window_hours,
        ingress_hours,
        max_centre_shift_hours,
        max_depth
    ]

    if not np.isfinite(numeric_parameters).all():
        raise ValueError("Transit fitting parameters must be finite.")

    if duration_hours <= 0:
        raise ValueError("duration_hours must be positive.")

    if ingress_hours <= 0 or ingress_hours >= duration_hours / 2:
        raise ValueError(
            "Ingress duration must be positive and less than "
            "half the total transit duration."
        )

    if window_hours <= duration_hours / 2 + max_centre_shift_hours:
        raise ValueError(
            "Fitting window is too small for the permitted "
            "transit midpoint displacement."
        )

    if max_centre_shift_hours <= 0:
        raise ValueError("Maximum centre shift must be positive.")

    if max_depth <= 0 or max_depth >= 1:
        raise ValueError("max_depth must be between zero and one.")

    if not isinstance(lightcurve, pd.DataFrame):
        raise TypeError("lightcurve must be a pandas DataFrame.")

    if lightcurve.empty:
        raise ValueError("Input lightcurve is empty.")

    required_columns = [
        time_column,
        flux_column
    ]

    if error_column is not None:
        required_columns.append(error_column)

    if sector is not None:
        required_columns.append(sector_column)

    missing = [
        column
        for column in required_columns
        if column not in lightcurve.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # ------------------------------------------------------------
    # Select the appropriate sector and time window.
    # ------------------------------------------------------------

    time_values = pd.to_numeric(
        lightcurve[time_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    flux_values = pd.to_numeric(
        lightcurve[flux_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    relative_hours = (
        time_values - predicted_centre_BTJD
    ) * 24.0

    selection = (
        np.isfinite(time_values)
        & np.isfinite(flux_values)
        & (np.abs(relative_hours) <= window_hours)
    )

    if sector is not None:

        sector_values = pd.to_numeric(
            lightcurve[sector_column],
            errors="coerce"
        ).to_numpy(dtype=float)

        selection &= sector_values == int(sector)

    if error_column is not None:

        error_values = pd.to_numeric(
            lightcurve[error_column],
            errors="coerce"
        ).to_numpy(dtype=float)

        selection &= (
            np.isfinite(error_values)
            & (error_values > 0)
        )

    time_values = time_values[selection]
    flux_values = flux_values[selection]
    relative_hours = relative_hours[selection]

    if error_column is not None:
        error_values = error_values[selection]

    number_of_points = len(time_values)

    if number_of_points < 20:
        raise ValueError(
            f"Only {number_of_points} observations available. "
            "At least 20 are required."
        )

    # Keep points in chronological order.
    order = np.argsort(time_values)

    time_values = time_values[order]
    flux_values = flux_values[order]
    relative_hours = relative_hours[order]

    if error_column is not None:
        error_values = error_values[order]

    if not np.isfinite(flux_values).all():
        raise ValueError("Flux contains invalid values.")

    # ------------------------------------------------------------
    # Initial baseline estimate.
    # ------------------------------------------------------------

    half_duration = duration_hours / 2.0

    outside_transit = (
        np.abs(relative_hours) > half_duration + 0.20
    )

    left_baseline = outside_transit & (relative_hours < 0)
    right_baseline = outside_transit & (relative_hours > 0)

    if np.sum(left_baseline) < 3 or np.sum(right_baseline) < 3:
        raise ValueError(
            "Insufficient out-of-transit observations on both "
            "sides of the predicted event."
        )

    baseline_estimate = float(
        np.median(flux_values[outside_transit])
    )

    if not np.isfinite(baseline_estimate) or baseline_estimate <= 0:
        raise ValueError("Invalid local baseline estimate.")

    if not 0.5 <= baseline_estimate <= 1.5:
        raise ValueError(
            "The selected flux does not appear to be normalized "
            "around unity. Use normalized_flux."
        )

    # Initial depth estimate.
    initial_depth = max(
        baseline_estimate - float(np.min(flux_values)),
        0.00001
    )

    initial_depth = min(
        initial_depth,
        max_depth * 0.8
    )

    # ------------------------------------------------------------
    # Define measurement uncertainties.
    # ------------------------------------------------------------

    if error_column is not None:

        sigma = error_values.copy()

        if not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("Invalid flux uncertainties.")

    else:

        # Estimate a robust scatter using first differences.
        differences = np.diff(flux_values)

        if len(differences) > 0:

            difference_median = np.median(differences)

            robust_scatter = (
                1.4826
                * np.median(
                    np.abs(differences - difference_median)
                )
                / np.sqrt(2.0)
            )

        else:
            robust_scatter = 0.0

        if not np.isfinite(robust_scatter) or robust_scatter <= 0:
            robust_scatter = np.std(flux_values)

        if not np.isfinite(robust_scatter) or robust_scatter <= 0:
            raise ValueError("Could not estimate measurement noise.")

        sigma = np.full(
            number_of_points,
            robust_scatter,
            dtype=float
        )

    # ------------------------------------------------------------
    # Transit model.
    #
    # Parameters:
    # 0 = baseline level
    # 1 = baseline slope per hour
    # 2 = transit depth
    # 3 = midpoint displacement in hours
    # ------------------------------------------------------------

    def model(parameters):

        baseline, slope, depth, midpoint_shift = parameters

        shape = trapezoid_transit_shape(
            time_hours=relative_hours,
            midpoint_offset_hours=midpoint_shift,
            duration_hours=duration_hours,
            ingress_hours=ingress_hours
        )

        local_baseline = (
            baseline + slope * relative_hours
        )

        return local_baseline - depth * shape

    def residuals(parameters):

        predicted_flux = model(parameters)

        return (
            predicted_flux - flux_values
        ) / sigma

    # ------------------------------------------------------------
    # Initial parameters and fitting bounds.
    # ------------------------------------------------------------

    initial_parameters = np.array([
        baseline_estimate,
        0.0,
        initial_depth,
        0.0
    ])

    lower_bounds = np.array([
        baseline_estimate - 0.05,
        -0.01,
        0.0,
        -max_centre_shift_hours
    ])

    upper_bounds = np.array([
        baseline_estimate + 0.05,
        0.01,
        max_depth,
        max_centre_shift_hours
    ])

    # ------------------------------------------------------------
    # Run least-squares optimisation.
    # ------------------------------------------------------------

    fit = least_squares(
        residuals,
        x0=initial_parameters,
        bounds=(lower_bounds, upper_bounds),
        method="trf",
        loss="soft_l1",
        f_scale=2.5,
        max_nfev=5000
    )

    if not fit.success:
        raise RuntimeError(
            f"Transit optimisation failed: {fit.message}"
        )

    baseline, slope, depth, midpoint_shift = fit.x

    if depth <= 0:
        raise RuntimeError(
            "Fitted transit depth is zero. "
            "A measurable transit was not identified."
        )

    # ------------------------------------------------------------
    # Estimate parameter uncertainties.
    #
    # These are approximate covariance-based errors.
    # They are not calibrated timing uncertainties.
    # ------------------------------------------------------------

    degrees_of_freedom = number_of_points - len(fit.x)

    chi_square = float(
        np.sum(fit.fun ** 2)
    )

    reduced_chi_square = (
        chi_square / degrees_of_freedom
        if degrees_of_freedom > 0
        else np.nan
    )

    try:

        covariance = np.linalg.pinv(
            fit.jac.T @ fit.jac
        )

        covariance *= max(
            1.0,
            reduced_chi_square
        )

        parameter_errors = np.sqrt(
            np.maximum(
                np.diag(covariance),
                0.0
            )
        )

        depth_error = float(parameter_errors[2])
        midpoint_error_hours = float(parameter_errors[3])

    except (ValueError, np.linalg.LinAlgError):
        depth_error = np.nan
        midpoint_error_hours = np.nan

    # ------------------------------------------------------------
    # Calculate final measurements.
    # ------------------------------------------------------------

    fitted_centre = (
        predicted_centre_BTJD
        + midpoint_shift / 24.0
    )

    midpoint_offset_minutes = midpoint_shift * 60.0

    midpoint_uncertainty_minutes = (
        midpoint_error_hours * 60.0
    )

    depth_ppm = depth * 1_000_000.0

    depth_uncertainty_ppm = (
        depth_error * 1_000_000.0
    )

    final_shape = trapezoid_transit_shape(
        time_hours=relative_hours,
        midpoint_offset_hours=midpoint_shift,
        duration_hours=duration_hours,
        ingress_hours=ingress_hours
    )

    in_transit_count = int(
        np.sum(final_shape > 0)
    )

    # ------------------------------------------------------------
    # Return structured results.
    # ------------------------------------------------------------

    return {
        "sector": int(sector) if sector is not None else None,
        "predicted_centre_BTJD": float(predicted_centre_BTJD),
        "fitted_centre_BTJD": float(fitted_centre),
        "midpoint_offset_minutes": float(midpoint_offset_minutes),
        "midpoint_uncertainty_minutes": float(
            midpoint_uncertainty_minutes
        ),
        "depth_ppm": float(depth_ppm),
        "depth_uncertainty_ppm": float(
            depth_uncertainty_ppm
        ),
        "duration_hours": float(duration_hours),
        "ingress_hours": float(ingress_hours),
        "baseline": float(baseline),
        "baseline_slope_per_hour": float(slope),
        "observations_used": int(number_of_points),
        "in_transit_observations": in_transit_count,
        "chi_square": chi_square,
        "degrees_of_freedom": int(degrees_of_freedom),
        "reduced_chi_square": float(reduced_chi_square),
        "fit_success": bool(fit.success),
        "fit_message": str(fit.message)
    }


# ================================================================
# 3. MODULE INFORMATION
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ASTRA-AI: TRANSIT MEASUREMENT MODULE")
    print("=" * 70)

    print("Available functions:")
    print("1. fit_transit_midpoint()")
    print("2. trapezoid_transit_shape() [internal]")

    print("\nModel: Trapezoidal transit")
    print("Optimisation: SciPy least_squares")
    print("Baseline: Local linear model")

    print("\nModule imported and executed successfully.")
    print("=" * 70)
