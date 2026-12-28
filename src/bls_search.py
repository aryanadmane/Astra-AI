
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from astropy.timeseries import BoxLeastSquares


def run_bls_search(
    time,
    flux,
    durations_days,
    minimum_period_days: float,
    maximum_period_days: float,
    flux_error=None,
    frequency_factor: float = 20.0,
    oversample: int = 5,
    minimum_n_transit: int = 2,
    method: str = "fast",
    top_n_peaks: int = 50,
    max_trial_periods: int = 150000,
):
    """
    Optimized ASTRA-AI Box Least Squares search.

    Optimizations:
        1. Explicitly construct the period grid using autoperiod().
        2. Use a configurable frequency_factor to reduce trial periods.
        3. Use Astropy's optimized Cython 'fast' method.
        4. Rank only the top N periodogram peaks.
        5. Validate data and protect against excessive period grids.

    Inputs:
        time: Observation times in days.
        flux: Normalized flux or detrended residuals.
        durations_days: Transit durations to test, in days.
        minimum_period_days: Minimum search period.
        maximum_period_days: Maximum search period.
        flux_error: Optional flux uncertainties.
        frequency_factor: Larger values produce a coarser period grid.
        oversample: Phase-resolution parameter.
        minimum_n_transit: Minimum transit-count heuristic.
        method: 'fast' or 'slow'.
        top_n_peaks: Number of highest-power peaks to retain.
        max_trial_periods: Maximum permitted trial-period count.

    Returns:
        Dictionary containing:
            periodogram
            best
            ranked_peaks
            warning
            n_observations
            time_baseline_days
            n_trial_periods
            frequency_spacing
    """

    # ------------------------------------------------------------
    # 1. Convert inputs
    # ------------------------------------------------------------

    time = np.asarray(time, dtype=float)
    flux = np.asarray(flux, dtype=float)

    durations = np.asarray(
        durations_days,
        dtype=float
    )

    if time.ndim != 1 or flux.ndim != 1:
        raise ValueError(
            "time and flux must be one-dimensional."
        )

    if len(time) != len(flux):
        raise ValueError(
            "time and flux must have equal lengths."
        )

    if len(time) < 20:
        raise ValueError(
            "At least 20 observations are required."
        )

    if not (
        np.isfinite(time).all()
        and np.isfinite(flux).all()
    ):
        raise ValueError(
            "time and flux must contain only finite values."
        )

    # ------------------------------------------------------------
    # 2. Validate uncertainties
    # ------------------------------------------------------------

    dy = None

    if flux_error is not None:

        dy = np.asarray(
            flux_error,
            dtype=float
        )

        if dy.shape != flux.shape:
            raise ValueError(
                "flux_error must match the flux array."
            )

        if not np.isfinite(dy).all():
            raise ValueError(
                "flux_error contains non-finite values."
            )

        if np.any(dy <= 0):
            raise ValueError(
                "All flux uncertainties must be positive."
            )

    # ------------------------------------------------------------
    # 3. Sort observations
    # ------------------------------------------------------------

    if np.any(np.diff(time) <= 0):

        order = np.argsort(
            time,
            kind="stable"
        )

        time = time[order]
        flux = flux[order]

        if dy is not None:
            dy = dy[order]

        if np.any(np.diff(time) <= 0):
            raise ValueError(
                "Time values must be unique."
            )

    # ------------------------------------------------------------
    # 4. Validate durations and search configuration
    # ------------------------------------------------------------

    if (
        durations.ndim != 1
        or len(durations) == 0
        or not np.isfinite(durations).all()
    ):
        raise ValueError(
            "durations_days must be a non-empty finite array."
        )

    if np.any(durations <= 0):
        raise ValueError(
            "Transit durations must be positive."
        )

    durations = np.unique(durations)

    if minimum_period_days <= 0:
        raise ValueError(
            "Minimum period must be positive."
        )

    if maximum_period_days <= minimum_period_days:
        raise ValueError(
            "Maximum period must exceed minimum period."
        )

    if np.max(durations) >= minimum_period_days:
        raise ValueError(
            "Transit durations must be shorter than "
            "the minimum search period."
        )

    if frequency_factor <= 0:
        raise ValueError(
            "frequency_factor must be positive."
        )

    if not isinstance(oversample, (int, np.integer)) or oversample < 1:
        raise ValueError(
            "oversample must be a positive integer."
        )

    if minimum_n_transit < 1:
        raise ValueError(
            "minimum_n_transit must be at least one."
        )

    if method not in ("fast", "slow"):
        raise ValueError(
            "method must be 'fast' or 'slow'."
        )

    if top_n_peaks < 1:
        raise ValueError(
            "top_n_peaks must be positive."
        )

    if max_trial_periods < 1:
        raise ValueError(
            "max_trial_periods must be positive."
        )

    # ------------------------------------------------------------
    # 5. Calculate baseline and expected grid size
    # ------------------------------------------------------------

    baseline = float(
        np.ptp(time)
    )

    if baseline <= 0:
        raise ValueError(
            "Time baseline must be positive."
        )

    min_duration = float(
        np.min(durations)
    )

    frequency_spacing = (
        frequency_factor
        * min_duration
        / baseline**2
    )

    frequency_range = (
        1.0 / minimum_period_days
        - 1.0 / maximum_period_days
    )

    estimated_periods = int(
        np.ceil(frequency_range / frequency_spacing)
    ) + 1

    print(
        "\nASTRA-AI BLS SEARCH",
        flush=True
    )

    print(
        f"Observations: {len(time):,}",
        flush=True
    )

    print(
        f"Time baseline: {baseline:.3f} days",
        flush=True
    )

    print(
        f"Durations tested: {len(durations)}",
        flush=True
    )

    print(
        f"Estimated trial periods: {estimated_periods:,}",
        flush=True
    )

    print(
        f"Frequency factor: {frequency_factor}",
        flush=True
    )

    print(
        f"Method: {method}",
        flush=True
    )

    if estimated_periods > max_trial_periods:

        raise ValueError(
            f"Estimated period grid ({estimated_periods:,}) exceeds "
            f"the configured limit ({max_trial_periods:,}). "
            "Increase frequency_factor or increase max_trial_periods "
            "after reviewing the computational cost."
        )

    # ------------------------------------------------------------
    # 6. Initialize Astropy BLS
    # ------------------------------------------------------------

    bls = BoxLeastSquares(
        time,
        flux,
        dy=dy
    )

    # ------------------------------------------------------------
    # 7. Construct controlled frequency grid
    # ------------------------------------------------------------

    print(
        "Constructing controlled period grid...",
        flush=True
    )

    periods = bls.autoperiod(
        durations,
        minimum_period=minimum_period_days,
        maximum_period=maximum_period_days,
        minimum_n_transit=minimum_n_transit,
        frequency_factor=frequency_factor,
    )

    periods = np.asarray(
        periods,
        dtype=float
    )

    if len(periods) > max_trial_periods:

        raise ValueError(
            f"Actual period grid contains {len(periods):,} points, "
            f"exceeding the configured limit."
        )

    print(
        f"Actual trial periods: {len(periods):,}",
        flush=True
    )

    # ------------------------------------------------------------
    # 8. Run optimized BLS
    # ------------------------------------------------------------

    print(
        "Executing Astropy BLS fast method...",
        flush=True
    )

    periodogram = bls.power(
        periods,
        durations,
        objective="likelihood",
        method=method,
        oversample=oversample,
    )

    print(
        "BLS calculation completed.",
        flush=True
    )

    # ------------------------------------------------------------
    # 9. Extract periodogram arrays
    # ------------------------------------------------------------

    power = np.asarray(
        periodogram.power,
        dtype=float
    )

    finite_indices = np.flatnonzero(
        np.isfinite(power)
    )

    if len(finite_indices) == 0:
        raise RuntimeError(
            "BLS returned no finite periodogram power values."
        )

    best_index = int(
        finite_indices[
            np.argmax(power[finite_indices])
        ]
    )

    def get_array(name):

        return np.asarray(
            getattr(periodogram, name),
            dtype=float
        )

    period_values = get_array("period")
    duration_values = get_array("duration")
    transit_times = get_array("transit_time")
    depths = get_array("depth")
    depth_errors = get_array("depth_err")

    # ------------------------------------------------------------
    # 10. Best peak
    # ------------------------------------------------------------

    best = {
        "period_days": float(
            period_values[best_index]
        ),

        "power": float(
            power[best_index]
        ),

        "duration_days": float(
            duration_values[best_index]
        ),

        "transit_time": float(
            transit_times[best_index]
        ),

        "depth": float(
            depths[best_index]
        ),

        "depth_error": float(
            depth_errors[best_index]
        ),
    }

    best["depth_ppm"] = (
        best["depth"] * 1e6
    )

    best["duration_hours"] = (
        best["duration_days"] * 24.0
    )

    best["time_baseline_days"] = baseline

    best["approximate_transit_count_at_best_period"] = int(
        np.floor(
            baseline / best["period_days"]
        )
    )

    # ------------------------------------------------------------
    # 11. Extract only the top N peaks
    # ------------------------------------------------------------

    number_to_keep = min(
        top_n_peaks,
        len(finite_indices)
    )

    if number_to_keep < len(finite_indices):

        local_indices = np.argpartition(
            power[finite_indices],
            -number_to_keep
        )[-number_to_keep:]

        selected_indices = finite_indices[
            local_indices
        ]

    else:
        selected_indices = finite_indices

    selected_indices = selected_indices[
        np.argsort(
            power[selected_indices]
        )[::-1]
    ]

    ranked = pd.DataFrame({
        "period_days": period_values[selected_indices],
        "power": power[selected_indices],
        "duration_days": duration_values[selected_indices],
        "transit_time": transit_times[selected_indices],
        "depth": depths[selected_indices],
        "depth_error": depth_errors[selected_indices],
    })

    ranked["depth_ppm"] = (
        ranked["depth"] * 1e6
    )

    ranked["duration_hours"] = (
        ranked["duration_days"] * 24.0
    )

    # ------------------------------------------------------------
    # 12. Warnings
    # ------------------------------------------------------------

    warning = None

    if baseline / maximum_period_days < 2:

        warning = (
            "The time baseline covers fewer than two cycles "
            "at the maximum searched period."
        )

    if frequency_factor > 1:

        grid_warning = (
            "A coarser-than-default frequency grid was used. "
            "Refine candidate periods with a finer grid before "
            "making final scientific claims."
        )

        warning = (
            grid_warning
            if warning is None
            else warning + " " + grid_warning
        )

    if method == "slow":

        warnings.warn(
            "The slow BLS implementation is not recommended "
            "for large datasets.",
            RuntimeWarning
        )

    # ------------------------------------------------------------
    # 13. Return results
    # ------------------------------------------------------------

    return {
        "periodogram": periodogram,
        "best": best,
        "ranked_peaks": ranked,
        "warning": warning,
        "n_observations": int(len(time)),
        "time_baseline_days": baseline,
        "n_trial_periods": int(len(periods)),
        "frequency_spacing": float(frequency_spacing),
        "frequency_factor": float(frequency_factor),
        "oversample": int(oversample),
        "method": method,
        "ranked_peaks_truncated": (
            len(selected_indices) < len(finite_indices)
        ),
    }


def save_bls_results(result: dict, output_csv) -> None:
    """
    Save the retained highest-power BLS peaks to CSV.
    """

    result["ranked_peaks"].to_csv(
        output_csv,
        index=False
    )
