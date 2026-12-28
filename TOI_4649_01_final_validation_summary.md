# ASTRA-AI — TOI 4649.01 Transit Validation Summary

**Target:** TOI 4649.01  
**TIC ID:** 404713783  
**Catalogue disposition:** PC (Planet Candidate)  
**Mission/data product:** TESS SPOC 2-minute PDCSAP light curves  
**Sectors analysed:** 42, 43, 70 and 71  
**Status:** Transit-window measurements, pixel diagnostics, sector-pair BLS searches and a preliminary midpoint/ephemeris analysis completed. This is a candidate assessment, not an independent planet confirmation.

## 1. Objective and data

The purpose of this analysis was to assess whether the TESS light curves contain repeated, transit-like dimming near the catalogue ephemeris for TOI 4649.01, and to record the supporting checks and their limitations.

The catalogue reference parameters used for the initial event search were:

| Parameter | Value |
|---|---:|
| Period | 15.0758735 days |
| Epoch supplied to the analysis | BJD 2460233.687026 |
| Corresponding BTJD value used | 3233.687026 |
| Transit duration | 3.502 hours |
| Catalogue transit depth | 645 ppm |

Four SPOC 2-minute light curves were analysed. After finite-value, positive-flux and `QUALITY == 0` filtering, the combined file contained 57,536 observations. The four sectors were analysed separately before their relevant observations were combined.

### Time system

The inspected SPOC FITS header reported:

- `TIMESYS = TDB`
- `BJDREFI = 2457000`
- `BJDREFF = 0.0`

Thus, for these SPOC files, `BJD_TDB = TIME + 2457000`, or equivalently `BTJD = BJD_TDB - 2457000`.

**Outstanding qualification:** the time-standard field associated with the catalogue epoch itself (for example, the relevant `pl_tsystemref` value) has not yet been independently verified from the exact catalogue row. Therefore, comparisons to the catalogue epoch are conditional on that epoch being on the same TDB reference. Do not present the catalogue-to-observed timing offsets as a definitive absolute timing discrepancy until this is checked.

## 2. Six predicted transit events and measured depths

Six catalogue-ephemeris event windows fell within the available observations:

| Sector | Cycle number | Predicted centre (BTJD) |
|---:|---:|---:|
| 42 | -52 | 2449.7416040 |
| 42 | -51 | 2464.8174775 |
| 43 | -50 | 2479.8933510 |
| 43 | -49 | 2494.9692245 |
| 70 | -1 | 3218.6111525 |
| 71 | 1 | 3248.7628995 |

These are six predicted event windows, not six independently discovered transit events. The light curves were examined around the predicted centres.

The earlier local-baseline/median measurements were:

| Sector | Cycle | Measured depth (ppm) | Reported uncertainty (ppm) |
|---:|---:|---:|---:|
| 42 | -52 | 645 | 113 |
| 42 | -51 | 849 | 119 |
| 43 | -50 | 474 | 118 |
| 43 | -49 | 685 | 112 |
| 70 | -1 | 611 | 116 |
| 71 | 1 | 553 | 116 |

The combined weighted depth was **636 ± 47 ppm**, compared with the catalogue depth of 645 ppm. The individual events show scatter, so the combined value should not be interpreted as proof that each transit has an identical depth.

## 3. Odd/even and secondary-eclipse checks

### Odd/even depth comparison

| Group | Depth |
|---|---:|
| Odd events | 673 ± 58 ppm |
| Even events | 563 ± 81 ppm |

The difference was 110 ± 99.6 ppm, approximately **1.1σ**. This is consistent within the reported uncertainties, but the even group contains only two events. The test therefore has limited statistical power and does not exclude all eclipsing-binary scenarios.

### Secondary-eclipse search

At orbital phase 0.5, the measured signal was **22 ± 54 ppm**, approximately 0.4σ from zero. No significant secondary dip was detected in the tested window. The approximate 3σ upper bound was 184 ppm.

This check assumes a circular-orbit phase convention for the expected secondary eclipse. An eccentric orbit can shift the secondary eclipse away from phase 0.5, so this is not a universal exclusion of a secondary eclipse.

## 4. Control windows

The control-window measurements were made at epochs where no transit was predicted. None of the 66 tested control windows produced a dip as deep as the target transit signal (0/66). This supports the interpretation that the dips are associated with the predicted event windows, but the controls are not an independent statistical validation sample and do not establish a false-alarm probability by themselves.

## 5. Difference-image screening

The measured difference-image centroid offsets were:

| Sector | Offset |
|---:|---:|
| 42 | 2.3 arcsec |
| 43 | 4.8 arcsec |
| 70 | 2.2 arcsec |
| 71 | 14.1 arcsec |

Sector 71 has the largest offset and is less conclusive than the other sectors. These measurements do not completely rule out contamination or a nearby eclipsing source. The pixel-based screening should therefore be described as supporting evidence with a sector-dependent limitation, not as a complete blend exclusion.

## 6. Independent sector-pair BLS searches

The BLS search was performed separately on the two observing campaigns rather than treating the approximately 700-day gap as continuous coverage.

### Pair A — Sectors 42 + 43

- 26,752 observations; baseline 50.6753 days.
- Search range: 1–30 days.
- 29,790 trial periods; frequency spacing 0.0000324508 cycles/day.
- Strongest broad-search peak: **6.17076198 days**, depth 398.39 ppm, duration 6 hours, SNR 11.33, log-likelihood 66.8721.
- Best local peak in the catalogue-period region: **15.080374 days**, depth 593.47 ppm, duration 4 hours, SNR 11.42, log-likelihood 66.397.

### Pair B — Sectors 70 + 71

- 30,784 observations; baseline 50.6119 days.
- Search range: 1–30 days.
- 29,715 trial periods; frequency spacing 0.0000325322 cycles/day.
- Strongest broad-search peak: **14.43273152 days**, depth 720.57 ppm, duration 3.6 hours, SNR 9.02, log-likelihood 40.9373.
- Best local peak in the catalogue-period region: **15.221374 days**, depth 460.37 ppm, duration 6 hours, SNR 7.72, log-likelihood 30.115.

**BLS conclusion:** the sector-pair searches are inconclusive. Their strongest broad-search periods differ, and neither pair independently establishes the catalogue period. The six-window analysis used the catalogue ephemeris as a reference; it should not be described as an independent BLS confirmation of the 15.0758735-day period.

## 7. Fitted event midpoints

A simplified trapezoidal model was fitted to each local event window. The fit allowed the midpoint to move within ±3 hours of the catalogue-predicted centre. The resulting estimates were:

| Sector | Cycle | Predicted centre (BTJD) | Fitted centre (BTJD) | Offset (minutes) | Approx. uncertainty (minutes) | Fitted depth (ppm) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | -52 | 2449.74160400 | 2449.72833558 | -19.11 | 10.53 | 647.99 |
| 42 | -51 | 2464.81747750 | 2464.80454364 | -18.62 | 7.73 | 903.98 |
| 43 | -50 | 2479.89335100 | 2479.90620652 | +18.51 | 15.52 | 478.19 |
| 43 | -49 | 2494.96922450 | 2494.96872969 | -0.71 | 11.51 | 613.11 |
| 70 | -1 | 3218.61115250 | 3218.59581242 | -22.09 | 12.24 | 565.92 |
| 71 | 1 | 3248.76289950 | 3248.76349851 | +0.86 | 12.09 | 549.04 |

All six optimisations returned `SUCCESS`, meaning the numerical solver converged without reaching the imposed midpoint-shift boundary. This does not establish that the simplified model is an adequate physical transit model.

The midpoint uncertainties are approximate covariance-based errors from the fitted trapezoidal model. They do not fully account for time-correlated noise, stellar variability, detrending choices, finite integration effects or transit-model mismatch. The fitted depths also differ from the earlier median-in-window depths because the two methods estimate depth differently.

## 8. Weighted linear ephemeris and O−C analysis

A weighted linear fit to the six fitted midpoints, using the cycle numbers shown above and the approximate midpoint uncertainties, produced:

| Parameter | Result |
|---|---:|
| Fitted cycle-zero midpoint, T0 | 3233.68026603 BTJD |
| Formal T0 uncertainty | 0.00596729 days |
| Fitted period, P | 15.0758946295 days |
| Formal period uncertainty | 0.0001371876 days |
| Diagnostic period uncertainty scaled by √(reduced χ²) | 0.0001908542 days |
| Chi-square | 7.7417 |
| Degrees of freedom | 4 |
| Reduced chi-square | 1.9354 |
| RMS O−C about fitted linear ephemeris | 15.14 minutes |
| Maximum absolute O−C | 29.77 minutes, cycle -50 |

The fitted period differs from the catalogue period by approximately **1.83 seconds**. The largest residual is approximately **1.92σ** using the approximate event timing uncertainty.

The O−C residuals relative to the fitted linear ephemeris were:

| Sector | Cycle | O−C (minutes) | Approx. uncertainty (minutes) | Residual / uncertainty |
|---:|---:|---:|---:|---:|
| 42 | -52 | -7.79 | 10.53 | -0.74σ |
| 42 | -51 | -7.34 | 7.73 | -0.95σ |
| 43 | -50 | +29.77 | 15.52 | +1.92σ |
| 43 | -49 | +10.51 | 11.51 | +0.91σ |
| 70 | -1 | -12.32 | 12.24 | -1.01σ |
| 71 | 1 | +10.57 | 12.09 | +0.87σ |

**Interpretation:** the six fitted times are broadly compatible with a single linear ephemeris at the level of these approximate uncertainties. The reduced chi-square above 1 and the 15.14-minute RMS indicate non-negligible scatter. With only six events and approximate timing errors, this is not sufficient to claim or rule out transit-timing variations. More precise transit modelling and additional epochs would be needed.

## 9. Overall assessment and limitations

The analysis identifies repeated, transit-like dimming in all six catalogue-predicted event windows. The combined median-based depth is close to the catalogue depth. The odd/even comparison and the tested phase-0.5 secondary-eclipse window show no significant discrepancy, and the control windows did not produce dips as deep as the target events.

However:

1. The sector-pair BLS searches are inconclusive and do not independently establish the catalogue period.
2. The six events were selected using the catalogue ephemeris; their presence in those windows is not an independent blind-period detection.
3. The simplified trapezoidal midpoint fits and their covariance-based uncertainties are preliminary.
4. The catalogue epoch's time-standard reference still needs confirmation against the SPOC TDB time system.
5. Sector 71's 14.1-arcsec difference-image offset is less conclusive; contamination is not completely excluded.
6. The odd/even sample is small, and the secondary-eclipse check assumes the phase-0.5 expectation for a circular orbit.
7. The catalogue disposition remains PC (Planet Candidate).

**Conclusion:** TOI 4649.01 shows a coherent set of transit-like signals consistent with the current candidate ephemeris at the level of the available checks. The analysis is supportive candidate vetting, not independent confirmation of a planet.

## 10. Reproducibility outputs

The relevant working outputs are stored under:

`05_Lightcurve_Analysis/transit_verification/`

Key files include:

- `combined_spoc_lightcurve.csv`
- `predicted_transit_centres.csv`
- `transit_event_measurements.csv`
- `midpoint_fitting/transit_midpoint_fit_results.csv`
- `midpoint_fitting/ephemeris_analysis/transit_oc_residuals.csv`
- `midpoint_fitting/ephemeris_analysis/linear_ephemeris_summary.json`
- `midpoint_fitting/ephemeris_analysis/plots/oc_catalogue_ephemeris.png`
- `midpoint_fitting/ephemeris_analysis/plots/oc_linear_ephemeris.png`
- `sector_pair_bls/sector_pair_bls_summary.csv`

The final report should also retain the individual transit plots, sector-pair BLS plots, difference-image screening output and TPF images used for the qualitative checks.
