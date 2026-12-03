# Marine IGUANA: corrected 10–20 s surface-wave inversion

The corrected inversion is saved separately from the first exploratory result:

`downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/`

The original four-pole Butterworth observation filter admitted strong approximately 9 s noise and understated long-period station availability. The corrected run starts from calibrated, **unfiltered** vertical and transverse velocity, and applies one strict zero-phase FFT-domain multiplier to both observations and every synthetic basis trace. Its four frequency corners are 0.050, 0.055, 0.095, and 0.100 Hz: zero outside the advertised 10–20 s band, raised-cosine transitions inside the band, and unit gain in the central passband. It does not apply the earlier Butterworth filter a second time.

The forward audit identified an additional amplitude-calibration error: PyFK’s native `filter` parameter defines a high-pass transition, not a bandpass. The earlier 0.002/0.4 Hz setting attenuated and reshaped 10–20 s Green’s functions. The corrected native transition is 0.002/0.004 Hz, below the inversion band; its effect is checked against zero native high-pass. This affects fitted moment and magnitude as well as waveform shape. Phase lags now sample the complete filtered synthetic context rather than padding cropped window edges with zeros.

The frozen input selection comes from:

`downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/band_comparison_10-30s/spectral_check/10-20s/selection.json`

That manifest retains 35 Rayleigh Z and 10 Love T windows at 36 stations. The primary fit uses every passing window. RMS SNR is at least 3 against −600 to −120 s pre-event noise, with the original provisional group-speed windows (Rayleigh 2–4 km/s; Love 2.5–4.5 km/s), padded by 20 s. G28/G39 transverse windows remain excluded following the user's review of late energy. The sensitivity tests may also use a subset requiring an SNR pass against each half of the noise window; the all-passing selection remains the primary result.

Every receiver has an individual great-circle path-averaged CRUST1.0 layered profile and separate PyFK Green's functions. Water is retained as an acoustic layer. The receiver lies 10⁻⁶ km below the modeled mean seafloor on its solid side. Actual OBS depths, modeled depths, and their difference are saved. Profiles retain CRUST1.0 uppermost mantle above a global ak135-f continuation below 60 km. These station-specific layered approximations do not perform full 3D propagation or resolve bathymetry and the volcanic edifice below CRUST1.0's native 1° cells.

The input is physical velocity in m/s, corrected for instrument response and OBSIC horizontal orientation. No tilt, compliance, or pressure subtraction is used. The forward source is an impulsive double couple; a single positive scalar moment is fitted jointly. Station energy weights preserve relative Z/T amplitudes at each station while balancing total energy among stations. There are no separately fitted station gains. For each candidate tensor, PyFocal selects each phase delay by maximum signed waveform correlation within its bounds, then fits one positive scalar moment by weighted squared error. Reported variance reduction evaluates the candidate at those correlation-selected lags.

The primary is explicitly the trial at the independently relocated depth, not the maximum across tested depths. The report also identifies the highest-VR tested fixed-depth scenario and any depth/faulting-family tradeoff.

The primary `joint_5s` case permits an independent synthetic delay of at most ±5 s per phase window, at fixed relocated depth 7.884478 km below sea level. Absolute-time, ±10 s, phase-only, alternate fixed-depth, and station-omission cases are recorded separately when run. Timing allowances and source radiation are coupled, so interpret the mechanism together with those checks rather than only its highest variance reduction.

From the repository root, in an environment with the working compiled PyFK extension:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts .condaenv/bin/python scripts/run_marine_iguana_corrected.py --workers 3 --diagnostics --jackknife --depths 6,10,12
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts .condaenv/bin/python scripts/report_marine_iguana_corrected.py
```

The driver reuses saved calibrated inputs and CRUST1.0 data. Native files `crust1.bnds`, `crust1.vp`, `crust1.vs`, and `crust1.rho` must be discoverable locally, including through `PYFOCAL_CRUST1_DATA`. The report script only reads saved inversion products and does not recalculate the source or Green's functions.

The report writes a compact primary/competing-mechanism comparison, a primary beachball with both equivalent nodal planes, a distance-ordered 0–300 s fitted section, six-station pages in physical velocity, sensitivity diagnostics, CSV/JSON summaries, and a runtime/hash manifest. Each section's observed/synthetic pair has a shared display divisor. The paginated fits use physical nm/s and a common amplitude axis for each observed/synthetic pair, preserving amplitude mismatches. Each station row uses the union of its fitted Z/T windows plus 10 s padding, with identical time limits for Z and T; only fitted support is displayed. The reporter checks that the fitted station/component set equals the copied gate and reconstructs the primary weighted variance reduction independently from per-window energies and residuals.

The report also compares the strongest saved candidate from the opposite dip-slip branch under the same primary data/model/timing assumptions. The candidate comes directly from `joint_5s/grid_search.json`; it is not a new fit or a confidence interval. Its numerical objective gap is important alongside the between-case sensitivity checks.

Read the [saved corrected result](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/report.md) for the actual fitted mechanism, all available diagnostics, and limitations. The old trial (25°/70°/−40°, Mw 4.60, approximately 55% weighted VR) used a different filter and a smaller selected data set; its VR is not directly comparable with the corrected result, and the forward-filter correction also changes its moment calibration.
