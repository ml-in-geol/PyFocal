# Marine IGUANA 10–20 s surface-wave workflow

**Superseded result (2026-10-23):** The [corrected 10–20 s inversion](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/report.md) is complete, using 35 Rayleigh Z and 10 Love T windows at 36 stations. See the [corrected workflow](marine_iguana_corrected_inversion.md) for reproduction. It fixes the observed-band noise leakage, native PyFK high-pass amplitude calibration, and cropped-window lag handling. The earlier result below is retained for historical audit; its mechanism and Mw are superseded by the corrected analysis and its documented source ambiguity.

This event-specific workflow adds vertical Rayleigh-window SNR selection to the existing transverse Love-window screen, then runs PyFocal double-couple waveform inversions using a separate CRUST1.0 path average and Green’s functions for each passing receiver. The current target is the locally relocated 2024-03-02 Fernandina event `us7000m3wt`.

Use a Python environment with NumPy, SciPy, ObsPy, Matplotlib, and working compiled PyFK. This checkout uses `.condaenv/bin/python`. The native CRUST1.0 grids `crust1.bnds`, `crust1.vp`, `crust1.vs`, and `crust1.rho` must be installed; set `PYFOCAL_CRUST1_DATA` if they are outside the locations discovered by `pyfocal.services.path_models.discover_crust1_directory`. Existing event downloads provide LHZ/LH1/LH2 waveforms, response metadata, and published OBSIC horizontal orientations.

From the repository root:

```bash
PYTHONPATH=src:scripts .condaenv/bin/python scripts/run_marine_iguana_surface_inversion.py --prepare --diagnostics --jackknife
PYTHONPATH=src:scripts .condaenv/bin/python scripts/marine_iguana_common_time.py
PYTHONPATH=src:scripts .condaenv/bin/python scripts/report_marine_iguana_surface_inversion.py
```

The shared-delay diagnostic fits one common 0–8 s delay across all passing windows and saves its results separately. The driver’s default `--base` is `downloads/MarineIGUANA/us7000m3wt`; default output is its `surface_wave_inversion` subdirectory. `--prepare` rebuilds the SNR selection using the calibrated-context cache. `--diagnostics` adds absolute-time, ±10 s phase-lag, separate-phase, and fixed-depth fits. `--jackknife` adds leave-one-station-out fits. `--step` changes the SDR grid increment (default 5°). Saved fingerprints allow unchanged cases and Green’s functions to be reused. Use `--output` consistently for the driver and report when selecting a different destination.

The gate can also run independently:

```bash
PYTHONPATH=src:scripts .condaenv/bin/python scripts/marine_iguana_phase_gate.py --snr-min 3 --margin 20
```

Rayleigh Z windows assume 2–4 km/s, Love T windows 2.5–4.5 km/s, with 20 s padding. Each RMS ratio uses −600 to −120 s pre-event noise. These are provisional phase brackets, not measured dispersion. All passing phase windows enter the inversion, including borderline G03; G28/G39 T remain excluded following the user’s late-energy review. Published OBSIC orientations replace placeholder StationXML horizontal azimuths. Response-corrected m/s data receive one full-context 0.05–0.10 Hz zero-phase bandpass; no tilt/compliance subtraction is applied.

`marine_iguana_forward.py` retains water in each named-layer CRUST1.0 path mean, samples paths every 2 km, and places each receiver just inside that column’s mean seafloor. It uses global ak135-f only below 60 km. This provides independent layered approximations per path, rather than a common regional column or a full 3D propagation calculation. CRUST1.0’s 1° cells do not resolve local bathymetry; actual station depths and their differences from modeled seafloors are retained. Q is assumed: crust Qκ/Qμ=1456/600, CRUST1.0 mantle 1446/600, water 10⁶/10⁶, ak135-f below the splice.

The primary fit holds local origin, epicenter, and depth fixed, permits independent phase lags up to ±5 s, and fits one positive scalar moment with no station gains. One common energy weight per station preserves relative Z/T amplitudes. Read the timing, depth, separate-phase, and omission tests before interpreting the preferred double couple: the current result is sensitive to these choices and does not establish a unique source.

Generated results:

- [Report](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/report.md), including assumptions and numerical checks.
- [Compact observed/synthetic section](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/compact_waveform_section.png), [detailed fits](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/waveform_fits.png) and [compact sensitivity diagnostics](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/compact_diagnostics.png).
- [Gate manifest](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/selection/selection.json) and response-only Z/R/T context MiniSEED, with filtered passing windows saved separately.
- [Source summary](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/summary.json), [per-window scores](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/channel_fits.json), [path profiles](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/path_models/model_summary.json), and saved inversion grids/configurations.
- [Environment and hash manifest](../downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/reproducibility.json), including workflow/service code, calibrated data, derived models, compiled PyFK, and result/cache hashes.

The report script reads completed results without recalculating them, independently checks reconstructed joint variance reduction and the use of every passing phase window, and refreshes the report, sensitivity CSV, diagnostic figure, and provenance manifest. If a `common_time_diagnostic/summary.json` exists, it also reports the shared-centroid-delay diagnostic. Copy the entire output directory to preserve relative report links; native CRUST1.0 grids remain a prerequisite for recalculating path models.
