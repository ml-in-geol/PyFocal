# Marine IGUANA long-period noise experiment

This reproducible experiment asks whether horizontal-motion and pressure predictors
make the Marine IGUANA vertical records more useful at 5–80 s periods. The target
is the 2024-03-02 Fernandina earthquake near 07:07:08.6 UTC. It produces experimental
vertical waveforms and quality diagnostics for station/period selection before a
focal-mechanism inversion. It does not run an inversion.

## Run a pilot, then expand

Use the environment that contains ObsPy, NumPy, SciPy, Matplotlib, and PyFocal:

```bash
python scripts/run_obs_noise_workflow.py \
  --config examples/marine_iguana/fernandina_obs.json \
  --output downloads/MarineIGUANA/us7000m3wt/obs_workflow
```

Use `--stations all` with a new output directory to discover and process every
station exposing all four requested channels. Discovery returned 49 stations for
this event. A station with missing or gapped waveforms is reported as a failure.

Override the configured station list for a one-station check:

```bash
python scripts/run_obs_noise_workflow.py \
  --config examples/marine_iguana/fernandina_obs.json \
  --stations G47 \
  --output downloads/MarineIGUANA/us7000m3wt/obs_noise_G47
```

Use `--offline` with the same configuration and output directory to reuse the
cached download products without requesting data. A missing cache is an explicit
failure. Use separate output directories for alternative training intervals,
filter settings, or channel choices so the comparison remains reproducible.

The bundled pilot uses G47, G59, and G31; LHZ/LH1/LH2/LDG channels at 1 Hz;
12 h of training noise beginning 2024-03-01 12:00 UTC; and a separate validation
interval from 2024-03-02 00:10 to 06:00 UTC. Event processing uses ±2,400 s of
context and displays −120 to +600 s. Spectral windows are 2,048 s with 50% overlap,
regularization is 0.05, and the magnitude-squared coherence threshold is 0.5.
The origin is 07:07:08.596 UTC; coordinates and depth use the local relocation.
A 1,024 s guard is removed from both ends of the training interval before the
spectral fit; validation measurements and event exports likewise omit edge
intervals. These are experiment settings rather than universal station-quality
criteria. The pilot was executed with the available Python 3.11 seismic environment.

The JSON configuration is the source of truth for origin, location, training and
validation intervals, event context, station subset, channels, and correction
settings. Preserve a copy with each experiment. Run a small station subset first,
then expand after reviewing the diagnostic figures. This standalone workflow does
not alter the GUI's current event, inversion selections, or saved solutions.

## What the workflow estimates

1. Obtain aligned Z, H1, H2, and differential-pressure data plus response metadata.
   The low-rate channels support the requested periods while keeping downloads
   manageable. Remove the seismic instrument responses to velocity and retain
   their SI units throughout the correction. Record the pressure calibration
   status; a fixed pressure scale is absorbed by the empirical transfer, but
   physical compliance interpretation requires a calibrated pressure response.
2. Separate training noise, independent validation noise, and event data in time.
   Inspect the selected noise intervals for earthquakes, instrument transients,
   clipping, gaps, and environmental changes. Automatic transient rejection
   cannot establish that an interval is earthquake-free.
3. Estimate full complex cross-spectral covariance matrices from overlapping,
   detrended Hann windows. Standardize each predictor's spectral variance before
   solving a regularized multivariate regression. The joint solution accounts
   for covariance among the horizontals and pressure; summing independent
   corrections could subtract their shared contribution twice.
4. Limit correction to the configured frequency bounds, apply coherence gating
   and smooth frequency tapers, and save the resulting complex coefficients.
   Coherence is a statistical predictor of Z, not a unique diagnosis of tilt or
   compliance.
5. Apply the fixed filters to validation noise and to the event independently.
   No transfer function is refitted to the earthquake. Linear convolution avoids
   wrapping the end of a record into its beginning. Genuine waveform context is
   required on both sides of every used window; convolution edge intervals are
   excluded from the reported measurements.
6. Measure independent noise reduction and compare the event in identical
   5–10, 10–20, 20–40, and 40–80 s filters. Preserve the uncorrected vertical as
   the baseline and retain every correction's provenance.

The spectral estimator is custom and **ATaCR-inspired**; it is not an execution
of the complete ATaCR package or an assertion of equivalent quality control.
ATaCR provides the reference workflow for transfer-function estimation and event
correction: [ATaCR documentation](https://nfsi-canada.github.io/OBStools/atacr.html).
For empirical OBS noise removal and its limits, see
[Janiszewski et al. (2019)](https://doi.org/10.1093/gji/ggz051) and
[Bell et al. (2015)](https://doi.org/10.1785/0120140054).

## Correction variants

| Saved variant | References | Interpretation |
|---|---|---|
| `baseline` | None | Response-corrected vertical, before noise subtraction. |
| `tilt` | H1 and H2 | Horizontal prediction of Z; the name does not establish physical tilt. |
| `compliance` | Pressure | Pressure prediction below the water-depth screening ceiling. |
| `combined` | H1, H2, pressure | Joint regression, with the conventional pressure ceiling. |
| `pressure_extended` | Pressure | Experimental pressure prediction above the conventional ceiling. |
| `combined_extended` | H1, H2, pressure | Experimental joint prediction with the extended pressure band. |

The conventional pressure ceiling is
`fc = sqrt(g / (2*pi*water_depth_m))`. At 3,200 m depth this is approximately
0.022 Hz, or a 45 s period. The actual station depth and resulting cutoff are
recorded per model. This is a screening heuristic; it is not a measured sharp
boundary between compliant motion and other noise. The experimental variants are
explicitly labeled because pressure coherence at shorter periods could have
other causes, including earthquake energy. The horizontal correction also has
its own configurable upper frequency limit.

The H channels can remain in their recorded sensor axes for predicting Z.
Recovering geographic N/E and source-relative R/T for an inversion is a separate
orientation problem; empirical prediction does not solve it.

## Read the diagnostics

`*_event_and_holdout.png` overlays the event in physical velocity units. Every
variant shares the same axes and display filters. The lower panel shows
independent validation-noise reduction by period band. Positive dB means quieter
noise; 3 dB is approximately half the noise power, and 10 dB is one tenth.

`*_transfer_diagnostics.png` shows training multiple coherence, vertical noise
PSD, and the actual retained transfer amplitudes and phases. Training coherence
is optimistic because the coefficients were estimated on those same data.
Transfer amplitudes involving pressure have reference-dependent units and should
not be compared directly with horizontal transfer amplitudes.

`network_section_*-*s.png` compares baseline, conventional combined, experimental
pressure-only, and experimental combined records at true epicentral distances. Each station has one
amplitude multiplier shared across all four panels. This preserves the visible
attenuation or amplification caused by subtraction. Different station rows are
normalized, so the sections do not establish relative amplitudes for inversion.
No waveform is shifted in time.

The output layout is:

```text
obs_workflow/
  config.json, summary.json, run_status.json, run_manifest.json
  source_snapshot/              # exact workflow source files and configuration
  raw/<station>/                 # URL-keyed MiniSEED, StationXML, checksums
  stations/<station>/
    report.json                 # calibration, models, band metrics, stress tests
    event_variants.npz           # full-context waveforms, time_s, valid_event mask
    <variant>.npz               # saved transfer coefficients
    <station>_*.png
  network_section_*-*s.png
  candidate_events/<variant>/
    metadata/event.json
    waveforms/processing.json
    waveforms/processed/*.sac    # calibrated velocity candidates
```

The NPZ event arrays retain the full processing context so display filters can
be applied before cropping. `valid_event` identifies the interior samples that
pass the configured edge guards; the SAC exports contain only that interior.
Each candidate's `processing.json` retains a station-to-provenance map.

Candidate event roots are exports for inspection; none is automatically selected
for inversion. The reports label their status as exploratory. The `summary.json`
file lists successful stations and failures, so a partial run cannot be confused
with a complete network result.

The machine-readable metrics include explicit flags for increased held-out
noise, less than 3 dB noise reduction, sensitivity to the training split, and
changed event amplitudes/correlation. `noise_validation_status` distinguishes
candidate noise reduction from unsupported station/band combinations. Every
record retains `inversion_approved: false`: a noise criterion cannot establish
signal preservation. Event measurement windows depend on distance and period;
the end extends to at least four longest-band periods after origin, capped at
+600 s. Read each row's `signal_window_seconds` when comparing RMS values.

The machine-readable metrics should be used alongside these plots. Event RMS
ratios and correlations describe how much the correction changed the event
window; they cannot distinguish removed noise from removed earthquake motion.
An apparent improvement that exists only in training, fails on held-out noise,
or depends strongly on one nearby training interval is not ready for inversion.

## Establish signal preservation before inversion

The central limitation is that the references contain earthquake motion too.
If `T_H` and `T_P` are the learned transfer functions, the corrected observation is

```text
Z_corrected = Z - T_H1*H1 - T_H2*H2 - T_P*P
```

A compatible forward prediction is therefore

```text
G_corrected = G_Z - T_H1*G_H1 - T_H2*G_H2 - T_P*G_P
```

where each `*` denotes the same linear filtering used on the observations. Fitting
an ordinary vertical synthetic directly to the corrected data is justified only
when earthquake leakage through the references is negligible over the selected
station, band, and window. A large held-out noise reduction does not demonstrate
that condition.

The report also includes split-training sensitivity and illustrative injection
stress tests with progressively stronger H/P reference leakage. Those tests use
wave packets scaled by background RMS, rather than a physical earthquake source
and water-layer model. They expose possible distortion; they do not estimate how
much the actual earthquake has been distorted.

Useful next checks are:

- Repeat the estimate using separated quiet days. Require noise gains and
  transfer phases to remain reasonably stable.
- Inject plausible multicomponent earthquake synthetics into independent quiet
  data and apply the fixed filters. Compare the recovered increment with the
  injected vertical. A vertical-only injection trivially avoids reference
  leakage and is insufficient for this check. Pressure should be represented
  where it is part of the correction.
- Compare arrival timing, polarity, moveout, and band-limited waveforms with any
  independent land records that become available. Keep instrumental polarity,
  response, and timing checks separate from geographic orientation.
- Repeat the mechanism analysis with uncorrected and accepted corrected subsets,
  alternative bands, alternative noise days, and stations left out in turn.
  Treat unstable mechanisms as evidence of unresolved noise/model sensitivity.

PyFocal's existing forward solvers supply seismic displacement/velocity Green's
functions; this experiment does not add the ocean-pressure prediction needed for
`G_P`. Pressure-corrected products therefore remain experimental, even if the
noise floor falls. A suitable ocean/OBS response model, or evidence that reference
signal leakage is negligible, is needed before using them as ordinary Z data.
The island and ocean paths also require a defensible velocity model and depth
sensitivity analysis; the empirical correction does not address those effects.

The strongest 1–8 Hz records remain useful independently for reviewed P picks and
first-motion polarities. Combining those constraints with vetted longer-period
waveform windows and eventual land data may be more informative than requiring
every Marine IGUANA station to contribute at long period.
