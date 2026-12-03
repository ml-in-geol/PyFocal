# Optional MTUQ Cross-Code Benchmark

`scripts/run_bellmont_mtuq_comparison.py` runs a fixed-depth double-couple
comparison for the 2012 Bellmont, Illinois earthquake (nm609594). It requires
the existing local event data and CUS 1-D Instaseis database. It does not add
MTUQ to the GUI's required dependencies or change earlier inversion runs.

## Isolated Installation

The installed checkout is `.cache/mtuq-benchmark/mtuq`; its environment is
`.cache/mtuq-benchmark/env`. Both are ignored by Git.

MTUQ upstream: https://github.com/mtuqorg/mtuq

Installation used the project's Python 3.12 interpreter to create a separate
environment, then editable installs of MTUQ and PyFocal:

```bash
git clone https://github.com/mtuqorg/mtuq.git .cache/mtuq-benchmark/mtuq
python -m venv .cache/mtuq-benchmark/env
.cache/mtuq-benchmark/env/bin/python -m pip install -U pip
.cache/mtuq-benchmark/env/bin/python -m pip install -e .cache/mtuq-benchmark/mtuq numba
.cache/mtuq-benchmark/env/bin/python -m pip install -e . --no-deps
```

The test uses upstream commit `274f14dd933a9e281a6806879f423439422d3703` plus
a local correction to `mtuq/misfit/waveform/level2.py`. Upstream `_autocorr_2`
used a synthetic-energy mask longer than the data window when time-shift
padding was present. Replace its mask construction with:

```python
total_padding = padding[0] + padding[1]
ones = np.pad(np.ones(Npts - total_padding),
              (total_padding, total_padding), 'constant')
```

This matches upstream level0 and level1 support. The benchmark saves the
exact patch and refuses to run if its direct window-support check fails.
Do not assume unpatched accelerated MTUQ results match the reference misfit.

## Run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  .cache/mtuq-benchmark/env/bin/python scripts/run_bellmont_mtuq_comparison.py --database /path/to/cus_mean_1d_2s_database

.cache/mtuq-benchmark/env/bin/python -m pytest -q tests/test_mtuq_benchmark.py
```

Use `--database PATH` to select the local CUS database, `--step 5` for the
SDR spacing, and `--output PATH` for a new output directory. The default
outputs are in `pyfocal_runs/validation/bellmont_mtuq_20260930`.

## Matched Inputs

- Same saved response-corrected Z/R/T broadband channels within 1 degree.
- Fixed catalog depth 18.6 km and source time/location from event metadata.
- CUS 1-D 2 s Instaseis database for both forward calculations.
- Velocity data and velocity Green functions, in m/s and m/s per N-m.
- 2-10 s periods, common 2 Hz fit sampling, 35 s regional windows.
- Reference velocities 3.3 km/s for Z/R and 3.6 km/s for T; window from
  reference time minus 15 s to reference time plus 20 s.
- Cut, linear detrend, 10% Hann taper, causal 3-pole highpass/lowpass.
- One station weight: inverse square root of total ZRT observed energy.
  Scale both observations and basis functions, so MTUQ trace weights are 1.
- Same SDR grid, positive global scalar moment profiled for each mechanism.
- Independent-component signed waveform correlation with +/-10 s shifts;
  only synthetics shift, and both workflows zero-pad outside window support.

The benchmark uses MTUQ's independent AxiSEM recombination and its native
`grid_search`/`WaveformMisfit`, not a PyFocal score relabeled as MTUQ.
Analytical scalar-moment profiling removes magnitude-grid quantization; the
native MTUQ grid search evaluates every profiled moment tensor.

One difference remains explicit: PyFocal chooses normalized correlation
peaks, while MTUQ chooses raw correlation peaks. `comparison.json` includes
cross-objective evaluations to quantify this difference. Zero padding is
chosen to match PyFocal rather than MTUQ's usual extended waveform padding;
this is a harmonized numerical comparison, not MTUQ's default CAP setup.
MTUQ arrays use a common relative component-window clock; the real absolute
window times are retained in the shared-input manifest and used when sampling
the original Green functions. Observations are not shifted during alignment.

## Validation and Interpretation

The harness checks the USE/RTP source-order permutation, all independent
Green-function columns, both codes' weighted residuals reconstructed from
plotted arrays, and native MTUQ accelerated versus readable misfit. Regression
tests cover moment profiling, source coordinates, Kagan angles, and symmetric
and asymmetric lag-support masks.

Matching code results does not establish a well-constrained physical source.
At very short distances Z/R/T regional windows can contain body waves, not
just Rayleigh/Love. Station balancing prevents amplitude domination but does
not reject noise. The CUS database's 2 s dominant period is at the shortest
period requested here. Inspect fits and test noise, depth, model, bandwidth,
and polarity sensitivity before interpreting a best-fitting mechanism.

## Nine-Candidate Depth Tests

`stage_illinois_candidates.py` caches new BH/HH broadband triplets within
250 km for the nine events in the original shortlist, including OIINK,
Wabash Valley, and other historical temporary networks. BH is preferred over
HH at the same site. Original projects are not overwritten. Waveforms are
response corrected to displacement, rotated, then converted to velocity for
the comparison. Raw copies, not response-corrected surface-wave windows, go
to the official local EQNet PhaseNet+ model. Both channel orientation and
negative response-gain signs are handled on staged picker copies.

Accepted P observations have absolute polarity score strictly above 0.5,
P probability at least 0.3, onset RMS SNR at least 2, and catalog-depth
first-arrival residual within 5 s. The observed measurements stay fixed
through the depth search; CUS-model takeoff angles are recalculated at every
trial depth. The TauP file has the same numerical velocity rows as the CUS
model, with named Moho and core boundaries added for TauP.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  .condaenv/bin/python scripts/stage_illinois_candidates.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  .cache/mtuq-benchmark/env/bin/python scripts/run_illinois_depth_comparison.py --workers 2
```

Both codes search depths 3, 6, ..., 30 km with a 5-degree SDR grid, the same
CUS 2 s Instaseis database, 2-10 s velocity, and the matched timing, filtering,
padding and station weighting above. Individual channels can be retained
without the other components. Missing components have zero data, zero basis
and zero MTUQ weight; they never contribute an artificial synthetic penalty.

Waveform-only catalog-depth PyFocal screening supplies the initial CC > 0.5
mask. Each test mode then searches all depths and monotonically removes
channels with CC <= 0.5 at either code's global optimum, until the shared mask
converges. Every depth within a mode has identical observed channels and
weights. The waveform-only and joint modes can retain different channels;
their VR values should not be interpreted as a controlled same-data gain.
Selection is in-sample and can raise VR by rejecting difficult records.

For the weighted joint test, `J = 0.5 * (1 - waveform_VR) + 0.5 * P_misfit`.
`P_misfit` is the weighted fraction of wrong signs, with weight
`abs(polarity_score) * phase_probability` and half penalty for a nodal
prediction. Polarity score/confidence is not waveform correlation. Polarity
does not change scalar-moment profiling. The same signs and normalized
polarity objective are independently checked with MTUQ's USE radiation
formula. Actual waveform VR, joint misfit and polarity agreement are saved
separately, and all mechanisms are evaluated with native MTUQ waveform misfit.

Outputs are under `pyfocal_runs/validation/illinois_candidates_20261020/`.
`depth_search/<event>/<mode>/` contains depth curves, per-depth score arrays,
CC history, fit figures and `best_pyfocal`/`best_mtuq` GUI appraisal projects.
The imported MTUQ project displays native results, but pressing Run Inversion
in the PyFocal GUI runs PyFocal, not MTUQ. Settings-checked checkpoints allow
restart without silently mixing configurations.

The Lyons event has a catalog depth near 1 km, outside the requested search,
and may not be well described by a tectonic DC source. A depth boundary
optimum or a fit supported by only one station or one polarity is diagnostic,
not a robust source determination. Very close regional windows can contain
body waves as well as surface waves.

The requested Standard run is retained but has a serious amplitude warning:
GS.DEC05.01's response-corrected 2-10 s amplitudes are thousands of times
smaller than nearby sensors. Its inverse-energy weight drives the global
moment toward Mw 1, despite acceptable normalized waveform correlations.
`scripts/run_standard_response_sensitivity.py` repeats the depth tests without
that station's waveforms, leaving all accepted raw polarities unchanged.
The separately labeled `response_sensitivity/` outputs recover Mw 3.25-3.36,
6 km depth and waveform VR 28.9-35.0%. This is a sensitivity test, not proof
of a metadata error and not a silent replacement of the requested run.

Regenerate the validated numerical report and overview figures with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg \
  .cache/mtuq-benchmark/env/bin/python scripts/summarize_illinois_depth_tests.py --require-complete
```

## Audited CRUST1.0 Follow-Up

The later `illinois_crust1_polarity_20261020` experiment is **PyFocal-only**,
not another MTUQ cross-code comparison. It reruns the official PhaseNet+
checkpoint on broadband, short-period and Raspberry Shake vertical data.
Staging verifies signed response gains and SEED dip, canonicalizes numbered
axes into ZNE, rejects ambiguous metadata, and permits vertical-only inputs.
Conflicting colocated confident signs are excluded; one measurement is
retained per colocated group, independently of mechanism agreement.

The joint inversion uses station-specific, layer-averaged CRUST1.0/PyFK
models, 10 km path sampling, velocity at 2-10 s, and depths 2:2:30 km.
Takeoff rays use those same flattened layered models at every depth.
Catalog-depth waveform-only screening initializes the CC mask, followed by
joint-best CC pruning. The final channel and weight set is fixed across
depths; the CC threshold is inclusive (`>=0.5`). Standard's previously flagged
GS.DEC05 waveform amplitude outlier is excluded, but its independent raw
polarity remains eligible. All prior experiments are preserved.
If catalog-depth screening rejects every channel, the runner initializes
selection with a full-depth joint pass on all windows instead of relaxing CC.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  .condaenv/bin/python scripts/stage_illinois_path_polarities.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  .condaenv/bin/python scripts/run_illinois_crust1_joint.py --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  .condaenv/bin/python scripts/summarize_illinois_crust1_joint.py --require-complete
```

An optional bounded `prefetch_illinois_path_greens.py` worker pool can fill the
same numerical GF cache during the inversion run. Cached arrays and all six
moment-tensor basis traces are checked against fresh calculations. This does
not change PyFK's integration settings, sampling or forward-model physics.

## Bellmont Equal-Data Model Control

`run_bellmont_model_control.py` compares fixed CUS 1-D and CRUST1.0 path
models using **PyFK for both**, 2-10 s velocity, depths 2:2:30 km and
synthetic-only shifts up to 10 s. The main mask is the union of the two
previous joint selections (39 channels); their intersection (19 channels)
is a sensitivity test. No additional CC rejection is performed. Within each
mask, the observed samples and station-balanced weights are identical for
both models and all depths. The masks are inherited from earlier in-sample
screening, not independent validation data.

Both waveform-only and 50/50 waveform/polarity objectives are evaluated.
The same 61 audited signs, confidence weights and **fixed-CUS takeoff rays**
at each depth are used in both models, deliberately isolating waveform
Green's functions rather than testing self-consistent path-model P rays.
Each FK call uses one receiver so receiver-dependent wavenumber sampling
does not introduce a batching difference between the models.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=.cache/matplotlib \
  .condaenv/bin/python scripts/run_bellmont_model_control.py --workers 6
```

Outputs are in `pyfocal_runs/validation/bellmont2012_pyfk_model_control_20261020/`.
The manifest checks input hashes before restarting. Each model/mask/objective
has a best-solution GUI project, and each mask has depth curves, beachball
comparisons and observed/1-D/path synthetic overlay figures. CC values are
reported diagnostically, including values below 0.5, without removing data.
