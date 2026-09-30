# PyFocal

PyFocal is a Python-based framework for focal mechanism inversion with a guided GUI workflow:

1. **Event Selection**: Query catalogs (USGS ComCat by default) with date/magnitude/depth/region filters.
2. **Data Download**: Select waveform providers/channels and download data into a structured project directory.
3. **Select Data**: Inspect station-by-station Z/R/T waveforms and filtered record sections.
4. **Inversion**: Configure phase windows, processing, forward models, and the inversion method.
5. **Inversion Results**: Review saved solutions and windowed data by station.

The log viewer is a sixth utility tab. A persistent **Current Event** bar above the
tabs is the single event-directory selector used throughout the workflow. Selecting
an event derives its expected event directory automatically; downloading data
confirms that directory, while **Browse Existing Event** opens a previous run.

## Why this GUI stack

PyFocal uses **Tkinter** because it ships with standard Python and is highly portable across macOS/Linux/Windows without requiring heavy GUI runtimes.

## Install

```bash
pip install -e .
```

Optional seismic stack:

```bash
pip install -e ".[seismic]"
```

Optional mapping stack (Cartopy coastlines + plate boundaries):

```bash
pip install -e ".[maps]"
```

## Run

```bash
./scripts/run_pyfocal.sh
```

## Current status

The following workflow is implemented:

- USGS ComCat event search via REST API
- Embedded Cartopy map with coastlines, event plotting, and drag-box catalog bounds
- Zoom-dependent 50 m/10 m coastlines, country/state boundaries, and lakes
- Automatic tectonic plate boundary shapefile caching (PB2002 source)
- Event table + map selection synchronization
- FDSN station preview, raw MiniSEED download, response removal to displacement, RTZ rotation, and SAC output with event/station geometry
- Scrollable RTZ waveform selection and filtered record sections with TauP P/S predictions
- Clickable station names with a larger event-relative Z/R/T inspection and P-picking window
- Persistent manual and STA/LTA P picks with TauP fallback and pick-anchored P inversion
- Phase-specific full-trace taper/filter/windowing in displacement, velocity, or acceleration
- Regional Z/R/T full-waveform windows with distance-based timing, QC, and station/component/noise weighting
- Instaseis or PyFK double-couple grid search with a common six-component moment-tensor design matrix
- Station-specific PyFK models made by simple great-circle CRUST1.0 path averaging
- Direct six-component moment-tensor least squares with station-level surface-wave envelope alignment
- Optimal scalar moment solved analytically for every strike/dip/rake candidate
- Waveform, amplitude-spectrum, and hybrid grid-search objectives with saved per-objective diagnostics
- Reproducible inversion configuration, window index, ranked results, and preferred mechanism display
- Interactive observed/synthetic record sections with zooming and horizontal synthetic dragging

The following are placeholders for next iterations:

- Full provider federation beyond FDSN defaults
- Bayesian/MCMC and advanced uncertainty quantification
- User-provided travel-time input, source-time-function inversion, and formal uncertainty models

## Forward Solvers

Select `grid_search` in **4) Inversion**, then choose either `instaseis` or `pyfk` under **Forward Solver**. The default coarse grid uses 30 degree strike/rake steps and a 15 degree dip step. Both backends form the same RTP moment-tensor basis, filter synthetic copies with the selected phase band before extracting the observation window, and search double-couple mechanisms using common displacement, velocity, or acceleration units.

GUI paths are populated opportunistically and are not startup requirements:

- `PYFOCAL_RUNS_DIR` overrides the project run directory.
- `PYFOCAL_INSTASEIS_DB` overrides the default Instaseis database.
- `PYFOCAL_PYFK_MODEL` overrides the packaged CUS continuation model.
- `PYFOCAL_CRUST1_DATA` overrides CRUST1.0 discovery.
- Source checkouts also detect the existing local Instaseis and CRUST1.0 layouts documented below.

If an optional database is absent, its field remains blank and the rest of PyFocal
continues to work. The packaged CUS `.nd` continuation model is installed with
PyFocal, but the much larger CRUST1.0 grids and Instaseis databases remain external.

For `instaseis`, select a backward database directory. SAC `az` is source-to-receiver azimuth, while reciprocal Instaseis Green's functions require the receiver-to-source recombination angle. PyFocal therefore uses `(180 - az) mod 360` in the Minson-Dreger equations. The regression suite checks this both with independent basis equations and, when configured, against Instaseis `get_seismograms()`. The database must support `get_greens_function()` with all required components at the event depth and station distances.

For `pyfk`, select a native FK layered model or a TauP-style `.nd` model. Native rows are `thickness Vs Vp [density Qs Qp]` in km, km/s, and g/cm3. PyFocal converts `.nd` rows from `depth Vp Vs density Qkappa Qmu`, converts `Qkappa/Qmu` to `Qp/Qs`, and terminates the regional stack in a half-space at the configurable **ND half-space depth** (`800 km` by default). Receiver distances are generated together for each source depth and cached. With PyFocal's impulsive source-time function, native PyFK Z/R/T output matches the velocity convention returned by Instaseis. PyFocal maps its NED tensor convention to RTP, converts centimeters per `1e20 dyn cm` to SI units per `N m`, integrates once for displacement, and differentiates once for acceleration.

### CRUST1.0 Path Models

Set **PyFK model mode** to `crust1_path_average` to generate one layered model for each event-station great-circle path. The selected **PyFK model** remains the deep `.nd` continuation. Point **CRUST1.0 data** at a directory containing `crust1.bnds`, `crust1.vp`, `crust1.vs`, and `crust1.rho`; if left blank, PyFocal checks `PYFOCAL_CRUST1_DATA`, `~/.cache/pyfocal/crust1.0`, and common local AxiSEM3D/SPECFEM directories.

The initial averaging algorithm is intentionally simple:

- Great-circle paths are sampled at `50 km` spacing by default.
- Water and ice are excluded for this regional land-path implementation.
- Named sediment and crystalline-crust layer thicknesses are path-length averaged, including zero thickness where a layer is absent.
- Vp, Vs, and density are thickness/path weighted where each layer is present.
- CRUST1.0 uppermost-mantle properties extend from the mean Moho to the configurable splice depth (`60 km` by default), followed by the selected deep `.nd` continuation.
- Attenuation is not supplied by CRUST1.0. The initial implementation assigns `Qkappa/Qmu = 1456/600` in the crust and `1446/600` in the CRUST1 mantle, then uses the continuation model's Q structure.

Generated `.nd` files and JSON provenance records are cached by source/receiver coordinates, CRUST1 file hashes, continuation-model hash, and averaging options. The inversion result embeds the cache manifest under `forward_model_provenance`; changing source depth reuses the path structure but causes PyFK Green's functions to be recomputed.

This is an effective 1-D approximation, not a 3-D Green's function. The next refinement should use phase- and period-sensitive path weighting rather than one structural average for all wave types.

The PyFK adapter supports double-couple grid search and the direct
six-component moment-tensor solve. For the latter, PyFocal lazily computes the
additional explosive-source Green's functions needed to resolve the isotropic
term; ordinary grid searches do not pay that extra cost.

PyFK is an optional runtime dependency and is not installed by `.[seismic]`. The official PyFK `0.3.x` package declares Python `<3.10`, while PyFocal requires Python `>=3.10`. This repository therefore includes an Apache-2.0 CPU compatibility build under `vendor/pyfk`, based on upstream commit `810e77dee6e7fe12ebac41832dfc17e6b7bab29f`. Install or rebuild it in `.condaenv` with:

```bash
./scripts/install_pyfk_compat.sh
```

The local package reports version `0.3.1+pyfocal`. Its provenance and compatibility changes are documented in `vendor/pyfk/PYFOCAL_COMPAT.md`. See the [upstream PyFK repository](https://github.com/ziyixi/pyfk) for the original project.

For Rayleigh Z and Love T, the default `waveform_xcorr` option independently aligns each station/component to every candidate mechanism before its misfit is calculated. It evaluates exact signed normalized correlation at every allowed lag on fixed observed support. Positive shifts delay a zero-padded synthetic; observations are never shifted, samples never wrap, and every lag uses the same observed energy and sample count. The default maximum shift is `30 s`. The solver reduces already filtered waveforms to a safe common fitting rate (default `1 Hz`) before evaluating the grid, and stores the preferred per-trace shifts and correlations in `results.json`.

### Spectral Grid Objectives

The **Inversion Search / Alignment** panel has a **Grid misfit** selector:

- `waveform` is the default time-domain, aligned waveform objective.
- `amplitude_spectrum` fits one-sided amplitude spectra of the copied, already filtered inversion windows. It is insensitive to a time translation, so no waveform shifts are profiled.
- `hybrid` combines normalized waveform and amplitude-spectrum residuals. **Spectral weight** is the spectrum fraction of that objective (`0.5` is an even split).

For spectral terms, PyFocal removes the copied-window mean, applies a configurable 5% cosine taper by default, takes the FFT inside the already selected phase band, and uses log-frequency weighting by default. It does not normalize individual traces, so the selected station/component weighting and relative amplitudes remain part of the inversion. Results store `misfit_objective` plus separate `waveform_variance_reduction` and `spectral_variance_reduction` values for each retained solution.

An amplitude-only objective cannot distinguish a global synthetic sign reversal, so it can retain a P/T-flipped double-couple ambiguity. Use the hybrid objective or add reviewed P polarities/picks when waveform polarity is important.

PyFocal saves the results at:

```text
<event_root>/inversion/
  config.json
  window_index.json
  window_qc.json
  windows/<network.station.location>/*.sac
  results.json
```

`results.json` includes the preferred strike/dip/rake, scalar moment, Mw, variance reduction, complete MT components, ranked top solutions, and `surface_time_alignment.best_solution_shifts` when alignment is active.

Rerunning an inversion stages its artifacts first. On a successful rerun,
replaced generated artifacts are retained under
`<inversion_dir>/.pyfocal-history/<run-id>/`; unrelated files in the inversion
directory are left untouched. If a rerun fails while prior results exist, its
diagnostic artifacts are retained under
`<inversion_dir>/.pyfocal-failed-runs/<run-id>/` and the prior result remains
loadable.

## Project Files

Use **Open Project** in the workspace bar to restore an existing event and a
specific saved inversion, including named benchmark directories below
`<event_root>/inversion/`. Use **Save Project As** to capture the current event,
inversion directory, selected stations, and waveform units.

Project manifests are lightweight, versioned JSON files named
`project.pyfocal.json`. They reference existing waveform, window, configuration,
result, path-model, and appraisal files rather than copying large data. Paths
are stored relative to the manifest when possible, so moving the complete event
directory preserves the project.

Opening a project restores the Event Selection display, Data Selection
checkboxes, Inversion Setup controls, saved solution summary, and windowed
station cards. In **Interactive Waveform Fit**, press **Build / Reload Fits** to
regenerate saved-solution synthetics in the background, then zoom or drag them
as usual. PyFK Green's functions are currently regenerated for appraisal;
project loading itself does not start that expensive calculation.

Successful engine inversions automatically write:

```text
<inversion_dir>/project.pyfocal.json
```

## Interactive Waveform Appraisal

Open **5) Inversion Results**, select **Interactive Waveform Fit**, and press
**Build / Reload Fits**. PyFocal regenerates synthetics for the saved best
solution using the saved forward-model configuration. The default
`station by station` view follows the SLU appraisal layout: distance-sorted
station rows, side-by-side Z/R/T overlays, and station distance and azimuth at
right. Blue observations and red synthetics share a per-component amplitude
scale. Each panel reports the observed peak amplitude, total synthetic time
shift, and waveform correlation. Use the station-page controls to keep rows
legible, and use amplitude scale, trace stride, and explicit start/duration
bounds to adjust the display.

The results header displays the preferred double-couple beachball and, after a
direct solve, the complete six-component moment tensor beside it.

Set **View** to `single phase` for one conventional record section, or to
`all record sections` to display every available saved window simultaneously.
Regional inversions produce side-by-side Z, R, and T panels; phase-window
inversions lay out the available P, S, Rayleigh, and Love record sections in a
grid. These views reuse the built appraisal dataset and do not rerun the
forward model.

In record-section views, black traces are observations and red traces are
synthetics. In every view, use the Matplotlib toolbar to zoom or pan, then
deactivate the toolbar mode and drag a red trace left or right. Dragging cannot
move a trace vertically. Record-section titles report weighted fixed-support
variance reduction using the inversion's saved trace weights when available.
Observed samples never move and synthetic samples never wrap.

After fits are built, PyFocal automatically marks individual station-phase
channels with correlation below the **CC threshold** (default `0.5`) as
removed. The station-by-station view keeps these channels visible with a
`REMOVED` annotation, while record sections omit them. Change the threshold
and press **Remove on CC threshold** to recompute the selection; this can both
remove and restore channels.

Press **Perform Full Moment Tensor Inversion** to build a six-column design
matrix using only the retained channels. The current best-solution and manual
synthetic shifts are held fixed, only synthetics are shifted, and the direct
least-squares result is stored alongside the preferred double-couple in
`results.json`. Instaseis uses its complete tensor Green's-function basis.
PyFK calculates its explosion (`ep`) Green's functions lazily for this action
and combines them with the cached double-couple basis; grid searches and normal
waveform appraisal do not incur the additional explosion calculation.

Manual adjustments remain appraisal metadata unless the full-MT action is
used. **Save Shifts** writes them to:

```text
<event_root>/inversion/waveform_appraisal_shifts.json
```

This does not modify `results.json` or rerun the inversion.

## Regional Full-Waveform Mode

Set **Window mode** to `regional_full_waveform` to use regional Z, R,
and T windows rather than separate phase windows. For station distance `D` in
km, Z/R use the Rayleigh reference time `D / 3.3 km/s`, while T uses the Love
reference time `D / 3.6 km/s`. Each window runs from `reference_time - pre`
through `reference_time + post`. GUI defaults are `40 s` before, `50 s` after,
`14.3-33.3 s` periods, and a `20 s` maximum candidate waveform-correlation
shift. The components use the same filter but phase-appropriate reference
timing.

Enable **Include Pz/Pr windows** to add vertical and radial P-wave windows to the regional data vector. Open a station from **3) Select Data** to review the TauP prediction, accept an STA/LTA suggestion, or click **Pick P On Z** and place a manual onset. Picks are stored under `<event_root>/picks/p_picks.json`; manual picks take precedence when placed, while stations without a reviewed pick fall back to TauP.

The default `phase_pick_anchored` mode windows observed data around the preferred pick and computes one station correction as `observed pick - TauP prediction`. The same correction is applied to the synthetic PZ and PR Green's-function columns with zero padding; observed data are never shifted and samples never wrap. Corrections outside the default `30 s` limit are excluded and reported. The alternative `shared_waveform_xcorr` mode profiles one candidate-specific lag jointly over PZ and PR.

The default `pyfocal` processing copies each source trace, applies a 5% taper and zero-phase two-pole bandpass over the full available trace, and only then trims it. The opt-in `slu_cps` processing reproduces the SLU/CPS ordering for benchmark work: trim first, linear detrend, 10% taper, causal three-pole high-pass, then causal three-pole low-pass. The same processing is applied to observations and Green's functions.

The GUI exposes minimum/maximum inversion distance, minimum window coverage, optional minimum SNR, and noise-window duration. `station_balanced` weighting is the default: data and Green's functions receive the same station factor so every station contributes unit total data energy without changing amplitude-derived scalar moment. `component_balanced`, inverse-noise, `distance`, and unweighted objectives are also available. `distance` uses the CPS reference-distance rule, `D/DREF` below `DREF` and `DREF/D` above it, with a default `DREF` of 100 km. Weight factors and QC measurements are saved in `window_index.json`, `window_qc.json`, and `results.json`.

This is an Mwr-style regional data-vector option, not a bit-for-bit reproduction of the USGS Mwr pipeline. Source-time-function treatment, event-specific filter rules, response/QC policy, and formal weighting still need benchmark calibration before production use.

## Direct Least Squares

Select `least_squares` in **4) Inversion** to solve a full six-component moment tensor. PyFocal derives one envelope-correlation lag per station from a saved solution when available, applies the same fixed-support lag to the regional/surface Green's-function columns, applies the selected trace weights to both `G` and `d`, then solves the column-scaled `Gm=d` system with NumPy SVD least squares. This remains a one-step linearized diagnostic; damping, source-time-function inversion, and deviatoric/double-couple constraints are not yet implemented.

## Default directory structure

In a source checkout, the canonical run root is
`<repository>/pyfocal_runs`. Scripts and the GUI use this same tree; generated
data must not be stored under `<repository>/scripts/pyfocal_runs`. Set
`PYFOCAL_RUNS_DIR` to use a different canonical location. Installed builds
without a source checkout default to `~/PyFocalRuns`.

For an event `YYYYMMDDTHHMMSS_<event_id>`:

```text
pyfocal_runs/
  events/
    <event_key>/
      metadata/
        event.json
        stations.json
      waveforms/
        raw/
        processed/
        processing.json
      inversion/
        config.json
        window_index.json
        window_qc.json
        windows/
        results.json
        logs/
```

## Design notes

- APIs are behind service interfaces to keep GUI and backend decoupled.
- Optional dependencies are loaded lazily, with clear user messages if missing.
- Inversion configuration, QC metrics, weights, lag convention, and selected shifts are serialized for reproducibility.

Run the portable tests with:

```bash
MPLCONFIGDIR=/tmp/pyfocal_mpl PYTHONDONTWRITEBYTECODE=1 \
  .condaenv/bin/python -m unittest discover -s tests -v
```

To include the independent real-database azimuth regression:

```bash
MPLCONFIGDIR=/tmp/pyfocal_mpl XDG_CACHE_HOME=/tmp \
NUMBA_CACHE_DIR=/tmp/pyfocal_numba \
PYFOCAL_TEST_INSTASEIS_DB=/path/to/backward/database \
  .condaenv/bin/python -m unittest discover -s tests -v
```
