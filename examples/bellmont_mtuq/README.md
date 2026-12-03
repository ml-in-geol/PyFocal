# Bellmont 2012: standalone native MTUQ teaching bundle

Reproduce the original PyFocal/MTUQ comparison's **MTUQ result**, without
installing or importing PyFocal. No waveform downloads are needed. The bundle
contains 120 frozen, already processed velocity SAC windows from 40 stations,
station coordinates, actual UTC window starts, weights, reference results, and
a Python-only plotting workflow. **The large Instaseis database is not included.**

## Quick Start

Extract the ZIP, open a terminal in the extracted `bellmont2012_mtuq` directory,
and activate the environment where your MTUQ clone is installed.

```bash
python run_bellmont.py --check-only
python run_bellmont.py --database "/path/to/cus_mean_1d_2s_database"
```

The first command checks installed MTUQ, its lag-support calculation, file and
sample hashes, all station weights, and absolute/origin-relative UTC times.
It does not need the database. The second runs a native MTUQ grid search, writes
`results/`, produces a beachball and four waveform-fit pages, and checks the
source AND every channel against the reference. No path edits in source files
are needed. You can launch the script from any working directory; inputs are
resolved relative to the script. For a second run, use a NEW output directory:

```bash
python run_bellmont.py --database "/path/to/cus_mean_1d_2s_database" --output results_repeat
```

The database must be the **CUS mean 1D 2 s** database, not merely any database
with a 2 s period. `database_identity.json` records the model name and diagnostic
metadata, which the runner checks before calculating Green's functions. These
metadata are a compatibility check, not a cryptographic hash of the whole DB.

## Environment Setup

Recommended: Python 3.12 and NumPy 1.26.4, as in the original test. A working
recent MTUQ clone may be sufficient; try `--check-only` first. The pinned
requirements capture the directly used packages in the tested environment.
They are NOT a complete cross-platform lockfile.

For a fresh environment, using Miniforge/Conda:

```bash
conda create -n bellmont-mtuq python=3.12 pip
conda activate bellmont-mtuq
python -m pip install -r requirements.txt
python -m pip install -e "/path/to/your/mtuq"
python run_bellmont.py --check-only
```

A compiler may be required when installing MTUQ and its dependencies. No MPI,
GMT, PyGMT, PyFK, CRUST1 files, GUI/Tk, PhaseNet, or PyFocal is needed for this
example. See the [official MTUQ installation instructions](https://mtuqorg.github.io/mtuq/install/index.html)
if installing the source package fails. `python -m pip` must use the SAME
interpreter as `python run_bellmont.py`.

The original MTUQ source commit was
`274f14dd933a9e281a6806879f423439422d3703` (version 0.2.0), plus the support fix
below. The runner uses some private MTUQ array helpers to profile scalar moment,
so a future incompatible MTUQ API may require the original revision. If needed,
make a separate clone of [MTUQ](https://github.com/mtuqorg/mtuq), check out that
commit there, and install it editable; do not reset a working research clone.

## Does MTUQ Need To Be Modified?

**Only if its support self-test fails for the known level2 bug.** The inversion
runner never changes installed source. The original comparison required a small
fix in `mtuq/misfit/waveform/level2.py`: the lag-dependent synthetic energy must
be integrated over the data-length window, not the entire padded window.

If `--check-only` specifically reports the support failure, run:

```bash
python check_mtuq.py --apply-support-fix
python run_bellmont.py --check-only
```

This separate, explicit opt-in command identifies the ACTUALLY IMPORTED module,
recognizes only the known buggy expression, validates a proposed correction
on symmetric/asymmetric padding, and backs up the original as
`level2.py.bellmont-support-backup` before replacing it. It refuses unfamiliar
source. If your MTUQ is already fixed, it changes nothing. Each command above
starts a fresh process; restart notebooks after a fix. No compiled extension
changes or Instaseis changes are needed. The readable source diff is also in
`patches/mtuq_level2_support_fix.patch`.

If a DIFFERENT exception occurs (missing dependency, build error, private API
change), do not apply this fix speculatively. The traceback and imported module
path identify the environment that needs attention.

## Expected Result

| Quantity | Original native MTUQ reference |
| --- | --- |
| Strike / dip / rake | **140 / 60 / -15 degrees** |
| Fixed source depth | **18.6 km** |
| Scalar moment | **1.5870115764e14 N m** |
| Mw | **3.4003867** |
| Station-balanced weighted VR | **23.2962925%** |
| Unweighted VR | **0.0216944%** |
| Stations / component windows | **40 / 120** |
| Grid candidates | **98,496** |

This is the original 1D Instaseis waveform-only result, NOT a later
CRUST1/PyFK/polarity joint result. Nodal-plane equivalents describe the same DC,
but this fixed grid and ordering reproduce the SDR printed above. JSON VR
values are fractions; multiply by 100 for percentages.

**Agreement between implementations is a numerical benchmark, not evidence
that this focal mechanism is physically well constrained.** The fit is modest,
and unweighted VR is essentially zero because stations have very different
amplitudes/noise levels. There is no catalog mechanism for this event to serve
as ground truth. The 2 s database period is also at the short-period edge of
the chosen band. Neither low-CC pruning nor P-polarity constraints were used in
this original test; adding either would define a different experiment.

## Exact Processing And Objective

Event: `nm609594`, 2012-11-20 23:28:22.610 UTC, latitude 38.4548333,
longitude -87.9018333, fixed depth 18.6 km, catalog M3.6.

- Same 40 broadband stations within 1 degree, complete Z/R/T for each.
- Observations are **velocity in m/s**, already response corrected, rotated,
  windowed, and filtered. Original displacement records were differentiated
  before regional processing. **Do not differentiate or filter these SAC files
  again.** This is a frozen-input inversion test, not a raw-data processing test.
- Regional Z/R reference is distance / 3.3 km/s; T is distance / 3.6 km/s.
  Windows begin 15 s before the reference and end 20 s after it (35 s).
  At these distances, component windows need not isolate only surface waves.
- Original CPS-style order: cut, linear detrend, Hann taper with
  `max_percentage=0.10`, causal 3-pole highpass at 0.1 Hz, then causal 3-pole
  lowpass at 0.5 Hz. This is NOT a zero-phase bandpass. Matching this order is
  intentional for this historical benchmark.
- Instaseis `get_greens_function(kind="velocity")` supplies m/s per N m.
  Synthetic traces use the actual SAC window start and native sampling before
  identical CPS filtering. Both are interpolated onto 71 samples at 2 Hz.
  Original SAC sampling and UTC headers are preserved in `data/windows/`.
- A single station multiplier, `1/sqrt(sum(Z**2 + R**2 + T**2))`, multiplies
  BOTH observations and Green functions. MTUQ's additional trace weights are 1.
  Thus every station contributes unit total observed energy, regardless of
  component energy. The objective is not separately normalized per component.
- Native MTUQ signed RAW waveform cross-correlation, separate Z/R/T shifts,
  maximum +/-10 s in 0.5 s increments. ONLY synthetics move; positive shift
  delays the synthetic. Samples outside the original 35 s synthetic window
  are zero, rather than extra waveform from neighboring time intervals.
- A single positive global scalar moment is analytically profiled for EACH
  candidate. Then native `mtuq.grid_search` and `WaveformMisfit` evaluate all
  candidates. The wrapper is NOT a replacement waveform misfit. A 5 degree SDR
  grid includes strikes 0..355, dips 0..90, and rakes -180..175 degrees.
- Normalized L2: weighted VR = `1 - sum(weight**2 * residual**2) /
  sum(weight**2 * observed**2)`. Unweighted VR uses weight = 1. Figures retain
  the amplitude ratio between observed and synthetic; a shared display scale
  per panel is not an inversion normalization or independent amplitude fit.

MTUQ's `Origin`/`Station` timing for the prepared arrays uses a common relative
clock, because the component windows have different absolute starts. Absolute
starts are used for GF sampling and retained in `stations.json` and fit output.
The common clock is never substituted for the actual event/window timing.

## Contents And Outputs

- `data/windows/`: 120 frozen velocity SAC inputs; no database or raw archive.
- `event.json`, `stations.json`, `settings.json`: portable inputs/provenance.
- `database_identity.json`: expected CUS database metadata.
- `reference/expected.json`, `reference/channel_fits.json`: source and all fits.
- `reference/mechanism.png`, `reference/waveform_fits_1..4.png`: verified rerun.
- `SHA256SUMS`: checksums for every distributed file except this checksum list.
- `run_bellmont.py`, `check_mtuq.py`, `tests/`: standalone source and tests.
- `results/results.json`: source, settings, versions, module path and checks.
- `results/channel_fits.json`: shifts, CC, per-window VR, weights and timings.
- `results/grid.npz`: all candidates, moments, misfits and positive-moment mask.
- `results/mechanism.png`, `results/waveform_fits_1..4.png`: new figures.

Run the bundled tests with `python -m unittest discover -s tests -v`.
Checksums intentionally detect edits to the frozen bundle; make a new example,
not in-place changes, when exploring different settings. Never update reference
values merely to make a failed reproduction pass.
