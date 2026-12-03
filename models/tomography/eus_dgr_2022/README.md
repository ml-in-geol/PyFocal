# EUS-DGR-2022 Path Models

## Provenance

Chai, C., Ammon, C. J., Maceira, M., and Herrmann, R. B. (2022),
*Crust and Upper Mantle Structure Beneath the Eastern United States*,
Geochemistry, Geophysics, Geosystems, 23, e2021GC010233.
Publication: https://doi.org/10.1029/2021GC010233
Model repository: https://doi.org/10.17611/dp/emc.2023.eusdgr2022.1

Official EarthScope release (downloaded 2026-10-20):
https://data.earthscope.org/archive/seismology/products/emc/netcdf/EUS-DGR-2022.r0.0-n4c.nc

- Release: r0.0, NETCDF4_CLASSIC, 568321 bytes.
- SHA256: `b4b3789e6b0e911a717064253fe8e919b7a8310433cd024b517e6fb44bc0bae7`.
- Longitude: -104.5 to -67.5 degrees; latitude: 25.5 to 49.5 degrees.
- Horizontal grid: 1 degree; 99 nonuniform depths from 1 to 2048 km below surface.
- Property array order: depth, latitude, longitude.
- Vp/Vs: km/s. Published density: kg/m3, converted to g/cm3 for PyFK.
- `metadata.geojson` is a snapshot of the official EarthScope catalog metadata.

The binary model is not committed or bundled. Download an optional verified copy:

```bash
python -m pip install -e '.[tomography]'
python scripts/download_eus_dgr.py \
  --directory models/tomography/eus_dgr_2022
```

Without `--directory`, the downloader uses PyFocal's user cache. Discovery checks
that cache, this source-tree directory, and the `PYFOCAL_EUS_DGR_DATA` environment
variable (a NetCDF **file**, not a directory). Explicit missing paths fail rather
than silently falling back to another model.

## PyFocal Approximation

Select forward solver `pyfk`, model mode `eus_dgr_2022_path_average`, and this
NetCDF file in Inversion Setup. The existing PyFK `.nd` model path provides the
deep continuation; it is not used for the EUS upper layers. This backend requires
optional `h5py`, not NetCDF4 or xarray. A saved project retains these options.

1. Sample the source-receiver great circle at equal-length segment midpoints
   (10 km maximum spacing in the Illinois experiment).
2. Bilinearly interpolate horizontal Vp, Vs, and density at every sampled point.
   Never extrapolate outside geographic coverage or average away fluid cells.
3. Use the published depth coordinates as layer boundaries, with properties
   linearly interpolated at layer midpoints. Extend the first 1-km value to the
   surface, explicitly; no additional sediment layer is invented.
4. Average each material property arithmetically along the path at fixed depth.
   This is structural averaging, not dispersion-based averaging or a 3D solver.
5. Use the EUS average above the requested splice (60 km in these runs) and
   `models/velocity/crust1_cus_mean.nd` below it, truncated at 800 km for PyFK.
6. Assign Qkappa=1456 and Qmu=600 above the splice. These are explicit assumptions,
   not EUS-DGR measurements. The deep continuation retains its original Q.
   CRUST1 comparison runs used Qkappa=1446 in their upper-mantle layers, a small
   attenuation difference; this is not a perfectly Q-matched experiment.
7. Pass unflattened layers to PyFK and let PyFK apply Earth flattening once.

Generated `.nd` files, sampled points, input hashes, and layer properties are
cached with parameter-dependent keys. Changing endpoints, spacing, splice, Q,
or the model revision invalidates the path cache. Numerical Green's functions
in the experiment also have model- and depth-dependent checksummed cache keys.

## Resolution And Interpretation

The model jointly uses receiver functions, Rayleigh-wave dispersion, and gravity.
Its dispersion observations span 3-250 s; Vp/Vs was held fixed and density was
coupled empirically. A 2-10 s inversion therefore includes periods shorter than
the shortest dispersion constraint. The 1-degree grid and the first depth at
1 km do not resolve detailed local sediments or near-station structure. Love
dispersion was not directly inverted. Path-averaged synthetics cannot reproduce
full 3D scattering, focusing, or laterally varying ray paths.

## Illinois Rerun Protocol

`scripts/run_illinois_eus_dgr.py` reruns all nine Illinois events at 2-30 km in
2-km steps, with 5-degree SDR grids, 2-10 s velocity waveforms, 35-s regional
windows, station-balanced weights, and candidate/channel-specific synthetic-only
shifts limited to +/-10 s. It reuses the original response-corrected observations
and the audited PhaseNet+ polarity signs/confidences; it does not repick signs.

Matched results freeze the previous CRUST1 joint-selected waveform masks. Main
joint runs use EUS path-specific P takeoff geometry; `joint_fixed_rays` keeps the
old CRUST1 rays to isolate waveform-model effects. A separate, monotonically
CC-pruned sensitivity retains only channels with CC >=0.5 at its own best fit.
It can remove channels from the matched mask, but is **not** a fresh search of
every originally downloaded station. Compare different models using matched
masks, not VR values from differently screened data.

`scripts/run_standard_eus_validation.py` repeats Standard's fixed 15-window
union and five-window sensitivity, six polarity weights, 19 physical-site,
15 spatial-cluster, and four azimuth-sector holdouts. It keeps the exact same
fixed-CUS takeoff geometry as the earlier controlled tests. All data at a held
site/block are removed before selecting mechanism, moment, and depth. Weight
sweeps are sensitivity tests, not a way to select an optimal weight from these
same holdouts. The waveform mask was selected before validation, not nested.

Runtime outputs and GUI projects are separate from previous experiments under
`pyfocal_runs/validation/illinois_eus_dgr_20261020_v2/` and remain excluded from Git.
The unsuffixed directory contains the interrupted diagnostic run that exposed
critical-slowness roundoff in the bundled PyFK ray routine. It is not a completed
scientific result. The v2 run uses the rebuilt fix and a fresh numerical GF cache.
