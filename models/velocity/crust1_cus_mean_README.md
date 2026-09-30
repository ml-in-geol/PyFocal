# CRUST1.0-Derived Central United States Mean 1-D Model

## Files

- `crust1_cus_mean.nd`: readable, TauP-style depth model. Columns are depth below local surface (km), Vp (km/s), Vs (km/s), density (g/cm3), Qkappa, and Qmu.
- `crust1_cus_mean.bm`: SI-unit AxiSEM external background model converted from the `.nd` file.
- `crust1_cus_mean_upper_50km_vp_vs.png`: Vp and Vs plot for the upper 50 km.

## Purpose and Scope

This is a representative 1-D Central United States background model for first-pass synthetic calculations. It is **not** the three-dimensional Central United States Velocity Model (CUSVM), and it should not be interpreted as a location-specific crustal profile or as a replacement for CUSVM in regional wave-propagation work.

The CRUST1.0 averaging region was chosen to approximate the archived CUSVM study area. CUSVM covers parts of Arkansas, Mississippi, Alabama, Illinois, Missouri, Kentucky, and Tennessee, including the New Madrid Seismic Zone. The present model only uses that geographic context; no CUSVM material parameters were incorporated.

## Geographic Averaging Region

The model-generation record defines the following approximate Central United States box:

| Quantity | Value |
|---|---:|
| Latitude | 33.1 to 39.9 deg N |
| Longitude | 92.9 to 85.1 deg W |
| CRUST1.0 cells averaged | 56 one-degree cells |

These bounds and the 56-cell count are retained exactly from the model construction. They describe an areal average, not a point model.

## Source Models and Method

### CRUST1.0 crust

The crustal portion is derived from CRUST1.0, a global 1-by-1 degree crustal model. For each selected grid cell, sea-level-relative CRUST1.0 boundaries were converted to depth below local surface/topography. Layer thicknesses were then averaged across all 56 cells, including zero thickness where a layer is absent. Vp, Vs, and density were thickness-weighted over the cells in which each layer is present.

The mean CRUST1.0 Pn/Sn/density values form the uppermost mantle immediately beneath the mean Moho. The resulting mean Moho is 41.626 km below local surface.

### PREM continuation

Below 60 km, the model is spliced to the local PREM `.nd` profile that was available when this model was generated. This continuation is included so the model can support full-depth AxiSEM/TauP workflows; it is not a CUS-specific mantle model.

## Upper-Crust Summary

| Layer | Mean thickness (km) | Vp (km/s) | Vs (km/s) | Density (g/cm3) | Cells present |
|---|---:|---:|---:|---:|---:|
| upper sediment | 0.611 | 2.500 | 1.070 | 2.110 | 55/56 |
| middle sediment | 1.496 | 4.600 | 2.590 | 2.460 | 44/56 |
| lower sediment | 0.104 | 5.000 | 2.880 | 2.540 | 4/56 |
| upper crust | 12.799 | 6.100 | 3.531 | 2.738 | 56/56 |
| middle crust | 14.226 | 6.490 | 3.707 | 2.825 | 56/56 |
| lower crust | 12.389 | 6.908 | 3.934 | 2.922 | 56/56 |

Mean uppermost-mantle values beneath the Moho are Vp = 8.179 km/s, Vs = 4.536 km/s, and density = 3.368 g/cm3.

## AxiSEM `.bm` Conversion

`crust1_cus_mean.bm` was derived from the `.nd` file as follows:

- `radius_m = (6371.0 - depth_km) * 1000`
- `rho_kg_m3 = rho_g_cm3 * 1000`
- `vp_m_s = vp_km_s * 1000`
- `vs_m_s = vs_km_s * 1000`
- `QKAPPA = 57827` in all layers, following the local AxiSEM external-model convention used during conversion
- `QMU` is copied from the `.nd` shear-Q column and is zero where `Vs = 0`

The `.bm` file is the appropriate starting point for classic AxiSEM/AxiSEM3D external background-model workflows. The `.nd` file is retained as a human-readable intermediate representation.

## References

1. Laske, G., G. Masters, Z. Ma, and M. Pasyanos (2013). Update on CRUST1.0 - A 1-degree Global Model of Earth's Crust. *Geophysical Research Abstracts*, 15, EGU2013-2658. Model catalogue: https://doi.org/10.17611/DP/emccrust10
2. Ramírez-Guzmán, L., O. S. Boyd, S. H. Hartzell, and R. A. Williams (2012). Seismic velocity model of the central United States (Version 1): Description and simulation of the 18 April 2008 Mt. Carmel, Illinois, earthquake. *Bulletin of the Seismological Society of America*, 102(6), 2622-2645. https://doi.org/10.1785/0120110303
3. Dziewonski, A. M., and D. L. Anderson (1981). Preliminary reference Earth model. *Physics of the Earth and Planetary Interiors*, 25(4), 297-356. https://doi.org/10.1016/0031-9201(81)90046-7

## Caveats

- A 1-degree CRUST1.0 average smooths major lateral variations in sediment thickness, basement depth, crustal thickness, and crystalline velocities across the Central United States.
- The 60 km PREM splice is a global reference-model continuation, not a regional mantle constraint.
- This model is suitable for first-pass long-period calculations. Regional waveform inversions should assess sensitivity to crustal structure and use a local 3-D model where the required period band and data coverage justify it.
