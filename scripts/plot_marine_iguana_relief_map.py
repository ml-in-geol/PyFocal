#!/usr/bin/env python3
"""Map the saved best joint full MT over NOAA ETOPO2022 shaded relief."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, LightSource, Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import requests
from scipy.io import netcdf_file

from report_marine_iguana_fixed_mt import draw_tensor

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion/corrected_10-20s/fixed_lag_full_mt'
URL = ('https://oceanwatch.pifsc.noaa.gov/erddap/griddap/ETOPO_2022_v1_15s.nc?'
       'z[(-1.6):1:(1.8)][(267.7):1:(271.6)]')
SOURCE = 'https://www.ncei.noaa.gov/products/etopo-global-relief-model'
DOI = 'https://doi.org/10.25921/fd45-gt74'
EXTENT = (-92.15, -90.35, -1.15, .55)
CONTEXT = (-92.2, -89.1, -1.5, 1.8)
INK = '#203843'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relief(output):
    folder = output/'data'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'ETOPO2022_galapagos_15s.nc'
    if not path.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if not response.content.startswith(b'CDF'):
            raise ValueError('Expected a numeric NetCDF classic relief grid')
        temporary = path.with_suffix('.part')
        temporary.write_bytes(response.content)
        temporary.replace(path)
    with netcdf_file(path, mmap=False) as ds:
        lon = np.asarray(ds.variables['longitude'].data, float).copy()
        lat = np.asarray(ds.variables['latitude'].data, float).copy()
        var = ds.variables['z']
        z = np.asarray(var.data, float).copy()
        z = z*float(getattr(var, 'scale_factor', 1.)) + float(getattr(var, 'add_offset', 0.))
    lon = np.where(lon > 180., lon-360., lon)
    assert z.shape == (len(lat), len(lon))
    assert np.all(np.diff(lon) > 0) and np.all(np.diff(lat) > 0)
    assert np.isfinite(z).all() and -12000 < z.min() < -1000 and 1000 < z.max() < 9000
    dx, dy = float(np.median(np.diff(lon))), float(np.median(np.diff(lat)))
    np.testing.assert_allclose([dx, dy], [1/240, 1/240], atol=1e-9)
    vmin, vmax = -4500., 2000.
    stops = [(-4500, '#154464'), (-3200, '#286684'), (-2000, '#568ba1'),
        (-1000, '#84b2bf'), (-200, '#bfd8db'), (-1, '#dbe9e5'),
        (0, '#ddd8b5'), (250, '#b7bf8f'), (700, '#a8ad83'),
        (1200, '#aa9d82'), (1650, '#c5beb0'), (2000, '#e4e1d9')]
    cmap = LinearSegmentedColormap.from_list('etopo_land_ocean',
        [((e-vmin)/(vmax-vmin), c) for e, c in stops], N=4096)
    norm = Normalize(vmin, vmax)
    # Latitude is ascending: reverse to north-first for standard image shading.
    north_first = z[::-1]
    base_rgb = cmap(norm(north_first))[..., :3]
    meters_per_degree = 111194.9266
    ls = LightSource(azdeg=315, altdeg=40)
    shaded = ls.shade_rgb(base_rgb, north_first, blend_mode='soft', vert_exag=2.,
        dx=dx*meters_per_degree*np.cos(np.deg2rad(np.mean(lat))), dy=dy*meters_per_degree)
    edges = [lon[0]-dx/2, lon[-1]+dx/2, lat[0]-dy/2, lat[-1]+dy/2]
    return lon, lat, z, shaded, edges, cmap, norm, path


def halo(width=2.5, color='white'):
    return [patheffects.withStroke(linewidth=width, foreground=color, alpha=.88)]


def render(output, root, summary, dem, at_epicenter=False):
    lon, lat, z, rgb, edges, cmap, norm, dem_path = dem
    event = root['event']
    best = summary['solutions']['full']
    ex, ey = event['longitude'], event['latitude']
    fig = plt.figure(figsize=(10.4, 9.1), facecolor='white')
    ax = fig.add_axes([.075, .12, .775, .79])
    ax.imshow(rgb, origin='upper', extent=edges, interpolation='bilinear', zorder=0)
    ax.contour(lon, lat, z, levels=[0.], colors=[INK], linewidths=.65, zorder=2)
    ax.set(xlim=EXTENT[:2], ylim=EXTENT[2:])
    ax.set_aspect(1/np.cos(np.deg2rad(np.mean(EXTENT[2:]))))
    ax.xaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f'{abs(value):g}°W'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos:
        '0°' if abs(value) < 1e-9 else f'{abs(value):g}°'+('N' if value > 0 else 'S')))
    ax.tick_params(labelsize=10, direction='out', color=INK)
    ax.grid(color='white', linewidth=.55, alpha=.35, linestyle=':', zorder=1)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(.9)
    labels = [('Fernandina', -91.61, -.59, 0), ('Isabela', -91.02, -.52, -26),
              ('Santiago', -90.72, -.10, 0)]
    for text, x, y, rotation in labels:
        ax.text(x, y, text, color=INK, fontsize=12, fontstyle='italic',
            ha='center', va='center', rotation=rotation, zorder=5, path_effects=halo(3.))
    if at_epicenter:
        cx, cy, radius = ex, ey, .105
    else:
        cx, cy, radius = -91.94, -.09, .135
        ax.plot([cx+.092, ex], [cy-.092, ey], color='white', lw=2.6, zorder=6)
        ax.plot([cx+.092, ex], [cy-.092, ey], color=INK, lw=1., zorder=7)
        ax.scatter([ex], [ey], s=36, facecolor=INK, edgecolor='white', linewidth=1.1, zorder=9)
    ball = ax.inset_axes([cx-radius, cy-radius, 2*radius, 2*radius], transform=ax.transData, zorder=8)
    ball.patch.set_alpha(0.)
    draw_tensor(ball, best, '#c95125')
    ball.set(xlim=(-.85, .85), ylim=(-.85, .85), aspect='equal')
    ball.axis('off')
    ax.text(cx, cy+radius*1.12, 'N', ha='center', va='bottom', fontsize=9,
        color=INK, zorder=9, path_effects=halo(2.))
    ax.text(cx, cy+radius*1.58, f"Full MT · Mw {best['moment_magnitude']:.2f}",
        ha='center', va='bottom', fontsize=10, weight='semibold', color=INK,
        zorder=9, path_effects=halo(3.))
    if not at_epicenter:
        ax.text(-92.075, -.43, 'Relocated epicenter', fontsize=9, color=INK,
            ha='left', va='center', zorder=8, path_effects=halo(2.5))
    # Geographic context, from the same numeric DEM, with main-map extent.
    inset = ax.inset_axes([.025, .025, .285, .285], zorder=10)
    inset.imshow(rgb, origin='upper', extent=edges, interpolation='bilinear')
    inset.contour(lon, lat, z, levels=[0.], colors=[INK], linewidths=.4)
    inset.set(xlim=CONTEXT[:2], ylim=CONTEXT[2:], aspect='equal', xticks=[], yticks=[])
    inset.add_patch(Rectangle((EXTENT[0], EXTENT[2]), EXTENT[1]-EXTENT[0],
        EXTENT[3]-EXTENT[2], fill=False, edgecolor='#a93d22', linewidth=1.))
    inset.scatter([ex], [ey], s=8, color='#a93d22', zorder=5)
    inset.text(.5, .975, 'Galápagos', transform=inset.transAxes, ha='center', va='top',
        fontsize=9, color=INK, path_effects=halo(2.5))
    for spine in inset.spines.values():
        spine.set_edgecolor(INK)
    # 50-km scale on the equatorial local equirectangular map.
    scale_lat, scale_x = -1.06, -90.99
    segment = 25000/(111194.9266*np.cos(np.deg2rad(scale_lat)))
    for j, color in enumerate(('white', INK)):
        ax.add_patch(Rectangle((scale_x+j*segment, scale_lat), segment, .012,
            facecolor=color, edgecolor=INK, linewidth=.7, zorder=6))
    for x, text in [(scale_x, '0'), (scale_x+2*segment, '50 km')]:
        ax.text(x, scale_lat+.025, text, ha='center', va='bottom', fontsize=8.5,
            color=INK, zorder=6, path_effects=halo(2.))
    cax = fig.add_axes([.89, .22, .025, .52])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    ticks = [-4000, -3000, -2000, -1000, 0, 1000, 2000]
    colorbar.set_ticks(ticks, labels=[f'{x/1000:g}' for x in ticks])
    colorbar.set_label('Elevation / bathymetry (km, EGM2008)', fontsize=10, labelpad=10)
    colorbar.ax.tick_params(labelsize=9)
    fig.suptitle('Fernandina earthquake · 2 March 2024', x=.46, y=.978,
        fontsize=17, weight='semibold', color=INK)
    fig.text(.46, .94, f"Marine IGUANA · full moment tensor · 10–20 s · depth {summary['depth_km']:.2f} km · VR {100*best['variance_reduction']:.2f}%",
        ha='center', fontsize=10.5, color=INK)
    placement = ('Beachball centered on the relocated epicenter.' if at_epicenter else
        'Beachball offset for clarity; leader and dot mark the relocated epicenter.')
    fig.text(.075, .065, placement+'  Lower hemisphere; isotropic moment retained.', fontsize=8.5, color=INK)
    fig.text(.075, .042, 'Relief: NOAA ETOPO 2022, 15 arcsec. Shading: illumination 315°/40°, vertical factor 2.',
        fontsize=8.2, color='#4c5b60')
    fig.text(.075, .022, 'Source: fixed-lag full MT from the highest-VR joint DC run; this is a conditional source estimate.',
        fontsize=8.2, color='#4c5b60')
    name = 'best_full_mt_relief_map'+('_at_epicenter' if at_epicenter else '')
    fig.savefig(output/(name+'.png'), dpi=300, facecolor='white')
    fig.savefig(output/(name+'.pdf'), dpi=300, facecolor='white',
        metadata={'Title': 'Fernandina full moment tensor on ETOPO 2022 shaded relief',
                  'Subject': 'Marine IGUANA;2March2024;fulltensor;isotropicretained'})
    plt.close(fig)
    return [output/(name+'.png'), output/(name+'.pdf')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    base = args.base.resolve()
    output = (args.output or base/'maps').resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_path = base/'joint_10s/summary.json'
    root_path = base/'summary.json'
    summary, root = json.loads(source_path.read_text()), json.loads(root_path.read_text())
    dem = relief(output)
    files = render(output, root, summary, dem)
    files += render(output, root, summary, dem, at_epicenter=True)
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(), source_case='joint_10s',
        source_solution='full', event=root['event'], moment_components_nm=summary['solutions']['full']['moment_components_nm'],
        tensor_radiation='All six components in n.T M n; isotropic part retained',
        relief=dict(name='NOAAETOPO2022v1,15arcsecond', url=URL, citation=SOURCE, doi=DOI,
            vertical_datum='EGM2008heightinmeters', file=str(dem[-1]), sha256=sha(dem[-1]),
            grid_shape=list(dem[2].shape), spacing_arcsec=[15., 15.],
            actual_bounds_degrees=[float(dem[0][0]), float(dem[0][-1]), float(dem[1][0]), float(dem[1][-1])],
            elevation_min_max_m=[float(dem[2].min()), float(dem[2].max())]),
        map_extent=EXTENT, context_extent=CONTEXT, projection='Local equatorial equirectangular; north up',
        source_hashes={str(p): sha(p) for p in [source_path, root_path, Path(__file__), ROOT/'scripts/report_marine_iguana_fixed_mt.py']},
        output_hashes={str(p): sha(p) for p in files})
    (output/'map_provenance.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(dict(outputs=[str(p) for p in files], grid_shape=record['relief']['grid_shape'],
        elevation_range_m=record['relief']['elevation_min_max_m']), indent=2))


if __name__ == '__main__':
    main()
