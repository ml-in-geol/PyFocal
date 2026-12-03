#!/usr/bin/env python3
"""Reproduce the frozen Bellmont 2012 native MTUQ/Instaseis benchmark.

No PyFocal imports, downloads, MPI, GMT, GUI, or source edits. Settings are fixed
on purpose: this is a reproducibility example, not a general inversion CLI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from check_mtuq import source_details, support_test

ROOT = Path(__file__).resolve().parent
COMPONENTS = ("Z", "R", "T")
PHASES = ("Regional_z", "Regional_r", "Regional_t")
DELTA, NPTS, PADDING = .5, 71, 20
MOMENT_REFERENCE = 1e14


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def bundle_path(relative):
    path = (ROOT / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(ROOT):
        raise ValueError(f"Nonportable or unsafe bundle path: {relative}")
    return path


def verify_files():
    count = 0
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        if hashlib.sha256(bundle_path(relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundle checksum mismatch: {relative}; extract a clean copy.")
        count += 1
    return count


def sample_trace(trace):
    values = np.asarray(trace.data, dtype=float)
    if np.ma.isMaskedArray(trace.data) or not np.isfinite(values).all():
        raise ValueError(f"Masked or nonfinite observation: {trace.id}")
    if len(values) < 2 or abs((len(values) - 1) * trace.stats.delta - 35) > .03:
        raise ValueError(f"Unexpected observation length: {trace.id}")
    return np.interp(np.arange(NPTS) * DELTA, trace.times(), values)


def load_observations():
    from obspy import UTCDateTime, read
    event = read_json(ROOT / "event.json")
    origin_time = UTCDateTime(event["origin_time"])
    stations = read_json(ROOT / "stations.json")
    if len(stations) != 40 or len({s["station"] for s in stations}) != 40:
        raise ValueError("This benchmark requires exactly 40 distinct stations.")
    for station in stations:
        traces, samples = [], []
        if [c["component"] for c in station["channels"]] != list(COMPONENTS):
            raise ValueError(f"Incomplete/reordered ZRT station: {station['station']}")
        for channel in station["channels"]:
            stream = read(str(bundle_path(channel["path"])), format="SAC")
            if len(stream) != 1:
                raise ValueError("Expected one trace per SAC file.")
            trace = stream[0]
            net, code, loc = station["station"].split(".")
            if (trace.stats.network, trace.stats.station, trace.stats.location) != (net, code, "" if loc == "--" else loc):
                raise ValueError(f"Station identity mismatch: {trace.id}")
            if not trace.stats.channel.endswith(channel["component"]):
                raise ValueError(f"Component mismatch: {trace.id}")
            if abs(trace.stats.starttime - UTCDateTime(channel["window_start_utc"])) > 1e-6:
                raise ValueError(f"Absolute window time mismatch: {trace.id}")
            if abs(float(trace.stats.starttime - origin_time) - channel["window_start_rel_s"]) > 1e-6:
                raise ValueError(f"Origin-relative time mismatch: {trace.id}")
            observed = sample_trace(trace)
            digest = hashlib.sha256(np.asarray(observed, dtype="<f8").tobytes()).hexdigest()
            if digest != channel["data_sha256"]:
                raise ValueError(f"2 Hz sample hash mismatch: {trace.id}")
            traces.append(trace)
            samples.append(observed)
        weight = 1 / np.sqrt(sum(float(d @ d) for d in samples))
        np.testing.assert_allclose(weight, station["amplitude_weight"], rtol=1e-12)
        station.update(traces=traces, observations=samples)
    return event, stations


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("mtuq", "numpy", "scipy", "obspy", "instaseis", "matplotlib")}


def check_environment():
    import instaseis  # noqa: F401
    from mtuq import WaveformMisfit  # noqa: F401
    from mtuq.greens_tensor.AxiSEM import GreensTensor  # noqa: F401
    try:
        support_test()
    except AssertionError as error:
        raise RuntimeError(
            "MTUQ's accelerated synthetic-energy support check FAILED.\n"
            f"Imported source: {source_details()['module']}\n"
            "See README.md. To repair ONLY this known bug, explicitly run:\n"
            "  python check_mtuq.py --apply-support-fix\n"
            "Then start a new process. The inversion runner never edits MTUQ."
        ) from error
    count = verify_files()
    event, stations = load_observations()
    print(f"PASS: {count} file hashes; 120/120 observation sample hashes; "
          "station weights and UTC window times; MTUQ lag support.", flush=True)
    print(f"Python {sys.version.split()[0]} | {json.dumps(versions(), sort_keys=True)}", flush=True)
    return event, stations


def validate_database(info):
    for key, value in read_json(ROOT / "database_identity.json").items():
        actual = info[key]
        if isinstance(value, (int, float)):
            np.testing.assert_allclose(actual, value, rtol=1e-10, atol=1e-10,
                                       err_msg=f"Wrong database attribute {key}")
        elif actual != value:
            raise ValueError(f"Wrong database {key}: {actual!r}; expected {value!r}.")


def prepare_inputs(event, stations, database):
    import instaseis
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core.util.attribdict import AttribDict
    from mtuq import Dataset, GreensTensorList, Origin, Station
    from mtuq.greens_tensor.AxiSEM import GreensTensor
    db = instaseis.open_db(str(database))
    validate_database(db.info)
    origin_time = UTCDateTime(event["origin_time"])
    origin = Origin(time=origin_time, latitude=event["latitude"], longitude=event["longitude"],
                    depth_in_m=event["depth_km"] * 1000)
    data, tensors, records = Dataset(), GreensTensorList(), []
    for item in stations:
        net, code, location = item["station"].split(".")
        location = "" if location == "--" else location
        station = Station(id=f"{net}.{code}.{location}", network=net, station=code,
                          location=location, latitude=item["latitude"], longitude=item["longitude"],
                          delta=DELTA, starttime=origin_time, npts=NPTS)
        gf = db.get_greens_function(epicentral_distance_in_degree=item["distance_deg"],
                source_depth_in_m=event["depth_km"] * 1000, origin_time=origin_time,
                kind="velocity", return_obspy_stream=True)
        processed_gf, stream = Stream(), Stream()
        weight = item["amplitude_weight"]
        for channel in gf:
            trace = item["traces"][COMPONENTS.index(channel.stats.channel[0])]
            processed = trace.copy()
            times = float(trace.stats.starttime - origin_time) + trace.times()
            gf_times = float(channel.stats.starttime - origin_time) + channel.times()
            # Preserve this CPS benchmark: CUT, then detrend/taper/filter.
            processed.data = np.interp(times, gf_times, channel.data, left=0, right=0)
            processed.detrend("linear")
            processed.taper(max_percentage=.10, type="hann")
            processed.filter("highpass", freq=.1, corners=3, zerophase=False)
            processed.filter("lowpass", freq=.5, corners=3, zerophase=False)
            samples = np.interp(np.arange(NPTS) * DELTA, processed.times(), processed.data)
            processed_gf.append(Trace(np.pad(samples * weight, (PADDING, PADDING)),
                dict(network=net, station=code, location=location, channel=channel.stats.channel,
                     delta=DELTA, starttime=origin_time - 10,
                     npts_padding_left=PADDING, npts_padding_right=PADDING)))
        tensor = GreensTensor(processed_gf, station=station, origin=origin, tags=[])
        tensor.azimuth = float(item["azimuth_deg"])
        tensor.tags = ["type:greens", "type:velocity", "units:m/s", "model:cus1d"]
        tensor._set_components(list(COMPONENTS))
        for i, (component, observed, channel) in enumerate(zip(COMPONENTS, item["observations"], item["channels"])):
            trace = Trace(observed * weight, dict(network=net, station=code, location=location,
                          channel=component, delta=DELTA, starttime=origin_time))
            trace.weight = 1.0
            trace.attrs = AttribDict(weight=1.0)
            stream.append(trace)
            records.append({key: value for key, value in item.items()
                            if key not in {"traces", "observations", "channels"}} | channel | {
                                "observed": observed,
                                "design": tensor._array[i, :, PADDING:-PADDING].T / weight})
        stream.station, stream.origin = station, origin
        data.append(stream)
        tensors.append(tensor)
        print(f"Prepared {len(data):2d}/40: {item['station']}", flush=True)
    return data, tensors, origin, records


def grid_points():
    return np.asarray([(s, d, r) for s in range(0, 360, 5)
                       for d in range(0, 91, 5) for r in range(-180, 180, 5)], dtype=float)


def profile_moments(coefficients, projections, normals, energies, batch=2048):
    moments, errors = np.zeros(len(coefficients)), np.zeros(len(coefficients))
    for start in range(0, len(coefficients), batch):
        c = coefficients[start:start + batch]
        numerator, denominator = np.zeros(len(c)), np.zeros(len(c))
        rows = np.arange(len(c))
        for station in range(len(projections)):
            for component in range(projections.shape[1]):
                p = c @ projections[station, component]
                lag = p.argmax(axis=1)  # Signed raw CC, as in native MTUQ.
                numerator += p[rows, lag]
                denominator += np.einsum("bi,bij,bj->b", c, normals[station, component, lag], c)
        amplitude = np.maximum(np.divide(numerator, denominator, out=np.zeros(len(c)),
                                         where=denominator > 0), 0)
        moments[start:start + len(c)] = amplitude * MOMENT_REFERENCE
        errors[start:start + len(c)] = energies.sum() - 2 * amplitude * numerator + amplitude**2 * denominator
    return moments, errors


def search(data, tensors, origin, output):
    from mtuq import MomentTensor, UnstructuredGrid, WaveformMisfit
    from mtuq.grid_search import grid_search
    from mtuq.misfit.waveform import level2
    from mtuq.util.math import to_mij
    points = grid_points()
    coefficients = to_mij(np.full(len(points), np.sqrt(2)), np.zeros(len(points)),
                          np.zeros(len(points)), points[:, 0], points[:, 2], np.cos(np.deg2rad(points[:, 1])))
    stations = data.get_stations()
    array = level2._get_data(data, stations, list(COMPONENTS))
    basis = level2._get_greens(tensors, stations, list(COMPONENTS)) * MOMENT_REFERENCE
    energies = level2._autocorr_1(array)
    projections = level2._corr_1_2(array, basis, [PADDING, PADDING])
    normals = level2._autocorr_2(basis, [PADDING, PADDING])
    moments, profiled = profile_moments(coefficients, projections, normals, energies)
    valid = np.isfinite(moments) & (moments > 0)
    if not valid.any():
        raise ValueError("No positive-moment solution.")
    sources = UnstructuredGrid(dims=("rho", "v", "w", "kappa", "sigma", "h"),
        coords=(np.maximum(moments, 1) * np.sqrt(2), np.zeros(len(points)), np.zeros(len(points)),
                points[:, 0], points[:, 2], np.cos(np.deg2rad(points[:, 1]))),
        callback=lambda *parameters: MomentTensor(to_mij(*parameters)))
    misfit = WaveformMisfit(norm="L2", time_shift_groups=list(COMPONENTS), time_shift_min=-10,
                            time_shift_max=10, level=2, normalize=True, verbose=0)
    print(f"Native MTUQ grid_search: {len(points):,} mechanisms", flush=True)
    start = time.monotonic()
    native = grid_search(data, tensors, misfit, origin, sources, msg_interval=10)
    values = np.asarray(native[0]).reshape(-1)
    if values.shape != moments.shape or not np.isfinite(values).all():
        raise ValueError("Unexpected native MTUQ result shape or nonfinite misfit.")
    np.testing.assert_allclose(values, profiled / energies.sum(), rtol=1e-8, atol=1e-8)
    best = int(np.argmin(np.where(valid, values, np.inf)))
    readable = float(misfit(data, tensors, sources.get(best), level=0)[0, 0])
    np.testing.assert_allclose(readable, values[best], rtol=1e-8, atol=1e-8)
    np.savez_compressed(output / "grid.npz", sdr_deg=points, moment_nm=moments,
                        normalized_misfit=values, positive_moment=valid)
    solution = dict(zip(("strike_deg", "dip_deg", "rake_deg"), points[best].tolist()))
    solution.update(scalar_moment_nm=float(moments[best]),
                    moment_magnitude=float((2 / 3) * (np.log10(moments[best]) - 9.1)),
                    variance_reduction=float(1 - values[best]), data_energy=float(energies.sum()),
                    sum_squared_residual=float(values[best] * energies.sum()), sample_count=int(array.size),
                    moment_tensor_USE_nm=(coefficients[best] * moments[best]).tolist())
    checks = {"candidates": len(points), "native_search_seconds": time.monotonic() - start,
              "profile_vs_native_max_absolute_error": float(np.max(np.abs(values - profiled / energies.sum()))),
              "level0_vs_level2_best_absolute_error": float(abs(readable - values[best]))}
    return solution, coefficients[best], checks


def shift_synthetic(values, lag):
    shifted = np.zeros_like(values)
    if lag > 0:
        shifted[lag:] = values[:-lag]
    elif lag < 0:
        shifted[:lag] = values[-lag:]
    else:
        shifted[:] = values
    return shifted


def fits_and_score(records, coefficient, moment):
    fits, sse, energy, raw_sse, raw_energy = [], 0., 0., 0., 0.
    for record in records:
        observed = record["observed"]
        unshifted = record["design"] @ coefficient * moment
        candidates = [shift_synthetic(unshifted, lag) for lag in range(-PADDING, PADDING + 1)]
        selected = int(np.argmax([observed @ s for s in candidates]))
        synthetic = candidates[selected]
        residual = float(np.sum((observed - synthetic)**2))
        signal = float(observed @ observed)
        denominator = float(np.linalg.norm(observed) * np.linalg.norm(synthetic))
        fits.append(record | {"synthetic": synthetic, "shift_s": (selected - PADDING) * DELTA,
                              "correlation": float(observed @ synthetic / denominator) if denominator else 0.,
                              "variance_reduction": 1 - residual / signal})
        sse += record["amplitude_weight"]**2 * residual
        energy += record["amplitude_weight"]**2 * signal
        raw_sse += residual
        raw_energy += signal
    return fits, {"variance_reduction": 1 - sse / energy,
                  "unweighted_variance_reduction": 1 - raw_sse / raw_energy}


def verify_reference(solution, fits):
    expected = read_json(ROOT / "reference/expected.json")["solution"]
    for key in ("strike_deg", "dip_deg", "rake_deg", "scalar_moment_nm", "moment_magnitude",
                "variance_reduction", "unweighted_variance_reduction"):
        np.testing.assert_allclose(solution[key], expected[key], rtol=1e-6, atol=1e-8,
                                   err_msg=f"Reference solution mismatch: {key}")
    old = {(f["station"], f["phase"]): f for f in read_json(ROOT / "reference/channel_fits.json")}
    for fit in fits:
        reference = old[fit["station"], fit["phase"]]
        for key in ("shift_s", "correlation", "variance_reduction"):
            np.testing.assert_allclose(fit[key], reference[key], rtol=1e-6, atol=1e-8,
                                       err_msg=f"Reference mismatch: {fit['station']} {fit['phase']} {key}")


def plots(fits, solution, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from obspy.imaging.beachball import beach
    sdr = [solution[key] for key in ("strike_deg", "dip_deg", "rake_deg")]
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.add_collection(beach(sdr, xy=(0, 0), width=1.7, facecolor="#0077bb", linewidth=1))
    ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
    ax.axis("off")
    ax.set_title(f"Bellmont 2012 | Native MTUQ\nSDR {sdr[0]:g}/{sdr[1]:g}/{sdr[2]:g} | depth 18.6 km\n"
                 f"Mw {solution['moment_magnitude']:.3f} | weighted VR {100 * solution['variance_reduction']:.3f}%")
    fig.tight_layout()
    fig.savefig(output / "mechanism.png", dpi=170)
    plt.close(fig)
    lookup = {(f["station"], f["component"]): f for f in fits}
    stations = sorted({f["station"] for f in fits},
                      key=lambda name: (lookup[name, "Z"]["distance_deg"], name))
    for page, offset in enumerate(range(0, len(stations), 10), 1):
        subset = stations[offset:offset + 10]
        fig, axes = plt.subplots(len(subset), 3, figsize=(13, 1.2 * len(subset) + 1.3), squeeze=False)
        for row, station in enumerate(subset):
            for col, component in enumerate(COMPONENTS):
                fit = lookup[station, component]
                scale = max(np.max(np.abs(fit["observed"])), np.max(np.abs(fit["synthetic"])), 1e-30)
                ax = axes[row, col]
                times = np.arange(NPTS) * DELTA
                ax.plot(times, fit["observed"] / scale, color="black", lw=.8, label="Observed")
                ax.plot(times, fit["synthetic"] / scale, color="#cc3311", lw=.8, label="MTUQ")
                ax.text(.99, .96, f"{fit['shift_s']:+.1f} s | CC {fit['correlation']:.2f}",
                        ha="right", va="top", transform=ax.transAxes, fontsize=8)
                ax.set(xlim=(0, 35), ylim=(-1.3, 1.3), yticks=[])
                ax.spines[["left", "right", "top"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(f"{station}\n{fit['distance_deg']:.2f} deg | Az {fit['azimuth_deg']:.0f}", fontsize=8)
                if row == 0:
                    ax.set_title(("Rayleigh Z", "Rayleigh R", "Love T")[col])
                if row == len(subset) - 1:
                    ax.set_xlabel("Seconds from component window start")
                else:
                    ax.set_xticklabels([])
        axes[0, 1].legend(loc="lower center", bbox_to_anchor=(.5, 1.4), ncol=2, frameon=False)
        fig.suptitle(f"Bellmont 2012 | 2-10 s velocity | native MTUQ | page {page}\n"
                     "One display amplitude scale per panel; ONLY synthetics are shifted")
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(output / f"waveform_fits_{page}.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Check environment and data without a database")
    parser.add_argument("--database", type=Path, help="Local CUS mean 1D 2 s Instaseis database")
    parser.add_argument("--output", type=Path, default=ROOT / "results", help="New output directory; never overwrites results")
    args = parser.parse_args()
    if not args.check_only and args.database is None:
        parser.error("--database is required unless --check-only is used")
    start = time.monotonic()
    event, stations = check_environment()
    if args.check_only:
        return
    database = args.database.expanduser().resolve()
    if not database.is_dir():
        parser.error(f"Database directory not found: {database}")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    data, tensors, origin, records = prepare_inputs(event, stations, database)
    solution, coefficient, checks = search(data, tensors, origin, output)
    fits, score = fits_and_score(records, coefficient, solution["scalar_moment_nm"])
    np.testing.assert_allclose(score["variance_reduction"], solution["variance_reduction"], atol=1e-9, rtol=0)
    solution.update(score)
    payload = {"event": event, "station_count": len(data), "channel_count": len(fits),
               "solution": solution, "checks": checks, "settings": read_json(ROOT / "settings.json"),
               "created_utc": datetime.now(timezone.utc).isoformat(), "versions": versions(),
               "mtuq_support": source_details(), "elapsed_seconds": time.monotonic() - start}
    write_json(output / "results.json", payload)
    write_json(output / "channel_fits.json", [{k: v for k, v in f.items()
               if k not in {"observed", "synthetic", "design"}} for f in fits])
    plots(fits, solution, output)
    verify_reference(solution, fits)
    print("PASS: native/profiled misfits, readable/accelerated misfits, reference source, and ALL 120 channel fits.")
    print(json.dumps(solution, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
