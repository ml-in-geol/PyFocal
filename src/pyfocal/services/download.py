from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from pyfocal.models import DownloadRequest
from pyfocal.utils import AppLogger
from pyfocal.utils import ensure_event_layout, write_event_metadata


class WaveformDownloader:
    """Download waveform data through ObsPy FDSN clients when available."""
    def __init__(self, logger: AppLogger | None = None) -> None:
        self.logger = logger

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger.log(message)

    def download(
        self, req: DownloadRequest, *, on_progress: Callable[[str], None] | None = None
    ) -> tuple[Path, str]:
        """Fetch and process waveforms, reporting work on the calling thread."""
        def report(message: str) -> None:
            if on_progress is not None:
                on_progress(message)

        output_root = self._output_root(req)
        event_root = ensure_event_layout(output_root, req.event)
        if not (event_root / "metadata" / "event.json").is_file():
            write_event_metadata(event_root, req.event)

        origin_utc = self._as_utc(req.event.origin_time)
        start_dt = origin_utc - timedelta(seconds=req.before_origin_s)
        end_dt = origin_utc + timedelta(seconds=req.after_origin_s)

        try:
            from obspy import UTCDateTime
            from obspy.clients.fdsn import Client
        except Exception as exc:
            self._log(f"ObsPy unavailable for download: {exc}")
            return (
                event_root,
                f"ObsPy unavailable ({exc}). Created directory scaffold only at {event_root}.",
            )

        raw_dir = event_root / "waveforms" / "raw"
        report(f"Connecting to {req.provider}…")
        client = Client(req.provider)

        mseed_path = raw_dir / "waveforms.mseed"
        inventory_path = raw_dir / "stations.xml"
        self._log(
            f"Download request provider={req.provider} net={req.network} sta={req.station} "
            f"loc={req.location} chan={req.channel} radius={req.min_epicentral_distance_deg}-{req.max_epicentral_distance_deg}"
        )
        report(f"Querying {req.provider} for stations and instrument responses…")
        inv = self._get_station_inventory(client, req, UTCDateTime(start_dt), UTCDateTime(end_dt), level="response")
        stations = [(net.code, sta.code) for net in inv for sta in net]
        self._log(f"Download station query returned {len(stations)} stations")

        streams = []
        for index, (network, station) in enumerate(stations, start=1):
            report(f"Requesting waveforms for {network}.{station} (station {index}/{len(stations)})…")
            try:
                st = client.get_waveforms(
                    network=network,
                    station=station,
                    location=req.location,
                    channel=req.channel,
                    starttime=UTCDateTime(start_dt),
                    endtime=UTCDateTime(end_dt),
                    attach_response=True,
                )
                if len(st) > 0:
                    streams.append(st)
            except Exception as exc:
                self._log(f"Waveform request failed for {network}.{station}: {exc}")

        # Do not replace a prior, usable download with an empty response. This
        # is common for temporary outages and makes retrying safe.
        if not streams:
            self._log("No waveform traces were returned; existing data were left intact.")
            return (
                event_root,
                "No waveform data were returned by the provider. Existing raw and "
                "processed data for this event were left unchanged.",
            )

        merged = streams[0]
        for st in streams[1:]:
            merged += st
        staging_dir = event_root / "waveforms" / f".download-staging-{uuid4().hex}"
        staged_raw = staging_dir / "raw"
        staged_processed = staging_dir / "processed"
        staged_raw.mkdir(parents=True)
        staged_processed.mkdir()
        try:
            report("Writing raw waveforms (MiniSEED) and station metadata (StationXML)…")
            merged.write(str(staged_raw / mseed_path.name), format="MSEED")
            inv.write(str(staged_raw / inventory_path.name), format="STATIONXML")
            report("Checking waveform continuity before instrument response removal…")
            processed_count = self._process_and_write_sac(merged, inv, req, staged_processed, on_progress=on_progress)
            if processed_count == 0:
                return (
                    event_root,
                    "Downloaded traces could not be processed. Existing raw and processed "
                    f"data were left unchanged. Diagnostic files were retained at {staging_dir}.",
                )
            report("Moving the completed waveform files into the event directory…")
            archive_dir = self._promote_download(staging_dir, event_root / "waveforms")
        except Exception as exc:
            raise RuntimeError(
                f"Download replacement failed; prior waveform data were preserved. "
                f"Diagnostic files remain at {staging_dir}: {exc}"
            ) from exc
        write_event_metadata(event_root, req.event)
        self._log(f"Download wrote {len(streams)} station waveform groups to {mseed_path}")
        processed_dir = event_root / "waveforms" / "processed"
        self._log(f"Processing wrote {processed_count} SAC files to {processed_dir}")
        return (
            event_root,
            (
                f"Downloaded {len(streams)} station waveform groups to {mseed_path} and {inventory_path}. "
                f"Processed {processed_count} SAC files in {processed_dir}."
                + (f" Replaced products were archived at {archive_dir}." if archive_dir else "")
            ),
        )

    def preview_stations(self, req: DownloadRequest) -> tuple[list[tuple[float, float, str]], str]:
        origin_utc = self._as_utc(req.event.origin_time)
        start_dt = origin_utc - timedelta(seconds=req.before_origin_s)
        end_dt = origin_utc + timedelta(seconds=req.after_origin_s)
        cache_path = self._preview_cache_path(req)
        cached = self._load_preview_cache(cache_path)
        if cached is not None:
            self._log(f"Preview cache hit: {cache_path}")
            return cached, f"Station preview: {len(cached)} stations (cached)."
        self._log(f"Preview cache miss: {cache_path}")

        try:
            from obspy import UTCDateTime
            from obspy.clients.fdsn import Client
        except Exception as exc:
            self._log(f"ObsPy unavailable for station preview: {exc}")
            return [], f"ObsPy unavailable for station preview ({exc})."

        client = Client(req.provider)
        self._log(
            f"Preview request provider={req.provider} net={req.network} sta={req.station} "
            f"loc={req.location} chan={req.channel} radius={req.min_epicentral_distance_deg}-{req.max_epicentral_distance_deg}"
        )
        inv = self._get_station_inventory(client, req, UTCDateTime(start_dt), UTCDateTime(end_dt), level="station")

        points: list[tuple[float, float, str]] = []
        for net in inv:
            for sta in net:
                if sta.latitude is None or sta.longitude is None:
                    continue
                points.append((float(sta.latitude), float(sta.longitude), f"{net.code}.{sta.code}"))
        self._write_preview_cache(cache_path, points)
        self._log(f"Preview query returned {len(points)} stations")

        return points, f"Station preview: {len(points)} stations for channel pattern {req.channel}."

    def _preview_cache_path(self, req: DownloadRequest) -> Path:
        cache_root = self._output_root(req) / "cache" / "station_previews"
        cache_root.mkdir(parents=True, exist_ok=True)

        key_fields = {
            "event_id": req.event.event_id,
            "origin_time": req.event.origin_time.isoformat(),
            "provider": req.provider,
            "network": req.network,
            "station": req.station,
            "location": req.location,
            "channel": req.channel,
            "before_origin_s": req.before_origin_s,
            "after_origin_s": req.after_origin_s,
            "min_epi_deg": req.min_epicentral_distance_deg,
            "max_epi_deg": req.max_epicentral_distance_deg,
        }
        digest = hashlib.sha256(json.dumps(key_fields, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return cache_root / f"{req.event.event_id}_{digest}.json"

    def _load_preview_cache(self, cache_path: Path) -> list[tuple[float, float, str]] | None:
        if not cache_path.exists():
            return None
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return None

        points: list[tuple[float, float, str]] = []
        for item in raw:
            if not isinstance(item, list | tuple) or len(item) != 3:
                continue
            lat, lon, code = item
            points.append((float(lat), float(lon), str(code)))
        return points

    def _write_preview_cache(self, cache_path: Path, points: list[tuple[float, float, str]]) -> None:
        payload = [[lat, lon, code] for lat, lon, code in points]
        cache_path.write_text(json.dumps(payload), encoding="utf-8")

    @staticmethod
    def _output_root(req: DownloadRequest) -> Path:
        return Path(req.output_root).expanduser().resolve()

    @staticmethod
    def _promote_download(staging_dir: Path, waveforms_dir: Path) -> Path | None:
        """Replace only generated products, with rollback and retained history."""
        archive_dir = waveforms_dir / ".pyfocal-download-history" / uuid4().hex
        new_files = [
            staging_dir / "raw" / "waveforms.mseed",
            staging_dir / "raw" / "stations.xml",
            staging_dir / "processing.json",
            *sorted((staging_dir / "processed").glob("*.sac")),
        ]
        new_files = [path for path in new_files if path.is_file()]
        old_files = [
            waveforms_dir / "raw" / "waveforms.mseed",
            waveforms_dir / "raw" / "stations.xml",
            waveforms_dir / "processing.json",
            *[
                path for path in (waveforms_dir / "processed").iterdir()
                if path.is_file() and path.suffix.lower() == ".sac"
            ],
        ]
        archived_old: list[tuple[Path, Path]] = []
        moved_new: list[tuple[Path, Path]] = []
        try:
            for old in old_files:
                if not old.is_file():
                    continue
                archived = archive_dir / old.relative_to(waveforms_dir)
                archived.parent.mkdir(parents=True, exist_ok=True)
                old.replace(archived)
                archived_old.append((old, archived))
            for staged in new_files:
                destination = waveforms_dir / staged.relative_to(staging_dir)
                destination.parent.mkdir(parents=True, exist_ok=True)
                staged.replace(destination)
                moved_new.append((staged, destination))
        except Exception:
            for staged, destination in reversed(moved_new):
                destination.replace(staged)
            for old, archived in reversed(archived_old):
                archived.replace(old)
            raise
        for directory in (staging_dir / "raw", staging_dir / "processed", staging_dir):
            try:
                directory.rmdir()
            except OSError:
                pass
        return archive_dir if archived_old else None

    def _process_and_write_sac(
        self, stream, inv, req: DownloadRequest, processed_dir: Path, *,
        on_progress: Callable[[str], None] | None = None,
    ) -> int:
        try:
            import numpy as np
            from obspy import Stream, UTCDateTime
            from obspy.core import AttribDict
            from obspy.geodetics import gps2dist_azimuth
            from obspy.io.sac.util import get_sac_reftime, obspy_to_sac_header
        except Exception as exc:
            self._log(f"Skipping processing, ObsPy submodules unavailable: {exc}")
            return 0

        if len(stream) == 0:
            self._log("No traces available for processing.")
            return 0

        processed_dir.mkdir(parents=True, exist_ok=True)
        response_output = "DISP"
        work = stream.copy()
        gap_samples: dict[str, int] = {}
        for gap in work.get_gaps():
            if gap[7] > 0:
                trace_id = ".".join(gap[:4])
                gap_samples[trace_id] = gap_samples.get(trace_id, 0) + int(gap[7])
        skipped_gapped_channels: dict[str, dict[str, object]] = {}
        # Merge by trace id up front so response removal runs on continuous traces
        # without inventing missing data or smoothing conflicting overlaps.
        try:
            work.merge(method=0, fill_value=None)
        except Exception as exc:
            self._log(f"Pre-response merge skipped: {exc}")

        corrected = Stream()
        for index, tr in enumerate(work, start=1):
            if on_progress is not None:
                on_progress(f"Checking and correcting {tr.id} (trace {index}/{len(work)})…")
            missing_samples = gap_samples.get(tr.id, 0)
            masked_samples = int(np.ma.count_masked(tr.data))
            if missing_samples or masked_samples:
                skipped_gapped_channels[tr.id] = {
                    "trace_id": tr.id,
                    "missing_sample_count": missing_samples,
                    "masked_sample_count": masked_samples,
                    "reason": "gaps_or_conflicting_overlaps",
                }
                self._log(
                    f"Skipped {tr.id}: gaps or conflicting overlaps "
                    f"({missing_samples} missing, {masked_samples} masked samples); "
                    "raw data were retained."
                )
                continue
            try:
                tr.detrend("demean")
                tr.detrend("linear")
                pre_filt = self._response_prefilt(tr)
                tr.remove_response(
                    inventory=inv,
                    output=response_output,
                    pre_filt=pre_filt,
                    water_level=60,
                    zero_mean=True,
                    taper=True,
                )
                if tr.stats.npts <= 1:
                    continue
                if not hasattr(tr, "data"):
                    continue
                corrected += tr
            except Exception as exc:
                self._log(f"Response removal failed for {tr.id}: {exc}")

        if len(corrected) == 0:
            self._log("No usable traces remain after gap checks and response removal.")
            self._write_processing_metadata(
                processed_dir, response_output, req=req,
                skipped_gapped_channels=list(skipped_gapped_channels.values()),
            )
            return 0

        grouped: dict[tuple[str, str, str], Stream] = {}
        for tr in corrected:
            key = (tr.stats.network, tr.stats.station, tr.stats.location)
            grouped.setdefault(key, Stream()).append(tr)

        final = Stream()
        for index, ((_net, _sta, _loc), grp) in enumerate(grouped.items(), start=1):
            if on_progress is not None:
                on_progress(f"Rotating components for {_net}.{_sta} (group {index}/{len(grouped)})…")
            try:
                grp.rotate(method="->ZNE", inventory=inv)
            except Exception as exc:
                self._log(f"ZNE rotation skipped for {_net}.{_sta}.{_loc}: {exc}")

            try:
                ref = grp[0]
                coords = self._get_trace_coordinates(inv, ref)
                stla = float(coords["latitude"])
                stlo = float(coords["longitude"])
                _dist_m, _az, baz = gps2dist_azimuth(req.event.latitude, req.event.longitude, stla, stlo)
                has_n = len(grp.select(channel="*N")) > 0
                has_e = len(grp.select(channel="*E")) > 0
                if has_n and has_e:
                    grp.rotate(method="NE->RT", back_azimuth=baz)
            except Exception as exc:
                self._log(f"RT rotation skipped for {_net}.{_sta}.{_loc}: {exc}")

            final += grp

        origin_time = UTCDateTime(self._as_utc(req.event.origin_time))
        written = 0
        used_names: dict[str, int] = {}
        for index, tr in enumerate(final, start=1):
            if on_progress is not None:
                on_progress(f"Writing SAC for {tr.id} (trace {index}/{len(final)})…")
            try:
                coords = self._get_trace_coordinates(inv, tr)
                stla = float(coords["latitude"])
                stlo = float(coords["longitude"])
                stel = float(coords.get("elevation", 0.0))
                dist_m, az, baz = gps2dist_azimuth(req.event.latitude, req.event.longitude, stla, stlo)
                gcarc = dist_m / (6371000.0 * math.pi / 180.0)

                # SAC's millisecond reference leaves sub-millisecond start time in b.
                # Anchor o to that same reference, not directly to stats.starttime.
                tr.stats.sac = AttribDict(obspy_to_sac_header(tr.stats, keep_sac_header=False))
                tr.stats.sac.o = float(origin_time - get_sac_reftime(tr.stats.sac))
                tr.stats.sac.evla = float(req.event.latitude)
                tr.stats.sac.evlo = float(req.event.longitude)
                tr.stats.sac.evdp = float(req.event.depth_km)
                tr.stats.sac.stla = stla
                tr.stats.sac.stlo = stlo
                tr.stats.sac.stel = stel
                tr.stats.sac.dist = dist_m / 1000.0
                tr.stats.sac.az = float(az)
                tr.stats.sac.baz = float(baz)
                tr.stats.sac.gcarc = float(gcarc)
                tr.stats.sac.kuser0 = response_output

                loc = tr.stats.location if tr.stats.location else "--"
                base = f"{tr.stats.network}.{tr.stats.station}.{loc}.{tr.stats.channel}"
                idx = used_names.get(base, 0)
                used_names[base] = idx + 1
                if idx == 0:
                    filename = f"{base}.sac"
                else:
                    filename = f"{base}.seg{idx+1:02d}.sac"
                tr.write(str(processed_dir / filename), format="SAC")
                written += 1
            except Exception as exc:
                self._log(f"SAC write failed for {tr.id}: {exc}")

        self._write_processing_metadata(
            processed_dir, response_output, req=req,
            skipped_gapped_channels=list(skipped_gapped_channels.values()),
        )
        return written

    def _response_prefilt(self, tr) -> tuple[float, float, float, float]:
        """Build a stable, sample-rate-aware pre-filter for remove_response."""
        try:
            dt = float(tr.stats.delta)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("Response pre-filter requires a finite, positive sample interval.") from exc
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Response pre-filter requires a finite, positive sample interval.")
        nyq = 0.5 / dt

        # Keep long-period protection at low frequencies, and avoid hard-coding a
        # low high-frequency corner that suppresses most earthquake signal.
        f1 = 0.001
        f2 = 0.002
        f3 = 0.90 * nyq
        f4 = 0.98 * nyq
        if not math.isfinite(nyq) or not 0.0 < f1 < f2 < f3 < f4 < nyq:
            raise ValueError(
                f"Nyquist frequency {nyq:g} Hz cannot support strictly ascending "
                "response pre-filter corners with fixed 0.001/0.002 Hz low corners."
            )
        return (float(f1), float(f2), float(f3), float(f4))

    def _write_processing_metadata(
        self,
        processed_dir: Path,
        response_output: str,
        *,
        req: DownloadRequest,
        skipped_gapped_channels: list[dict[str, object]] | None = None,
    ) -> None:
        meta_path = processed_dir.parent / "processing.json"
        origin = self._as_utc(req.event.origin_time)
        payload = {
            "download_request": {
                "provider": req.provider,
                "network": req.network,
                "station": req.station,
                "location": req.location,
                "channel": req.channel,
                "min_epicentral_distance_deg": req.min_epicentral_distance_deg,
                "max_epicentral_distance_deg": req.max_epicentral_distance_deg,
                "before_origin_s": req.before_origin_s,
                "after_origin_s": req.after_origin_s,
                "start_time_utc": (origin - timedelta(seconds=req.before_origin_s)).isoformat(),
                "end_time_utc": (origin + timedelta(seconds=req.after_origin_s)).isoformat(),
            },
            "response_output": response_output,
            "response_water_level_db": 60,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "response_prefilter": {
                "low_corners_hz": [0.001, 0.002],
                "high_corner_nyquist_fractions": [0.90, 0.98],
            },
            "gap_qc": {
                "policy": "merge_without_gap_fill_skip_gapped_or_masked_channels",
                "skipped_channel_count": len(skipped_gapped_channels or []),
                "skipped_channels": skipped_gapped_channels or [],
            },
        }
        try:
            meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:
            self._log(f"Failed to write processing metadata: {exc}")

    def _get_trace_coordinates(self, inv, tr):
        channel = str(tr.stats.channel)
        channel_candidates = [channel]
        if channel.endswith("R"):
            channel_candidates.extend([channel[:-1] + "N", channel[:-1] + "1", channel[:-1] + "2", channel[:-1] + "E"])
        elif channel.endswith("T"):
            channel_candidates.extend([channel[:-1] + "E", channel[:-1] + "2", channel[:-1] + "1", channel[:-1] + "N"])
        elif channel.endswith("1"):
            channel_candidates.extend([channel[:-1] + "N", channel[:-1] + "E", channel[:-1] + "2"])
        elif channel.endswith("2"):
            channel_candidates.extend([channel[:-1] + "E", channel[:-1] + "N", channel[:-1] + "1"])

        loc = str(tr.stats.location or "")
        loc_candidates = [loc]
        if loc in {"", "*"}:
            loc_candidates.extend(["--"])
        if loc == "--":
            loc_candidates.extend([""])

        # Preserve order while removing duplicates.
        channel_candidates = list(dict.fromkeys(channel_candidates))
        loc_candidates = list(dict.fromkeys(loc_candidates))

        last_exc: Exception | None = None
        for loc_code in loc_candidates:
            for chan in channel_candidates:
                trace_id = f"{tr.stats.network}.{tr.stats.station}.{loc_code}.{chan}"
                try:
                    return inv.get_coordinates(trace_id, datetime=tr.stats.starttime)
                except Exception as exc:
                    last_exc = exc

        if last_exc is not None:
            raise last_exc
        raise ValueError(f"No channel metadata found for {tr.id}")

    def _get_station_inventory(self, client, req: DownloadRequest, starttime, endtime, level: str):
        query_base = {
            "network": req.network,
            "station": req.station,
            "channel": req.channel,
            "starttime": starttime,
            "endtime": endtime,
            "level": level,
            "latitude": req.event.latitude,
            "longitude": req.event.longitude,
            "minradius": req.min_epicentral_distance_deg,
            "maxradius": req.max_epicentral_distance_deg,
        }

        locations = [req.location]
        if req.location.strip() in {"*", ""}:
            locations = ["*", "--", ""]

        last_exc: Exception | None = None
        for loc in locations:
            try:
                inv = client.get_stations(location=loc, **query_base)
                count = sum(1 for net in inv for _ in net)
                self._log(f"Station query with location='{loc}' returned {count} stations")
                if count > 0:
                    return inv
            except Exception as exc:
                last_exc = exc
                self._log(f"Station query with location='{loc}' failed: {exc}")

        if last_exc is not None:
            raise last_exc
        return client.get_stations(location=req.location, **query_base)

    def _as_utc(self, dt: datetime) -> datetime:
        # Event times are intended to be UTC. If datetime is naive, interpret as UTC explicitly.
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
