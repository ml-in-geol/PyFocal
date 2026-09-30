from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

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

    def download(self, req: DownloadRequest) -> tuple[Path, str]:
        output_root = self._output_root(req)
        event_root = ensure_event_layout(output_root, req.event)
        write_event_metadata(event_root, req.event)

        origin_utc = self._as_utc(req.event.origin_time)
        start_dt = origin_utc - timedelta(seconds=req.before_origin_s)
        end_dt = origin_utc + timedelta(seconds=req.after_origin_s)

        try:
            from obspy import UTCDateTime
            from obspy.clients.fdsn import Client
            from obspy.core import Stream
        except Exception as exc:
            self._log(f"ObsPy unavailable for download: {exc}")
            return (
                event_root,
                f"ObsPy unavailable ({exc}). Created directory scaffold only at {event_root}.",
            )

        raw_dir = event_root / "waveforms" / "raw"
        client = Client(req.provider)

        mseed_path = raw_dir / "waveforms.mseed"
        inventory_path = raw_dir / "stations.xml"
        self._log(
            f"Download request provider={req.provider} net={req.network} sta={req.station} "
            f"loc={req.location} chan={req.channel} radius={req.min_epicentral_distance_deg}-{req.max_epicentral_distance_deg}"
        )
        inv = self._get_station_inventory(client, req, UTCDateTime(start_dt), UTCDateTime(end_dt), level="response")
        station_count = sum(1 for net in inv for _ in net)
        self._log(f"Download station query returned {station_count} stations")

        streams = []
        for net in inv:
            for sta in net:
                try:
                    st = client.get_waveforms(
                        network=net.code,
                        station=sta.code,
                        location=req.location,
                        channel=req.channel,
                        starttime=UTCDateTime(start_dt),
                        endtime=UTCDateTime(end_dt),
                        attach_response=True,
                    )
                    if len(st) > 0:
                        streams.append(st)
                except Exception as exc:
                    self._log(
                        f"Waveform request failed for {net.code}.{sta.code}: {exc}"
                    )
                    continue

        # Do not replace a prior, usable download with an empty response. This
        # is common for temporary outages and makes retrying safe.
        if not streams:
            self._log("No waveform traces were returned; existing data were left intact.")
            return (
                event_root,
                "No waveform data were returned by the provider. Existing raw and "
                "processed data for this event were left unchanged.",
            )

        merged = Stream()
        merged = streams[0]
        for st in streams[1:]:
            merged += st
        merged.write(str(mseed_path), format="MSEED")

        inv.write(str(inventory_path), format="STATIONXML")
        self._log(f"Download wrote {len(streams)} station waveform groups to {mseed_path}")

        processed_dir = event_root / "waveforms" / "processed"
        removed = self._reset_processed_sac(processed_dir)
        if removed:
            self._log(
                f"Removed {removed} stale processed SAC files before reprocessing."
            )
        processed_count = self._process_and_write_sac(merged, inv, req, processed_dir)
        self._log(f"Processing wrote {processed_count} SAC files to {processed_dir}")
        return (
            event_root,
            (
                f"Downloaded {len(streams)} station waveform groups to {mseed_path} and {inventory_path}. "
                f"Processed {processed_count} SAC files in {processed_dir}."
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
    def _reset_processed_sac(processed_dir: Path) -> int:
        """Remove only generated SAC products from a successful replacement."""
        processed_dir.mkdir(parents=True, exist_ok=True)
        removed = 0
        for path in processed_dir.iterdir():
            if path.is_file() and path.suffix.lower() == ".sac":
                path.unlink()
                removed += 1
        return removed

    def _process_and_write_sac(self, stream, inv, req: DownloadRequest, processed_dir: Path) -> int:
        try:
            from obspy import Stream
            from obspy.core import AttribDict
            from obspy.geodetics import gps2dist_azimuth
        except Exception as exc:
            self._log(f"Skipping processing, ObsPy submodules unavailable: {exc}")
            return 0

        if len(stream) == 0:
            self._log("No traces available for processing.")
            return 0

        processed_dir.mkdir(parents=True, exist_ok=True)
        response_output = "DISP"
        work = stream.copy()
        # Merge by trace id up front so response removal runs on continuous traces
        # and we do not later overwrite multiple segments with the same filename.
        try:
            work.merge(method=1, fill_value="interpolate")
        except Exception as exc:
            self._log(f"Pre-response merge skipped: {exc}")

        corrected = Stream()
        for tr in work:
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
            self._log("All traces failed response removal.")
            return 0

        grouped: dict[tuple[str, str, str], Stream] = {}
        for tr in corrected:
            key = (tr.stats.network, tr.stats.station, tr.stats.location)
            grouped.setdefault(key, Stream()).append(tr)

        final = Stream()
        for (_net, _sta, _loc), grp in grouped.items():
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

        written = 0
        used_names: dict[str, int] = {}
        for tr in final:
            try:
                coords = self._get_trace_coordinates(inv, tr)
                stla = float(coords["latitude"])
                stlo = float(coords["longitude"])
                stel = float(coords.get("elevation", 0.0))
                dist_m, az, baz = gps2dist_azimuth(req.event.latitude, req.event.longitude, stla, stlo)
                gcarc = dist_m / (6371000.0 * math.pi / 180.0)

                tr.stats.sac = AttribDict()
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

        self._write_processing_metadata(processed_dir, response_output)
        return written

    def _response_prefilt(self, tr) -> tuple[float, float, float, float]:
        """Build a stable, sample-rate-aware pre-filter for remove_response."""
        try:
            dt = float(tr.stats.delta)
        except Exception:
            dt = 0.0
        nyq = 0.5 / dt if dt > 0 else 0.5

        # Keep long-period protection at low frequencies, and avoid hard-coding a
        # low high-frequency corner that suppresses most earthquake signal.
        f1 = 0.001
        f2 = 0.002
        f4 = min(0.49 * nyq, 2.0)
        f3 = min(0.45 * nyq, 1.5)
        if f3 <= f2:
            f3 = min(max(f2 * 2.0, 0.01), 0.8 * nyq)
        if f4 <= f3:
            f4 = min(max(f3 * 1.2, f3 + 0.01), 0.98 * nyq)
        return (float(f1), float(f2), float(f3), float(f4))

    def _write_processing_metadata(self, processed_dir: Path, response_output: str) -> None:
        meta_path = processed_dir.parent / "processing.json"
        payload = {
            "response_output": response_output,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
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
