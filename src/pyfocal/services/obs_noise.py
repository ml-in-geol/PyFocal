"""Empirical, fixed-filter OBS vertical noise subtraction.

The regressors are horizontal motion and/or pressure, fitted *only* on quiet
continuous data. Full complex multivariate spectra account for covariance among
regressors; adding separately estimated H and P corrections can double subtract
shared noise. Coherence establishes predictability, not a physical attribution to
tilt or compliance, and never establishes that earthquake signal is preserved.

NumPy is the only dependency. Aligned, gap-free arrays must have identical sample
rates and instrument responses throughout training, validation, and application.
A regressor can be in different units from Z (the fitted transfer absorbs its
scale and polarity), but Z's units are retained. Calibrated data are preferable
for comparison among stations or subsequent focal mechanism inversion.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


ArrayMapping = Mapping[str, np.ndarray]


def compliance_cutoff_hz(water_depth_m: float) -> float:
    """Return the conventional depth screening ceiling sqrt(g / (2 pi h)).

    This heuristic identifies a plausible pressure-compliance band, not a
    measured station-specific coupling limit. Extended pressure prediction above
    this ceiling must explicitly be marked exploratory.
    """
    if not np.isfinite(water_depth_m) or water_depth_m <= 0:
        raise ValueError("water_depth_m must be finite and positive")
    return float(np.sqrt(9.81 / (2.0 * np.pi * water_depth_m)))


def _vector(data: np.ndarray, name: str, length: int | None = None) -> np.ndarray:
    if np.ma.isMaskedArray(data) and np.ma.getmaskarray(data).any():
        raise ValueError(f"{name} contains masked samples/gaps")
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} has {len(array)} samples, expected {length}")
    return array


def _window_ffts(data: np.ndarray, nperseg: int, step: int) -> np.ndarray:
    # Linear detrending per window avoids a DC/ramp contaminating long periods.
    segments = np.lib.stride_tricks.sliding_window_view(data, nperseg)[::step].copy()
    coordinate = np.linspace(-1.0, 1.0, nperseg)
    segments -= segments.mean(axis=1, keepdims=True)
    slopes = (segments @ coordinate) / np.dot(coordinate, coordinate)
    segments -= slopes[:, None] * coordinate
    return np.fft.rfft(segments * np.hanning(nperseg), axis=1)


def _psd_scale(nperseg: int, sample_rate: float) -> np.ndarray:
    scale = np.full(nperseg // 2 + 1, 2.0 / (sample_rate * np.sum(np.hanning(nperseg) ** 2)))
    scale[0] *= 0.5
    scale[-1] *= 0.5  # nperseg is always even.
    return scale


@dataclass(frozen=True)
class CorrectionResult:
    """Correction in original Z units; ignore edge_samples at each record end."""

    corrected: np.ndarray
    predicted_noise: np.ndarray
    edge_samples: int

    @property
    def valid_slice(self) -> slice:
        return slice(self.edge_samples, -self.edge_samples or None)


@dataclass
class NoiseModel:
    """A quiet-data transfer estimate, never re-estimated on the event.

    ``transfer[j, f]`` predicts Z from regressor j's Fourier coefficient. The
    coherence array is a fitted magnitude-squared multiple-coherence estimate
    (regularized explained variance), which is optimistic in training. Held-out
    PSD reduction is the independent performance check. ``active`` identifies
    retained, band-limited predictors after coherence gating.
    """

    sample_rate: float
    nperseg: int
    reference_names: tuple[str, ...]
    frequencies: np.ndarray
    transfer: np.ndarray
    coherence: np.ndarray
    active: np.ndarray
    vertical_psd: np.ndarray
    reference_psd: np.ndarray
    settings: dict[str, Any]

    @property
    def edge_samples(self) -> int:
        return self.nperseg // 2

    def diagnostics(self) -> dict[str, Any]:
        """Return compact JSON-compatible provenance, excluding spectral arrays."""
        return {
            **self.settings,
            "sample_rate_hz": self.sample_rate,
            "nperseg": self.nperseg,
            "references": list(self.reference_names),
            "edge_context_seconds": self.edge_samples / self.sample_rate,
            "active_frequency_bins": int(np.any(self.active, axis=0).sum()),
            "median_training_coherence_active": (
                float(np.median(self.coherence[np.any(self.active, axis=0)]))
                if self.active.any() else None
            ),
            "event_signal_preservation_verified": False,
        }

    def apply(self, vertical: np.ndarray, references: ArrayMapping) -> CorrectionResult:
        """Apply the fixed filters using padded *linear* FFT convolution.

        No end of the record wraps into its beginning. Transfer functions become
        centered nperseg-sample impulse responses, so edge_samples of real
        context are required on *both* sides of a scientifically used window.
        Padding is numerical boundary handling, not a replacement for context.
        No coefficients are adapted to the event and no amplitude normalization
        is performed. Earthquake motion in the regressors can still be removed.
        """
        z = _vector(vertical, "vertical")
        prediction = np.zeros(len(z), dtype=np.float64)
        nfft = 1 << (len(z) + self.nperseg - 2).bit_length()
        for index, name in enumerate(self.reference_names):
            if name not in references:
                raise ValueError(f"missing reference {name!r}")
            reference = _vector(references[name], name, len(z))
            impulse = np.fft.fftshift(np.fft.irfft(self.transfer[index], n=self.nperseg))
            # Mean removal limits zero-padding discontinuities. DC transfer is zero.
            convolution = np.fft.irfft(
                np.fft.rfft(reference - reference.mean(), n=nfft)
                * np.fft.rfft(impulse, n=nfft),
                n=nfft,
            )
            prediction += convolution[self.edge_samples:self.edge_samples + len(z)]
        return CorrectionResult(z - prediction, prediction, self.edge_samples)

    def save(self, path: str | Path) -> None:
        """Persist arrays and JSON metadata as NPZ without pickled objects."""
        metadata = json.dumps({
            "format_version": 1,
            "sample_rate": self.sample_rate,
            "nperseg": self.nperseg,
            "reference_names": list(self.reference_names),
            "settings": self.settings,
        })
        with Path(path).open("wb") as destination:
            np.savez_compressed(
                destination, metadata=metadata, frequencies=self.frequencies,
                transfer=self.transfer, coherence=self.coherence, active=self.active,
                vertical_psd=self.vertical_psd, reference_psd=self.reference_psd,
            )

    @classmethod
    def load(cls, path: str | Path) -> "NoiseModel":
        """Load an NPZ produced by save, disallowing pickle deserialization."""
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"].item()))
            if metadata.pop("format_version", None) != 1:
                raise ValueError("unsupported OBS noise model format")
            metadata["reference_names"] = tuple(metadata["reference_names"])
            return cls(**metadata, **{
                key: saved[key].copy() for key in (
                    "frequencies", "transfer", "coherence", "active",
                    "vertical_psd", "reference_psd",
                )
            })


def fit_noise_model(
    vertical: np.ndarray,
    references: ArrayMapping,
    sample_rate: float,
    *,
    mode: str = "combined",
    pressure_key: str = "P",
    water_depth_m: float | None = None,
    segment_seconds: float = 1024.0,
    overlap: float = 0.5,
    frequency_bounds: tuple[float, float] = (0.005, 0.5),
    min_coherence: float = 0.3,
    regularization: float = 0.05,
    min_windows: int = 8,
    exploratory_pressure: bool = False,
    pressure_max_frequency: float | None = None,
    reject_rms_factor: float = 4.0,
    outlier_sigma: float = 4.0,
    tilt_max_frequency: float = 0.1,
) -> NoiseModel:
    """Fit regularized complex multireference Wiener prediction on QUIET data.

    Inputs must exclude the earthquake and the independent validation interval.
    H1/H2 may be unrotated sensor axes. Tilt mode uses all references except P;
    pressure mode uses P; combined mode jointly fits both. Each frequency's
    covariance matrix is standardized to unit diagonal before ridge regression,
    making regularization insensitive to different H/P/Z units. The threshold
    ``min_coherence`` is magnitude-squared, not amplitude coherence. A 0.1-wide
    soft transition above it avoids a discontinuous subtraction onset.

    Pressure prediction requires a measured positive water depth, unless
    ``exploratory_pressure=True`` with an explicit pressure_max_frequency. The
    conventional ceiling sqrt(g/(2 pi h)) is always enforced otherwise. Passing
    an extended ceiling without the exploratory flag is rejected. Frequency
    bounds limit *correction*, while the unfiltered vertical is retained.

    Horizontal prediction is limited to tilt_max_frequency (default 0.1 Hz).
    An override above 0.1 Hz is flagged as exploratory in saved metadata. Windows
    with robust broadband log-power outliers (median + outlier_sigma times MAD,
    scaled to Gaussian sigma) in any channel are excluded. A reject_rms_factor
    times median RMS ceiling is an additional upper bound. These screens catch
    some transients but do NOT establish that training is earthquake-free.
    """
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and positive")
    if not np.isfinite(segment_seconds) or segment_seconds <= 0:
        raise ValueError("segment_seconds must be finite and positive")
    if mode not in {"tilt", "pressure", "combined"}:
        raise ValueError("mode must be 'tilt', 'pressure', or 'combined'")
    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if not np.isfinite(min_coherence) or not 0 <= min_coherence < 1:
        raise ValueError("min_coherence must be in [0, 1)")
    if not np.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    if not isinstance(min_windows, (int, np.integer)) or min_windows < 3:
        raise ValueError("min_windows must be an integer >= 3")
    if not np.isfinite(reject_rms_factor) or reject_rms_factor <= 1:
        raise ValueError("reject_rms_factor must be finite and > 1")
    if not np.isfinite(outlier_sigma) or outlier_sigma <= 0:
        raise ValueError("outlier_sigma must be finite and positive")
    if not np.isfinite(tilt_max_frequency) or not 0 < tilt_max_frequency <= sample_rate / 2:
        raise ValueError("tilt_max_frequency must be finite and between 0 and Nyquist")
    low, high = map(float, frequency_bounds)
    if not np.isfinite([low, high]).all() or not 0 < low < high <= sample_rate / 2:
        raise ValueError("frequency_bounds must satisfy 0 < low < high <= Nyquist")
    nperseg = int(round(segment_seconds * sample_rate))
    nperseg -= nperseg % 2
    if nperseg < 16:
        raise ValueError("segment must contain at least 16 samples")
    step = max(1, int(round(nperseg * (1 - overlap))))
    z = _vector(vertical, "vertical")
    names = tuple(name for name in references if (
        (mode == "pressure" and name == pressure_key)
        or (mode == "tilt" and name != pressure_key)
        or mode == "combined"
    ))
    if not names or (mode in {"pressure", "combined"} and pressure_key not in names):
        raise ValueError("selected mode requires the corresponding H and/or P references")
    if mode == "combined" and len(names) < 2:
        raise ValueError("combined mode requires pressure and at least one horizontal")
    if len(z) < nperseg:
        raise ValueError("training record is shorter than one spectral window")
    ref = [_vector(references[name], name, len(z)) for name in names]
    pressure_limit: float | None = None
    conventional_limit: float | None = None
    if pressure_key in names:
        if water_depth_m is not None:
            conventional_limit = compliance_cutoff_hz(water_depth_m)
        if exploratory_pressure:
            if pressure_max_frequency is None:
                raise ValueError("exploratory pressure requires explicit pressure_max_frequency")
            pressure_limit = float(pressure_max_frequency)
        else:
            if conventional_limit is None:
                raise ValueError("conventional pressure correction requires positive water_depth_m")
            pressure_limit = conventional_limit
            if pressure_max_frequency is not None:
                if pressure_max_frequency > conventional_limit:
                    raise ValueError("extended pressure band requires exploratory_pressure=True")
                pressure_limit = float(pressure_max_frequency)
        if not np.isfinite(pressure_limit) or pressure_limit <= 0:
            raise ValueError("pressure_max_frequency must be finite and positive")
    spectra = np.stack([_window_ffts(x, nperseg, step) for x in [z, *ref]], axis=2)
    before_rejection = spectra.shape[0]
    if before_rejection < min_windows:
        raise ValueError(f"need >= {min_windows} quiet windows; have {before_rejection}")
    powers = np.mean(np.abs(spectra) ** 2, axis=1)
    medians = np.median(powers, axis=0)
    log_power = np.log(np.maximum(powers, np.finfo(float).tiny))
    median_log = np.median(log_power, axis=0)
    mad_sigma = 1.4826 * np.median(np.abs(log_power - median_log), axis=0)
    # A small floor prevents vanishing-MAD pathological rejection in steady data.
    robust_limit = outlier_sigma * np.maximum(mad_sigma, 0.1)
    good = np.all(log_power - median_log <= robust_limit, axis=1)
    good &= np.all(powers <= np.maximum(medians, np.finfo(float).tiny) * reject_rms_factor ** 2, axis=1)
    spectra = spectra[good]
    if len(spectra) < min_windows:
        raise ValueError(f"only {len(spectra)} quiet windows remain after transient rejection")
    zf, rf = spectra[:, :, 0], spectra[:, :, 1:]
    # Normal equations: E[R^H R] beta = E[R^H Z].
    covariance = np.einsum("wfi,wfj->fij", rf.conj(), rf) / len(spectra)
    rhs = np.einsum("wfi,wf->fi", rf.conj(), zf) / len(spectra)
    zpower = np.mean(np.abs(zf) ** 2, axis=0)
    frequencies = np.fft.rfftfreq(nperseg, 1.0 / sample_rate)
    eligible = np.broadcast_to(
        ((frequencies >= low) & (frequencies <= high))[None, :],
        (len(names), len(frequencies)),
    ).copy()
    for index, name in enumerate(names):
        if name == pressure_key and pressure_limit is not None:
            eligible[index] &= frequencies <= pressure_limit
        elif name != pressure_key:
            eligible[index] &= frequencies <= tilt_max_frequency
    transfer = np.zeros((len(names), len(frequencies)), dtype=np.complex128)
    coherence = np.zeros(len(frequencies))
    for k in np.flatnonzero(eligible.any(axis=0)):
        indices = np.flatnonzero(eligible[:, k])
        diagonal = covariance[k].diagonal().real
        indices = indices[diagonal[indices] > np.finfo(float).tiny]
        if not len(indices) or zpower[k] <= np.finfo(float).tiny:
            continue
        scales = np.sqrt(diagonal[indices])
        matrix = covariance[k][np.ix_(indices, indices)]
        normalized = matrix / scales[:, None] / scales[None, :]
        solution = np.linalg.solve(
            normalized + regularization * np.eye(len(indices)), rhs[k, indices] / scales,
        ) / scales
        explained = (2 * np.vdot(solution, rhs[k, indices]).real
                     - np.vdot(solution, matrix @ solution).real) / zpower[k]
        coherence[k] = np.clip(explained, 0, 1)
        gate = np.clip((coherence[k] - min_coherence) / 0.1, 0.0, 1.0)
        transfer[indices, k] = solution * gate
    # Cosine tapers at the correction-band and compliance ceilings reduce ringing.
    df = sample_rate / nperseg
    taper_width = min(3 * df, (high - low) / 4)
    band_taper = np.minimum(
        np.clip((frequencies - low) / taper_width, 0, 1),
        np.clip((high - frequencies) / taper_width, 0, 1),
    )
    band_taper = np.sin(np.pi * band_taper / 2) ** 2
    transfer *= band_taper
    for index, name in enumerate(names):
        ceiling = pressure_limit if name == pressure_key else tilt_max_frequency
        if ceiling is not None:
            ceiling_taper = np.sin(np.pi / 2 * np.clip((ceiling - frequencies) / (3 * df), 0, 1)) ** 2
            transfer[index] *= ceiling_taper
    transfer[:, 0] = 0.0
    transfer[:, -1] = transfer[:, -1].real
    scale = _psd_scale(nperseg, sample_rate)
    return NoiseModel(
        sample_rate=float(sample_rate), nperseg=nperseg, reference_names=names,
        frequencies=frequencies, transfer=transfer, coherence=coherence,
        active=np.abs(transfer) > 0, vertical_psd=zpower * scale,
        reference_psd=covariance.diagonal(axis1=1, axis2=2).real.T * scale,
        settings={
            "mode": mode, "pressure_key": pressure_key,
            "water_depth_m": water_depth_m,
            "conventional_compliance_ceiling_hz": conventional_limit,
            "pressure_max_frequency_hz": pressure_limit,
            "exploratory_pressure": bool(exploratory_pressure and pressure_key in names),
            "frequency_bounds_hz": [low, high], "min_magnitude_squared_coherence": min_coherence,
            "regularization": regularization, "overlap": overlap,
            "training_samples": len(z), "training_duration_seconds": len(z) / sample_rate,
            "training_windows": len(spectra), "rejected_windows": int(before_rejection - len(spectra)),
            "reject_rms_factor": reject_rms_factor, "outlier_sigma": outlier_sigma,
            "tilt_max_frequency_hz": tilt_max_frequency,
            "exploratory_horizontal": bool(tilt_max_frequency > 0.1),
            "qc": "upper robust log-power MAD and median RMS ceilings in any channel",
        },
    )


def validate_noise_model(
    model: NoiseModel,
    heldout_vertical: np.ndarray,
    heldout_references: ArrayMapping,
    *,
    period_bands: tuple[tuple[float, float], ...] = ((5, 10), (10, 20), (20, 40), (40, 80)),
) -> dict[str, Any]:
    """Measure fixed-filter performance on separate quiet data.

    Caller must ensure heldout samples are disjoint from training and event.
    Positive reduction_db means reduced held-out noise power. It does not verify
    event preservation or justify accepting a corrected waveform for inversion.
    Welch spectra omit convolution edges. Returned arrays support audit plots.
    """
    z = _vector(heldout_vertical, "heldout_vertical")
    correction = model.apply(z, heldout_references)
    valid = correction.valid_slice
    raw, corrected = z[valid], correction.corrected[valid]
    if len(raw) < model.nperseg:
        raise ValueError("heldout record requires >= 2 spectral-window durations including edge context")
    step = max(1, int(round(model.nperseg * (1 - model.settings["overlap"]))))
    raw_fft = _window_ffts(raw, model.nperseg, step)
    clean_fft = _window_ffts(corrected, model.nperseg, step)
    scale = _psd_scale(model.nperseg, model.sample_rate)
    raw_psd = np.mean(abs(raw_fft) ** 2, axis=0) * scale
    corrected_psd = np.mean(abs(clean_fft) ** 2, axis=0) * scale
    bands: list[dict[str, Any]] = []
    for short, long in period_bands:
        if not 0 < short < long:
            raise ValueError("period bands require 0 < short < long")
        chosen = (model.frequencies >= 1 / long) & (model.frequencies <= 1 / short)
        before = float(raw_psd[chosen].sum())
        after = float(corrected_psd[chosen].sum())
        bands.append({
            "period_seconds": [short, long],
            "raw_power": before * model.sample_rate / model.nperseg,
            "corrected_power": after * model.sample_rate / model.nperseg,
            "reduction_db": float(10 * np.log10(before / after)) if before > 0 and after > 0 else None,
            "frequency_bins": int(chosen.sum()),
        })
    return {
        "frequencies": model.frequencies.copy(), "raw_psd": raw_psd,
        "corrected_psd": corrected_psd, "bands": bands,
        "validation_windows": len(raw_fft), "valid_samples": len(raw),
        "edge_samples_discarded_each_end": model.edge_samples,
        "event_signal_preservation_verified": False,
        "independence_requirement": "caller must provide heldout samples disjoint from training and event",
    }
