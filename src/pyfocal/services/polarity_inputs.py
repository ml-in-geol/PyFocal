"""Conservative raw-waveform orientation for first-motion inference."""
from __future__ import annotations

import math

import numpy as np
from obspy import Stream
from obspy.signal.rotate import rotate2zne


def vertical_polarity_sign(dip_deg: float, sensitivity: float, *, maximum_tilt_deg: float = 5.) -> int:
    """Map raw counts to positive-up using SEED dip and signed sensitivity."""
    dip, gain = float(dip_deg), float(sensitivity)
    if not math.isfinite(dip) or not -90. <= dip <= 90.:
        raise ValueError('Vertical dip must be finite and within [-90, 90].')
    if 90.-abs(dip) > maximum_tilt_deg:
        raise ValueError('Channel is not sufficiently vertical for a first-motion sign.')
    if not math.isfinite(gain) or gain == 0.:
        raise ValueError('A finite, nonzero signed response sensitivity is required.')
    return (-1 if dip > 0. else 1)*(-1 if gain < 0. else 1)


def canonical_polarity_stream(stream, inventory, time, vertical_id: str):
    """Return copied, positive-up ZNE counts; never infer axes from 1/2/3.

    Three-component inputs are gain-equalized, rotated using actual metadata,
    and rescaled to the vertical's count scale. This removes neither the
    frequency response nor its phase. If horizontals cannot be aligned, keep
    just the verified vertical; EQNet explicitly supports absent components.
    """
    verticals = [tr for tr in stream if tr.id == vertical_id]
    if len(verticals) != 1:
        raise ValueError('Exactly one continuous vertical trace is required.')
    vertical = verticals[0]

    def metadata(trace):
        orientation = inventory.get_orientation(trace.id, time)
        response = inventory.get_response(trace.id, time)
        sensitivity = response.instrument_sensitivity
        if sensitivity is None:
            raise ValueError(f'{trace.id}: missing response sensitivity.')
        gain = float(sensitivity.value)
        if not math.isfinite(gain) or gain == 0.:
            raise ValueError(f'{trace.id}: invalid response gain.')
        units = str(sensitivity.input_units or '').upper().replace(' ', '')
        if units not in {'M/S', 'M/SEC', 'M*S^-1', 'M', 'M/S**2', 'M/S^2'}:
            raise ValueError(f'{trace.id}: unrecognized ground-motion input units {units!r}.')
        azimuth, dip = float(orientation['azimuth']), float(orientation['dip'])
        if not math.isfinite(azimuth) or not math.isfinite(dip):
            raise ValueError(f'{trace.id}: nonfinite axis orientation.')
        return azimuth, dip, gain, units

    azimuth, dip, gain, units = metadata(vertical)
    sign = vertical_polarity_sign(dip, gain)
    if units in {'M/S**2', 'M/S^2'}:
        raise ValueError('Accelerometers are not admitted to this raw seismometer polarity workflow.')
    info = dict(original_vertical_id=vertical.id, vertical_dip_deg=dip,
        vertical_azimuth_deg=azimuth, vertical_response_sensitivity=gain,
        raw_to_positive_up_sign=sign, orientation_reversed=dip > 0., gain_reversed=gain < 0.,
        response_input_units=units, staging_mode='vertical_only', horizontal_fallback_reason=None)
    output = vertical.copy()
    output.data = np.asarray(vertical.data, dtype=np.float64)*sign
    output.stats.pop('mseed', None)
    family = str(vertical.stats.channel)[:2]
    output.stats.channel = family+'Z'
    horizontals = [tr for tr in stream if tr.id != vertical_id]
    if len(horizontals) != 2:
        info['horizontal_fallback_reason'] = 'No complete horizontal pair.'
        return Stream([output]), info
    try:
        traces = [vertical, *horizontals]
        args = []
        for trace in traces:
            axis_azimuth, axis_dip, axis_gain, axis_units = metadata(trace)
            if axis_units != units:
                raise ValueError('Component input units differ.')
            if (trace.stats.npts != vertical.stats.npts or trace.stats.starttime != vertical.stats.starttime
                    or trace.stats.delta != vertical.stats.delta or np.ma.getmaskarray(trace.data).any()):
                raise ValueError('Components do not have identical continuous sample grids.')
            args.extend([np.asarray(trace.data, dtype=float)/axis_gain, axis_azimuth, axis_dip])
        z, n, e = rotate2zne(*args)
        result = Stream()
        for component, values in (('E', e), ('N', n), ('Z', z)):
            trace = vertical.copy()
            trace.data = np.asarray(values, dtype=np.float64)*abs(gain)
            trace.stats.pop('mseed', None)
            trace.stats.channel = family+component
            result.append(trace)
        info['staging_mode'] = 'metadata_rotated_ZNE_gain_equalized'
        info['input_axis_ids'] = [tr.id for tr in traces]
        return result, info
    except Exception as exc:
        info['horizontal_fallback_reason'] = str(exc)
        return Stream([output]), info
