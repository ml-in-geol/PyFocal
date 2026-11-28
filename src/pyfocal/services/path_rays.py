"""First-arrival geometry in the same flattened layered model used by PyFK."""
from __future__ import annotations

import numpy as np


def first_p_ray(model_values, depth_km: float, distance_deg: float, *, flattening: bool = True):
    import pyfk
    from pyfk.taup.taup import taup

    model = pyfk.SeisModel(model=np.asarray(model_values, dtype=float).copy(), flattening=flattening)
    config = pyfk.Config(model=model, source=pyfk.SourceModel(sdep=float(depth_km), srcType='dc'),
                         receiver_distance=np.asarray([distance_deg]), degrees=True, npt=1024, dt=.25)
    time, direct, parameter, direct_parameter = taup(config.src_layer, config.rcv_layer,
        config.model.th.astype(float), config.model.vp.astype(float), config.receiver_distance.astype(float))
    if not all(np.isfinite(values).all() for values in (time, direct, parameter, direct_parameter)):
        raise ValueError('PyFK returned a nonfinite P ray. Rebuild the bundled compatibility version; '
                         'critical-slowness roundoff must not be used for polarity geometry.')
    downward = float(time[0]) < float(direct[0])-1.e-7
    ray_parameter = float(parameter[0] if downward else direct_parameter[0])
    sine = np.clip(float(config.model.vp[config.src_layer])*ray_parameter, 0., 1.)
    angle = float(np.degrees(np.arcsin(sine)))
    if not downward:
        angle = 180.-angle
    return dict(time_s=float(time[0]), takeoff_angle_deg=angle, ray_parameter_s_km=ray_parameter,
                branch='downgoing_refracted' if downward else 'upgoing_direct',
                direct_time_s=float(direct[0]), flattening=flattening)
