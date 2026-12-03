#!/usr/bin/env python3
"""Corrected Marine IGUANA forward processing and full-context phase lags.

Workflow-local subclasses leave the original results/core code reproducible.
PyFK's native ``filter`` is a high-pass TRANSITION, never a bandpass pair.
"""
from pathlib import Path
import hashlib
import numpy as np
from obspy import Trace, UTCDateTime, read
from marine_iguana_forward import MarineIguanaForwardSolver, make_solver as make_ocean_solver
from marine_iguana_spectral_gate_check import apply_filter
from pyfocal.services.inversion import InversionEngine


class StrictMarineSolver(MarineIguanaForwardSolver):
    def _make_config(self, distances, source_depth_km, model_values, *, source_type='dc'):
        # This is a native high-pass transition far below the measurement band.
        # The former (.002,.4) was not a .002-.4Hz passband and is not reused.
        native=tuple(float(v) for v in self.options['marine_native_highpass_hz'].split(','))
        model=self.pyfk.SeisModel(model=np.asarray(model_values,float),flattening=self.flattening)
        return self.pyfk.Config(model=model,
            source=self.pyfk.SourceModel(sdep=float(source_depth_km),srcType=source_type),
            rdep=float(self._receiver_depth_km),receiver_distance=np.asarray(distances,float),
            degrees=True,taper=self.taper,npt=self.npt,dt=self.dt,dk=self.dk,
            smth=self.smth,pmin=self.pmin,pmax=self.pmax,kmax=self.kmax,filter=native,
            samples_before_first_arrival=self.samples_before,suppression_sigma=self.suppression_sigma,cuda=self.cuda)

    def design_matrix(self, greens, phase, observed, origin, azimuth_deg, band_hz,
                      component, kind, processing_style='pyfocal'):
        if not np.allclose(band_hz,(.05,.1),rtol=0,atol=1e-12):
            raise ValueError('This strict workflow is explicitly10–20s.')
        if observed.stats.sampling_rate!=1.:
            raise ValueError('Strict FFT/filter/lag implementation requires1Hz data')
        key=('strict',id(greens),round(float(azimuth_deg),8),float(origin),kind,component)
        cached=self._filtered_basis_cache.get(key)
        if cached is None:
            basis=self._basis_traces(greens,azimuth_deg,origin,kind)
            j={'Z':0,'R':1,'T':2}[component]
            traces=[]
            for column in basis:
                native=column[j]
                if native.stats.sampling_rate!=1.:
                    raise ValueError('NativeGF sample rate mustmatchstrictdata1Hz')
                tr=native.copy();tr.data=apply_filter(np.asarray(tr.data,float),'10-20s','cosine_inside')
                traces.append(tr)
            cached=traces;self._filtered_basis_cache[key]=cached
        columns=[]
        for tr in cached:
            if observed.stats.starttime-20<tr.stats.starttime or observed.stats.endtime+20>tr.stats.endtime:
                raise ValueError('Insufficient fullGF context around observed phase window')
            sampled=tr.copy()
            sampled.interpolate(1.,method='lanczos',a=20,starttime=observed.stats.starttime,npts=observed.stats.npts)
            columns.append(np.asarray(sampled.data,float))
        return np.column_stack(columns)

    def provenance(self):
        result=super().provenance()
        result.update(strict_filter=dict(corners_hz=[.05,.055,.095,.1],method='Real FFT raised cosine, no energy outside band',
            function='marine_iguana_spectral_gate_check.apply_filter cosine_inside',
            native_highpass_transition_hz=self.options['marine_native_highpass_hz'],
            interpolation='Lanczos a20 onto actual observed UTC grid',
            synthetic_context=dict(npt=self.npt,pre_first_arrival_samples=self.samples_before,dt=self.dt),
            limitation='Same analytic frequency transfer, nativeGF anddata contexts differ in length; numerical convergence checks quantify finite-context effect.'))
        return result


def make_solver(output,station_rows=None,options=None):
    settings=dict(pyfk_npt='2048',pyfk_samples_before_first_arrival='800',pyfk_dk='0.0375',
        marine_native_highpass_hz='0.002,0.004',marine_forward_version='strict_10_20_v2',
        marine_strict_forward_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    settings.update(options or {})
    original=make_ocean_solver(Path(output),station_rows,settings)
    return StrictMarineSolver(original.path,original.options,path_model_provider=original.path_model_provider,
        output=Path(output),station_rows=station_rows)


class CorrectedEngine(InversionEngine):
    """Profile phase lags using the full filtered synthetic context.

    Observed support is fixed; changing lag samples existing neighbors instead
    of filling the cropped phase-window edges with artificial zero values.
    """
    def __init__(self,solver,halo_s=12.):
        super().__init__();self.strict_solver=solver;self.halo_s=float(halo_s);self.halos={}

    def _apply_trace_weights(self,station,records,metadata,req,np):
        result=super()._apply_trace_weights(station,records,metadata,req,np)
        if self._surface_alignment_mode(req)!='waveform_xcorr':return result
        origin=self._event_origin_utc(req)
        gf=self.strict_solver.get_greens_function(epicentral_distance_in_degree=float(metadata['distance_deg']),
            source_depth_in_m=req.event.depth_km*1000.,origin_time=origin,kind='velocity',
            return_obspy_stream=True,receiver_id=station)
        for record in records:
            phase=record['phase'];delta=record['delta_s']
            if abs(delta-1.)>1e-10:raise ValueError('Fullcontextlag implementation is1Hz')
            pad=int(round(self.halo_s/delta))
            tr=read(str(Path(req.extra_options['inversion_output_dir'])/'windows'/station/f'{phase}.sac'))[0]
            tr.stats.starttime-=pad*delta;tr.data=np.zeros(len(record['observed'])+2*pad,dtype=float)
            design=self._forward_design_matrix(self.strict_solver,gf,phase,tr,origin,float(metadata['azimuth_deg']),(.05,.1),'velocity','pyfocal')
            design*=record['weight']
            np.testing.assert_allclose(design[pad:pad+len(record['observed'])],record['design'],rtol=2e-9,atol=1e-18)
            self.halos[id(record['design'])]=(design,pad)
        return result

    def _prepare_alignment_terms(self,design,observed,delta_s,max_shift_s,np,*,lag_offset_samples=0):
        if id(design) not in self.halos:
            raise ValueError('Missing full-context synthetic halo')
        halo,pad=self.halos[id(design)];npts=len(observed)
        maxlag=min(int(round(max_shift_s/delta_s)),npts-4)
        lags=np.arange(-maxlag,maxlag+1,dtype=int);total=lags+int(lag_offset_samples)
        if np.max(np.abs(total))>pad:raise ValueError('Requested lag exceeds computed halo')
        shifted=[halo[pad-int(lag):pad-int(lag)+npts] for lag in total]
        normals=np.asarray([a.T@a for a in shifted]);projections=np.asarray([a.T@observed for a in shifted])
        return dict(lag_samples=lags,total_lag_samples=total,normal_matrices=normals,data_projections=projections,
            data_energies=np.full(len(lags),float(observed@observed)),sample_counts=np.full(len(lags),npts,dtype=int),
            design=design,synthetic_support_start=np.zeros(len(lags),int),synthetic_support_stop=np.full(len(lags),npts,int),
            full_context_lags=True)

    def _select_alignment_terms(self,coefficients,terms,np):
        raw=coefficients@terms['data_projections'].T
        q=np.einsum('ci,lij,cj->cl',coefficients,terms['normal_matrices'],coefficients,optimize=True)
        with np.errstate(invalid='ignore',divide='ignore'):
            cc=raw/np.sqrt(np.maximum(0.,q)*terms['data_energies'][None,:])
        cc[~np.isfinite(cc)]=-np.inf
        selected=np.argmax(cc,axis=1);best=cc[np.arange(len(coefficients)),selected]
        bad=~np.isfinite(best);selected[bad]=int(np.argmin(abs(terms['lag_samples'])))
        return selected,best
