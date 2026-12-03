#!/usr/bin/env python3
"""Isolated near/far numerical check for strict10-20s synthetic filtering."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
from obspy import Trace,UTCDateTime,read
from obspy.geodetics import kilometers2degrees
from marine_iguana_forward import make_solver, MarineIguanaForwardSolver
_original_config=MarineIguanaForwardSolver._make_config
def _correct_config(self,*args,**kwargs):
 config=_original_config(self,*args,**kwargs)
 config.filter=(0.,0.)
 return config
MarineIguanaForwardSolver._make_config=_correct_config
from marine_iguana_spectral_gate_check import apply_filter
BASE=ROOT/'downloads/MarineIGUANA/us7000m3wt/surface_wave_inversion'
OUT=BASE/'corrected_10-20s/validation/native_zero_highpass'
SELECTION=json.loads((BASE/'band_comparison_10-30s/spectral_check/10-20s/selection.json').read_text())
ORIGIN=UTCDateTime(SELECTION['event']['origin_utc'])
OBSERVED_CONTEXT=read(SELECTION['filtered_context_file'])
DEFINITIONS=[(512,.0375,120),(1024,.0375,400),(2048,.0375,800),(1024,.01875,400),(2048,.01875,800)]
matrices={}; result=[]
for station in ('G47','G33'):
 rows=[r for r in SELECTION['rows'] if r['station']==station]
 row=rows[0]
 receiver=dict(receiver_id=station,distance_deg=kilometers2degrees(row['distance_km']),latitude=row['latitude'],longitude=row['longitude'])
 for npt,dk,before in DEFINITIONS:
  solver=make_solver(OUT,[row],dict(pyfk_npt=str(npt),pyfk_dk=str(dk),pyfk_samples_before_first_arrival=str(before),marine_native_filter='0,0',marine_forward_version='strict_v2'))
  solver.prepare([receiver['distance_deg']],7.884478,ORIGIN,'velocity',receivers=[receiver],source_latitude=-.365195,source_longitude=-91.528354)
  gf=solver.get_greens_function(epicentral_distance_in_degree=receiver['distance_deg'],source_depth_in_m=7884.478,origin_time=ORIGIN,kind='velocity',receiver_id=station)
  basis=solver._basis_traces(gf,row['azimuth_deg'],ORIGIN,'velocity')
  store={}
  for r in rows:
   component=r['component'];i={'Z':0,'T':2}[component]
   target=OBSERVED_CONTEXT.select(station=station,channel='LH'+component)[0]
   target_t=target.times(reftime=ORIGIN)
   selected=np.flatnonzero((target_t>=r['signal_start_s'])&(target_t<=r['signal_end_s']))
   target_start=target.stats.starttime+int(selected[0])
   times=target_t[selected]
   columns=[]
   for b in basis:
    tr=b[i];gf_t=tr.times(reftime=ORIGIN);y=apply_filter(np.asarray(tr.data,float),'10-20s','cosine_inside')
    sampled=tr.copy();sampled.data=y
    sampled.interpolate(1.,method='lanczos',a=20,starttime=target_start,npts=len(times))
    columns.append(np.asarray(sampled.data,float))
   store[component]=np.column_stack(columns)
  matrices[(station,npt,dk,before)]=store
  print('MATRIX',station,npt,dk,before,flush=True)
 for test,ref in [(DEFINITIONS[0],DEFINITIONS[2]),(DEFINITIONS[1],DEFINITIONS[2]),(DEFINITIONS[1],DEFINITIONS[3]),(DEFINITIONS[2],DEFINITIONS[4]),(DEFINITIONS[3],DEFINITIONS[4])]:
  rr=dict(station=station,distance_km=row['distance_km'],test_npt_dk_before=test,reference_npt_dk_before=ref)
  for c in matrices[(station,*test)]:
   a=matrices[(station,*test)][c];b=matrices[(station,*ref)][c]
   rr[c+'_relative_L2']=float(np.linalg.norm(a-b)/np.linalg.norm(b))
   rr[c+'_relative_peak']=float(np.max(np.abs(a-b))/np.max(np.abs(b)))
  result.append(rr)
 print(json.dumps(result,indent=2),flush=True)
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'strict_numerical_validation.json').write_text(json.dumps(result,indent=2)+'\n')
np.savez_compressed(OUT/'strict_numerical_validation_matrices.npz',**{'_'.join(map(str,k))+'_'+c:v for k,d in matrices.items() for c,v in d.items()})
print('SAVED',OUT,flush=True)
