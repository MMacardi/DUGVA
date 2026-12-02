"""Independent synthetic trajectory experiments and frozen-baseline compatibility."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from uav_monitoring.geolocation import CameraModel,FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample
from uav_monitoring.trajectory import GeoTrackFilter,local_offset


def main(root):
    spec=importlib.util.spec_from_file_location('uav_monitoring._baseline_geo',root/'baseline_source/uav_monitoring/geolocation.py')
    module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
    baseline=module.FlatGroundGeolocator(module.CameraModel.from_fov(640,360,100,70))
    current=FlatGroundGeolocator(CameraModel.from_fov(640,360,100,70))
    rng=np.random.default_rng(1057); differences=[]
    for index in range(500):
        sample=TelemetrySample(0,47,8,rng.uniform(20,100),rng.uniform(-10,10),rng.uniform(-10,10),rng.uniform(-180,180))
        u,v=rng.uniform(0,640),rng.uniform(0,360)
        a,b=baseline.locate(u,v,sample),current.locate(u,v,sample)
        differences.append(max(abs(a.north_m-b.north_m),abs(a.east_m-b.east_m)))
    compatibility=dict(samples=500,max_local_difference_m=max(differences),pass_tolerance_m=1e-10,
                       passed=max(differences)<1e-10)
    if not compatibility['passed']: raise RuntimeError('Default projection changed relative to frozen source')
    results=[]
    for motion in ('straight','turn','acceleration'):
        for sigma in (1.,2.,5.):
            raw=[]; filtered=[]; along_lag=[]
            for seed in range(50):
                rng=np.random.default_rng(seed+1000); filt=GeoTrackFilter()
                for i in range(300):
                    t=i*.1
                    if motion=='straight': point=np.array([2*t,0.]); velocity=np.array([2.,0.])
                    elif motion=='turn':
                        a=t*.1; point=np.array([20*np.sin(a),20*(1-np.cos(a))]); velocity=np.array([2*np.cos(a),2*np.sin(a)])
                    else:
                        point=np.array([.15*t*t,0.]); velocity=np.array([.3*t,0.])
                    z=point+rng.normal(0,sigma,2)
                    lat,lon=FlatGroundGeolocator._offset_wgs84(47,8,z[1],z[0])
                    estimate=filt.update(1,t,lat,lon)
                    p=local_offset(estimate['latitude'],estimate['longitude'],(47,8))
                    if i>=30:
                        raw.append(float(np.linalg.norm(z-point))); filtered.append(float(np.linalg.norm(p-point)))
                        speed2=velocity@velocity
                        if speed2>.25: along_lag.append(float((point-p)@velocity/speed2))
            results.append(dict(motion=motion,measurement_sigma_m=sigma,repeats=50,scored_samples=len(raw),
                   raw_rmse_m=float(np.sqrt(np.mean(np.square(raw)))),filtered_rmse_m=float(np.sqrt(np.mean(np.square(filtered)))),
                   signed_along_track_lag_s_mean=float(np.mean(along_lag)),
                   note='Signed along-track spatial residual divided by speed; stochastic lag proxy, not a fixed filter delay. First 3 s excluded from all variants.'))
    (root/'numerical_verification.json').write_text(json.dumps(dict(backward_compatibility=compatibility,
               synthetic_cv_filter=results,parameters_not_fitted=True),indent=2))
    print(json.dumps(dict(backward_compatibility=compatibility,synthetic_cv_filter=results),indent=2))


if __name__=='__main__': main(Path(sys.argv[1]))
