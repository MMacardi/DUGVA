"""Prospectively amended sparse LoFTR experiment; labels never choose a transform."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from affine import Affine
from dataset_generator.common import write_json
from scripts.score_airlock_experiment import associate_point,distance,stats
from uav_monitoring.map_registration import LoFTRMapRegistrar,MapSolution
from uav_monitoring.telemetry import TelemetrySeries


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True); args=parser.parse_args()
    import torch
    torch.set_num_threads(2); torch.manual_seed(42); cv2.setNumThreads(2); cv2.setRNGSeed(42)
    output=args.work/'loftr'; output.mkdir(exist_ok=False)
    labels=json.loads(Path('configs/airlock_reference_points.json').read_text())
    selection={}
    for sid in ('DJI_1002','DJI_1005'):
        mapping=[json.loads(line) for line in (args.work/'airlock'/sid/'frame_mapping.jsonl').read_text().splitlines()]
        old=[json.loads(line) for line in (Path('runs/airlock_20261030_verified')/sid/'frame_mapping.jsonl').read_text().splitlines()]
        lookup={m['source_frame_index']:m['frame_id'] for m in mapping}
        selection[sid]=sorted(set(range(0,len(mapping),50))|{lookup[old[p['frame_id']]['source_frame_index']] for p in labels['sequences'][sid]['points']})
    write_json(output/'selection.json',dict(frames=selection,weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
          amendment_sha256=hashlib.sha256((args.work/'AMENDMENT_LOFTR_RU.md').read_bytes()).hexdigest()))
    registrar=LoFTRMapRegistrar('datasets/AirLock/reference-map/basemap/naip_z17.tif',args.weights)
    reports=[]
    try:
        for sid,indices in selection.items():
            work=args.work/'airlock'/sid
            telemetry=TelemetrySeries.from_csv(work/'telemetry_visual_heading.csv')
            cap=cv2.VideoCapture(str(work/'video.mp4')); registrations={}; started=time.monotonic()
            with (output/(sid+'_registrations.jsonl')).open('w') as handle:
                try:
                    for index in indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,index); ok,frame=cap.read()
                        if not ok: raise ValueError('Missing selected source frame')
                        timestamp=index/cap.get(cv2.CAP_PROP_FPS)
                        pose=telemetry.interpolate(timestamp,max_gap_s=.11)
                        item=dict(frame_id=index,status='rejected')
                        try: solution=registrar.register(frame,pose.latitude,pose.longitude,yaw_deg=pose.yaw)
                        except ValueError as exc: item['reason']=str(exc)
                        else:
                            item.update(status='accepted',homography=solution.homography.tolist(),
                                        transform=list(solution.transform),crs=str(solution.crs),diagnostics=solution.diagnostics)
                        handle.write(json.dumps(item)+'\n'); handle.flush(); registrations[index]=item
                        print(sid+' LoFTR '+str(index)+' '+item['status']+' '+item.get('reason',''),flush=True)
                finally: cap.release()
            # Score only after all transformations for this sequence are fixed.
            predictions=[json.loads(line) for line in (work/'ground/targets.jsonl').read_text().splitlines()]
            mapping=[json.loads(line) for line in (work/'frame_mapping.jsonl').read_text().splitlines()]
            if len(predictions)!=len(mapping): raise ValueError('Continuous tracker has not completed')
            old=[json.loads(line) for line in (Path('runs/airlock_20261030_verified')/sid/'frame_mapping.jsonl').read_text().splitlines()]
            lookup={m['source_frame_index']:m['frame_id'] for m in mapping}
            errors=[]; samples=[]; common_geometry=[]
            for point in labels['sequences'][sid]['points']:
                index=lookup[old[point['frame_id']]['source_frame_index']]
                reg=registrations[index]; record=predictions[index]; ref=mapping[index]
                item=dict(reference_frame=point['frame_id'],frame_id=index,status=reg['status'])
                match=associate_point(record['targets'],point['pixel'])
                if reg['status']=='accepted' and match is not None and ref['vehicle_data_status']!='unavailable':
                    target=record['targets'][match]; b=target['bbox']
                    solution=MapSolution(np.asarray(reg['homography']),Affine(*reg['transform'][:6]),reg['crs'],reg['diagnostics'])
                    loc=solution.locate((b['x1']+b['x2'])/2,(b['y1']+b['y2'])/2)
                    lat,lon=float(ref['vehicle_lat']),float(ref['vehicle_lon'])
                    error=distance(loc['latitude'],loc['longitude'],lat,lon)
                    geo_error=distance(target['latitude'],target['longitude'],lat,lon)
                    errors.append(error); common_geometry.append(geo_error)
                    item.update(status='scored',error_m=error,geometry_same_observation_error_m=geo_error,
                                prediction=loc,inliers=reg['diagnostics']['inliers'])
                samples.append(item)
            report=dict(sequence=sid,attempts=len(indices),accepted=sum(r['status']=='accepted' for r in registrations.values()),
                        elapsed_s=time.monotonic()-started,metrics=stats(errors,len(samples)),
                        geometry_same_observations=stats(common_geometry,len(samples)),samples=samples,
                        note='Sparse exploratory amendment; no transform chosen by vehicle GPS. Acceptance coverage is mandatory context for RMSE.')
            reports.append(report); write_json(output/'report.json',dict(sequences=reports))
    finally: registrar.close()


if __name__=='__main__': main()
