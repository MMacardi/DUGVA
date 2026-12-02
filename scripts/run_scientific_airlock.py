"""Continuous 10 Hz AirLock inference, paired geometric ablations, blind map registration.

The external adapter copies reference GPS into a separate frame mapping.
Those fields and labels never enter inference/registration; the scorer reads
them only after predictions are complete. Same detections across variants.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np

from dataset_generator.common import write_json
from scripts.run_airlock_experiment import prepare
from scripts.estimate_airlock_heading import estimate
from scripts.score_airlock_experiment import associate_point,distance,stats
from uav_monitoring.config import PipelineConfig
from uav_monitoring.models import BoundingBox,TrackedDetection
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.map_registration import MapRegistrar
from uav_monitoring.telemetry import TelemetrySeries
from uav_monitoring.trajectory import GeoTrackFilter


class ReplayTracker:
    def __init__(self,path):
        self.handle=Path(path).open(); self.index=0
    def track(self,frame):
        record=json.loads(next(self.handle))
        if record['frame_id']!=self.index: raise ValueError('Replay frame order mismatch')
        self.index+=1
        return [TrackedDetection(t['tracking_id'],t['class_id'],t['class'],t['confidence'],
                 BoundingBox(**t['bbox'])) for t in record['targets']],frame.copy()
    def close(self): self.handle.close()


def run_sequence(root,dataset,model,sid):
    work=root/sid; prep=prepare(dataset,sid,work,step=6)
    heading=estimate(work); print(sid+' heading '+json.dumps(heading),flush=True)
    camera=work/'camera.json'
    write_json(camera,dict(width=1280,height=720,K=prep['prepared_K'],distortion=[],
               note='Already rectified pixels; prepared CSV is virtual camera-platform pose, no second mount transform.'))
    common=dict(video_path=work/'video.mp4',telemetry_path=work/'telemetry_visual_heading.csv',
                model=str(model),classes=(3,4,5,8),device='cpu',camera_calibration_path=camera,
                max_sync_gap_s=.11,filter_geolocation=True)
    configs={}
    for surface in (0.,1.5):
        label='ground' if surface==0 else 'roof_1_5m'
        folder=work/label; folder.mkdir()
        cfg=PipelineConfig(**common,surface_height_m=surface,output_jsonl=folder/'targets.jsonl',
                           output_video=folder/'annotated.mp4' if surface==0 else None)
        replay=ReplayTracker(work/'ground/targets.jsonl') if surface else None
        print(sid+' START '+label,flush=True)
        last=[time.monotonic()]
        def progress(record,_):
            if time.monotonic()-last[0]>20:
                print(sid+' '+label+' frame '+str(record['frame_id']),flush=True); last[0]=time.monotonic()
        try: summary=VideoPipeline(cfg,tracker=replay).run(on_frame=progress)
        finally:
            if replay: replay.close()
        configs[label]=summary.as_dict(); write_json(folder/'summary.json',summary.as_dict())
    # Registration is target-independent; no labels or vehicle GPS opened here.
    cap=cv2.VideoCapture(str(work/'video.mp4'))
    telemetry=TelemetrySeries.from_csv(work/'telemetry_visual_heading.csv')
    registrar=MapRegistrar(dataset/'reference-map/basemap/naip_z17.tif')
    map_report={'attempts':0,'accepted':0,'rejected':0}; last=[time.monotonic()]
    try:
        with (work/'map_registrations.jsonl').open('w') as handle:
            index=0
            while True:
                ok,frame=cap.read()
                if not ok: break
                if index%5: index+=1; continue
                pts=VideoPipeline._video_timestamp(cap,cv2,index,prep['fps'])
                sample=telemetry.interpolate(pts,max_gap_s=.11)
                item=dict(frame_id=index,timestamp=pts,status='rejected')
                map_report['attempts']+=1
                try: solution=registrar.register(frame,sample.latitude,sample.longitude)
                except ValueError as exc:
                    item['reason']=str(exc); map_report['rejected']+=1
                else:
                    item.update(status='accepted',homography=solution.homography.tolist(),
                                transform=list(solution.transform),crs=str(solution.crs),diagnostics=solution.diagnostics)
                    map_report['accepted']+=1
                handle.write(json.dumps(item)+'\n'); index+=1
                if time.monotonic()-last[0]>20:
                    print(sid+' map '+json.dumps(map_report),flush=True); last[0]=time.monotonic()
    finally: cap.release(); registrar.close()
    write_json(work/'map_summary.json',map_report)
    # Scoring begins only now. Mapping GPS is withheld from inference.
    return score_sequence(root,work,sid,configs,map_report)


def score_sequence(root,work,sid,configs,map_report):
    from uav_monitoring.map_registration import MapSolution
    from affine import Affine
    mapping=[json.loads(line) for line in (work/'frame_mapping.jsonl').read_text().splitlines()]
    labels=json.loads(Path('configs/airlock_reference_points.json').read_text())
    old_mapping=[json.loads(line) for line in (Path('runs/airlock_20261030_verified')/sid/'frame_mapping.jsonl').read_text().splitlines()]
    lookup={m['source_frame_index']:m['frame_id'] for m in mapping}
    records={name:[json.loads(line) for line in (work/name/'targets.jsonl').read_text().splitlines()]
             for name in ('ground','roof_1_5m')}
    registrations={r['frame_id']:r for r in map(json.loads,(work/'map_registrations.jsonl').read_text().splitlines())}
    errors={k:[] for k in ('ground_raw','ground_filtered','roof_raw','roof_filtered','map_raw')}
    samples=[]
    for point in labels['sequences'][sid]['points']:
        source_id=old_mapping[point['frame_id']]['source_frame_index']
        frame_id=lookup[source_id]; ref=mapping[frame_id]
        sample=dict(reference_frame=point['frame_id'],source_frame_index=source_id,frame_id=frame_id,status='unmatched')
        match=associate_point(records['ground'][frame_id]['targets'],point['pixel'])
        if match is not None and ref['vehicle_data_status']!='unavailable':
            lat,lon=float(ref['vehicle_lat']),float(ref['vehicle_lon'])
            sample['status']='unique_image_match'
            target=records['ground'][frame_id]['targets'][match]
            sample['track_id']=target['tracking_id']
            for label,prefix in [('ground','ground'),('roof_1_5m','roof')]:
                t=records[label][frame_id]['targets'][match]
                for variant,loc in [('raw',t),('filtered',t.get('filtered_geolocation',{}))]:
                    if loc.get('latitude') is not None:
                        error=distance(loc['latitude'],loc['longitude'],lat,lon)
                        errors[prefix+'_'+variant].append(error); sample[prefix+'_'+variant+'_error_m']=error
            reg=registrations.get(frame_id)
            if reg and reg['status']=='accepted':
                solution=MapSolution(np.asarray(reg['homography']),Affine(*reg['transform'][:6]),reg['crs'],reg['diagnostics'])
                b=target['bbox']; location=solution.locate((b['x1']+b['x2'])/2,(b['y1']+b['y2'])/2)
                error=distance(location['latitude'],location['longitude'],lat,lon)
                errors['map_raw'].append(error); sample['map_raw_error_m']=error
        samples.append(sample)
    result=dict(sequence=sid,pipelines=configs,map_registration=map_report,
                metrics={k:stats(v,len(samples)) for k,v in errors.items()},samples=samples,
                limitations=labels['identity_status'],
                note='Continuous full-flight tracking at 9.99 Hz, no resets at reference points. Map registration at 1.998 Hz. Sparse exploratory GPS residuals, not full MOT or certified geolocation.')
    write_json(work/'evaluation.json',result)
    print(sid+' RESULTS '+json.dumps(result['metrics']),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=Path('datasets/AirLock'))
    parser.add_argument('--model',type=Path,required=True); args=parser.parse_args()
    import torch
    torch.set_num_threads(2); torch.manual_seed(42); cv2.setNumThreads(2); cv2.setRNGSeed(42)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'input_manifest.json',dict(weights=str(args.model),weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(Path('configs/airlock_reference_points.json').read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((args.output.parent/'PROTOCOL_RU.md').read_bytes()).hexdigest(),
        methods_sha256=hashlib.sha256((args.output.parent/'METHODS_FIXED.json').read_bytes()).hexdigest()))
    results=[]
    for sid in ('DJI_1002','DJI_1005'):
        results.append(run_sequence(args.output,args.dataset,args.model,sid))
        write_json(args.output/'report.json',dict(sequences=results))


if __name__=='__main__': main()
