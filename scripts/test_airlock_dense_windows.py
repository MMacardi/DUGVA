"""Check tracking at 10 Hz around the predeclared sparse reference frames."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from scripts.score_airlock_experiment import associate_point, distance, stats
from uav_monitoring.config import PipelineConfig
from uav_monitoring.geolocation import CameraModel,FlatGroundGeolocator
from uav_monitoring.pipeline import VideoPipeline
from uav_monitoring.telemetry import TelemetrySeries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=Path('datasets/AirLock'))
    parser.add_argument('--labels',type=Path,default=Path('configs/airlock_reference_points.json'))
    args=parser.parse_args()
    import torch
    torch.set_num_threads(2)
    labels=json.loads(args.labels.read_text()); results=[]
    for sid,annotations in labels['sequences'].items():
        work=args.work/sid; output=work/'dense_windows'; output.mkdir(exist_ok=False)
        prep=json.loads((work/'preparation.json').read_text()); K=np.array(prep['calibration_K']); new_K=np.array(prep['prepared_K'])
        distortion=np.array(prep['distortion'])
        mx,my=cv2.initUndistortRectifyMap(K,distortion,None,new_K,(1280,720),cv2.CV_32FC1)
        geo=FlatGroundGeolocator(CameraModel(1280,720,new_K[0,0],new_K[1,1],640,360))
        base=TelemetrySeries.from_csv(work/'telemetry.csv')
        visual=TelemetrySeries.from_csv(work/'telemetry_visual_heading.csv')
        mapping=[json.loads(line) for line in (work/'frame_mapping.jsonl').read_text().splitlines()]
        cap=cv2.VideoCapture(str(args.dataset/'uav-video/1080p'/f'{sid}_1080p.mp4'))
        fps=cap.get(cv2.CAP_PROP_FPS)
        errors_zero=[]; errors_visual=[]; samples=[]; panels=[]; frames_processed=0
        try:
            for point in annotations['points']:
                ref=mapping[point['frame_id']]; target_index=ref['source_frame_index']
                start=max(0,target_index-120)
                # Original frame selection is exactly on the target-index lattice.
                start=target_index-((target_index-start)//6)*6
                end=min(target_index+120,int(base.last_timestamp*fps))
                folder=output/f'frame_{point["frame_id"]:04d}'; folder.mkdir()
                cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                writer=cv2.VideoWriter(str(folder/'video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/6,(1280,720))
                if not writer.isOpened(): raise ValueError('Cannot encode dense clip')
                selected=[]
                try:
                    for index in range(start,end+1):
                        if not cap.grab(): raise ValueError('Missing dense source frame')
                        if (index-start)%6: continue
                        ok,image=cap.retrieve()
                        if not ok: raise ValueError('Cannot decode dense frame')
                        image=cv2.remap(image,mx,my,cv2.INTER_LINEAR)
                        writer.write(image); selected.append(index)
                finally: writer.release()
                target_frame=selected.index(target_index)
                decoded=cv2.VideoCapture(str(folder/'video.mp4')); rows=[]
                try:
                    for local_id,source_id in enumerate(selected):
                        ok,_=decoded.read()
                        if not ok: raise ValueError('Dense exported frame missing')
                        pts=VideoPipeline._video_timestamp(decoded,cv2,local_id,fps/6)
                        pose=visual.interpolate(source_id/fps,max_gap_s=.51).as_dict(); pose['timestamp']=pts
                        rows.append(pose)
                finally: decoded.release()
                with (folder/'telemetry.csv').open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
                records=[]
                config=PipelineConfig(video_path=folder/'video.mp4',telemetry_path=folder/'telemetry.csv',
                                      model=str(args.model),classes=(3,4,5,8),device='cpu',
                                      horizontal_fov_deg=prep['horizontal_fov_deg'],vertical_fov_deg=prep['vertical_fov_deg'],
                                      max_sync_gap_s=.11,output_jsonl=folder/'targets.jsonl')
                summary=VideoPipeline(config).run(on_frame=lambda r,j:records.append(r))
                frames_processed+=summary.frames_processed
                predicted=records[target_frame]
                match=associate_point(predicted['targets'],point['pixel'])
                sample={'reference_frame_id':point['frame_id'],'source_frame_index':target_index,
                        'source_timestamp':ref['source_video_timestamp_s'],'clip_reference_frame':target_frame,
                        'clip_frames':len(records),'status':'unmatched','pixel':point['pixel']}
                image=cv2.imread(str(work/f'frame_{point["frame_id"]:04d}.jpg'))
                if match is not None and ref['vehicle_data_status']!='unavailable':
                    target=predicted['targets'][match]
                    if target['latitude'] is not None:
                        lat,lon=float(ref['vehicle_lat']),float(ref['vehicle_lon'])
                        error=distance(target['latitude'],target['longitude'],lat,lon)
                        sample.update(status='unique_image_match',visual_heading_error_m=error,
                                      tracking_id=target['tracking_id'],detected_class=target['class'])
                        errors_visual.append(error)
                        b=target['bbox']; u,v=(b['x1']+b['x2'])/2,(b['y1']+b['y2'])/2
                        zero=geo.locate(u,v,base.interpolate(target_index/fps,max_gap_s=.51))
                        zero_error=distance(zero.latitude,zero.longitude,lat,lon)
                        errors_zero.append(zero_error); sample['north_up_error_m']=zero_error
                        cv2.rectangle(image,(int(b['x1']),int(b['y1'])),(int(b['x2']),int(b['y2'])),(0,255,0),3)
                cv2.circle(image,tuple(point['pixel']),9,(0,255,255),2)
                thumb=cv2.resize(image,(640,360))
                caption=f'{sid} f={point["frame_id"]} '+(f"{sample['visual_heading_error_m']:.1f}m" if sample['status']!='unmatched' else 'no unique detection')
                cv2.putText(thumb,caption,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                panels.append(thumb); samples.append(sample)
                write_json(folder/'summary.json',{'pipeline':summary.as_dict(),'evaluation':sample})
                print(sid+' '+json.dumps(sample),flush=True)
        finally: cap.release()
        while len(panels)%2: panels.append(np.zeros((360,640,3),np.uint8))
        for start in range(0,len(panels),8):
            subset=panels[start:start+8]
            cv2.imwrite(str(output/f'associations_{start//8:02d}.jpg'),
                        np.vstack([np.hstack(subset[i:i+2]) for i in range(0,len(subset),2)]))
        result={'sequence':sid,'frames_processed':frames_processed,'windows':len(samples),
                'visual_heading':stats(errors_visual,len(samples)),'north_up_same_detections':stats(errors_zero,len(samples)),
                'samples':samples}
        results.append(result)
        write_json(args.work/'dense_accuracy_report.json',{'sequences':results,
                   'method':'Independent 10 Hz context windows around the same predeclared reference frames; fresh YOLO/BoT-SORT state per window.',
                   'north_up_comparison':'Same dense detections reprojected with the unchanged framework geolocator and yaw=0, no separate dense inference.',
                   'reference_identity_status':labels['identity_status'],
                   'limitations':['Sparse conditional GPS residual; not dataset-wide certified accuracy.',
                                  'Short reset windows do not measure long-term ID retention.',
                                  'All nadir, AGL, flat-ground and GPS time/uncertainty assumptions remain.']})


if __name__=='__main__': main()
