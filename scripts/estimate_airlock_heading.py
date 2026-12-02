"""Infer a provisional camera heading from static-scene motion and UAV GPS only."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


def heading_from_motion(affine, delta_east, delta_north, centre=(320,180)):
    """Scene displacement is opposite camera translation in destination axes."""
    flow=affine@np.array([*centre,1.])-np.asarray(centre)
    return math.degrees(math.atan2(delta_east,delta_north)-math.atan2(-flow[0],flow[1]))%360


def fit_motion(a,b,matcher):
    points_a,desc_a=a; points_b,desc_b=b
    if desc_a is None or desc_b is None: return None,0
    pairs=matcher.knnMatch(desc_a,desc_b,k=2)
    good=[x[0] for x in pairs if len(x)==2 and x[0].distance<.75*x[1].distance]
    if len(good)<20: return None,0
    src=np.float32([points_a[m.queryIdx] for m in good]); dst=np.float32([points_b[m.trainIdx] for m in good])
    transform,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=2000,confidence=.995)
    count=int(inliers.sum()) if inliers is not None else 0
    if transform is None or count<20: return None,count
    scale=float(np.linalg.norm(transform[:,0]))
    if not .85<scale<1.15: return None,count
    return transform,count


def estimate(work):
    with (work/'telemetry.csv').open() as handle: rows=list(csv.DictReader(handle))
    detector=cv2.ORB_create(nfeatures=1800); matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    cap=cv2.VideoCapture(str(work/'video.mp4')); features=[]
    fps=cap.get(cv2.CAP_PROP_FPS)
    lag=max(1,round(2*fps))
    try:
        while True:
            ok,image=cap.read()
            if not ok: break
            gray=cv2.cvtColor(cv2.resize(image,(640,360)),cv2.COLOR_BGR2GRAY)
            keypoints,desc=detector.detectAndCompute(gray,None)
            features.append((np.float32([p.pt for p in keypoints]),desc))
    finally: cap.release()
    if len(features)!=len(rows): raise ValueError('Video/telemetry count mismatch')
    relative=np.zeros(len(rows)); missing=0
    for i in range(1,len(rows)):
        matrix,count=fit_motion(features[i-1],features[i],matcher)
        if matrix is None:
            relative[i]=relative[i-1]; missing+=1
        else:
            relative[i]=relative[i-1]-math.degrees(math.atan2(matrix[1,0],matrix[0,0]))
    candidates=[]
    for j in range(lag,len(rows)):
        i=j-lag
        lat0,lat1=map(math.radians,(float(rows[i]['latitude']),float(rows[j]['latitude'])))
        dn=(lat1-lat0)*6371000
        de=math.radians(float(rows[j]['longitude'])-float(rows[i]['longitude']))*6371000*math.cos((lat0+lat1)/2)
        if math.hypot(de,dn)<2.: continue
        matrix,count=fit_motion(features[i],features[j],matcher)
        if matrix is None: continue
        flow=matrix@np.array([320,180,1.])-np.array([320,180])
        if np.linalg.norm(flow)<3: continue
        heading=heading_from_motion(matrix,de,dn)
        candidates.append({'frame_id':j,'offset_deg':(heading-relative[j])%360,'inliers':count})
    if len(candidates)<20: raise ValueError('Insufficient independent moving-background/GPS intervals')
    offsets=np.array([c['offset_deg'] for c in candidates])
    seed=math.degrees(math.atan2(np.mean(np.sin(np.radians(offsets))),np.mean(np.cos(np.radians(offsets)))))
    wrapped=(offsets-seed+180)%360-180
    median=float(np.median(wrapped)); residual=np.abs(wrapped-median)
    keep=residual<=30
    if keep.sum()<20: raise ValueError('Heading alignment inconsistent')
    offset=seed+float(np.median(wrapped[keep]))
    for index,row in enumerate(rows): row['yaw']=float((relative[index]+offset)%360)
    with (work/'telemetry_visual_heading.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report={'method':'ORB static-scene RANSAC similarity transforms + UAV GPS translation; global camera heading alignment',
            'offline_preprocessing':True,'motion_lag_frames':lag,
            'uses_vehicle_gps':False,'frames':len(rows),'missing_adjacent_transforms':missing,
            'motion_intervals':len(candidates),'accepted_intervals':int(keep.sum()),
            'offset_deg':offset%360,'alignment_residual_median_deg':float(np.median(residual[keep])),
            'alignment_residual_p90_deg':float(np.percentile(residual[keep],90)),
            'limitations':['Nadir, flat static scene and limited scale change assumed.',
                           'GPS-motion/visual-motion agreement is not independently measured yaw accuracy.',
                           'Cumulative visual rotation may drift; invalid transitions hold previous angle.',
                           'UAV altitude still treated as AGL; vehicle clock alignment supplied by dataset.']}
    write_json(work/'visual_heading_report.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(2)
    report=estimate(args.work); print(json.dumps(report),flush=True)
    prep=json.loads((args.work/'preparation.json').read_text())
    config=PipelineConfig(video_path=args.work/'video.mp4',telemetry_path=args.work/'telemetry_visual_heading.csv',
                          model=str(args.model),classes=(3,5,8),device='cpu',
                          horizontal_fov_deg=prep['horizontal_fov_deg'],vertical_fov_deg=prep['vertical_fov_deg'],
                          max_sync_gap_s=.51,output_jsonl=args.work/'targets_visual_heading.jsonl',
                          output_video=args.work/'annotated_visual_heading.mp4')
    summary=VideoPipeline(config).run()
    write_json(args.work/'visual_heading_pipeline_summary.json',summary.as_dict())
    print(json.dumps(summary.as_dict()),flush=True)


if __name__=='__main__': main()
