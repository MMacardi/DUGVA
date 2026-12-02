"""Score sparse image-space associations; never choose targets by GPS error."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from dataset_generator.common import write_json
from uav_monitoring.geolocation import CameraModel,FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySeries


def distance(lat,lon,ref_lat,ref_lon):
    latitude=math.radians(ref_lat); e2=6.69437999014e-3
    denom=math.sqrt(1-e2*math.sin(latitude)**2)
    meridian=6378137.*(1-e2)/denom**3; prime=6378137./denom
    dn=math.radians(lat-ref_lat)*meridian
    de=math.radians((lon-ref_lon+180)%360-180)*prime*math.cos(latitude)
    return math.hypot(dn,de)


def associate_point(targets,point,margin=4):
    x,y=point
    candidates=[]
    for index,target in enumerate(targets):
        if target['class'] not in ('car','van','truck','bus'): continue
        b=target['bbox']
        if b['x1']-margin<=x<=b['x2']+margin and b['y1']-margin<=y<=b['y2']+margin:
            candidates.append(index)
    return candidates[0] if len(candidates)==1 else None


def stats(values,total):
    return {'count':len(values),'annotated_frames':total,'coverage':len(values)/total,
            'rmse_m':float(np.sqrt(np.mean(np.square(values)))) if values else None,
            'median_m':float(np.median(values)) if values else None,
            'p90_m':float(np.percentile(values,90)) if values else None,
            'max_m':max(values) if values else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=Path('datasets/AirLock'))
    parser.add_argument('--labels',type=Path,default=Path('configs/airlock_reference_points.json'))
    args=parser.parse_args()
    labels=json.loads(args.labels.read_text()); reports=[]
    for sid,annotations in labels['sequences'].items():
        work=args.output/sid
        mapping=[json.loads(line) for line in (work/'frame_mapping.jsonl').read_text().splitlines()]
        prep=json.loads((work/'preparation.json').read_text()); K=prep['prepared_K']
        geo=FlatGroundGeolocator(CameraModel(1280,720,K[0][0],K[1][1],640,360))
        modes={}
        for mode,prediction_file,telemetry_file in (
            ('north_up_assumed','targets.jsonl','telemetry.csv'),
            ('visual_uav_gps_heading','targets_visual_heading.jsonl','telemetry_visual_heading.csv')):
            predictions=[json.loads(line) for line in (work/prediction_file).read_text().splitlines()]
            series=TelemetrySeries.from_csv(work/telemetry_file)
            errors=[]; point_errors=[]; samples=[]; panels=[]
            for point in annotations['points']:
                i=point['frame_id']; pixel=point['pixel']; record=predictions[i]; ref=mapping[i]
                if record['frame_id']!=i or ref['frame_id']!=i: raise ValueError('Frame mapping mismatch')
                sample={'frame_id':i,'timestamp':record['timestamp'],'pixel':pixel,'match_status':'unavailable'}
                image=cv2.imread(str(work/f'frame_{i:04d}.jpg'))
                if ref['vehicle_data_status']!='unavailable':
                    lat,lon=float(ref['vehicle_lat']),float(ref['vehicle_lon'])
                    location=geo.locate(*pixel,series.interpolate(record['timestamp']))
                    sample['manual_pixel_error_m']=distance(location.latitude,location.longitude,lat,lon)
                    point_errors.append(sample['manual_pixel_error_m'])
                    index=associate_point(record['targets'],pixel)
                    if index is not None:
                        target=record['targets'][index]
                        if target['latitude'] is not None:
                            error=distance(target['latitude'],target['longitude'],lat,lon)
                            errors.append(error)
                            sample.update(match_status='unique_image_point_in_box',tracking_id=target['tracking_id'],
                                          error_m=error,predicted_latitude=target['latitude'],predicted_longitude=target['longitude'],
                                          reference_latitude=lat,reference_longitude=lon)
                            b=target['bbox']; cv2.rectangle(image,(int(b['x1']),int(b['y1'])),(int(b['x2']),int(b['y2'])),(0,255,0),3)
                samples.append(sample)
                cv2.circle(image,tuple(pixel),9,(0,255,255),2)
                caption=f'{sid} f={i} '+(f"error {sample['error_m']:.1f}m" if 'error_m' in sample else 'no unique detection')
                thumb=cv2.resize(image,(640,360)); cv2.putText(thumb,caption,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
                panels.append(thumb)
            while len(panels)%2: panels.append(np.zeros((360,640,3),np.uint8))
            for start in range(0,len(panels),8):
                subset=panels[start:start+8]
                cv2.imwrite(str(work/f'associations_{mode}_{start//8:02d}.jpg'),
                            np.vstack([np.hstack(subset[i:i+2]) for i in range(0,len(subset),2)]))
            modes[mode]={'detector_coordinate_error':stats(errors,len(annotations['points'])),
                         'manual_pixel_coordinate_error':stats(point_errors,len(annotations['points'])),
                         'samples':samples,'annotated_exclusions':annotations['excluded']}
        with (args.dataset/'telemetry/vehicle'/f'{sid}.csv').open() as handle:
            gps=[float(row['Horizontal Accuracy (m)']) for row in csv.DictReader(handle) if row['Horizontal Accuracy (m)']]
        reports.append({'sequence':sid,'modes':modes,'vehicle_reported_gps_accuracy_median_m':float(np.median(gps)),
                        'vehicle_reported_gps_accuracy_p90_m':float(np.percentile(gps,90)),
                        'heading_estimation':json.loads((work/'visual_heading_report.json').read_text())})
    report={'sequences':reports,'labels':str(args.labels),'labels_sha256':hashlib.sha256(args.labels.read_bytes()).hexdigest(),
            'association':'Unique vehicle bbox containing independently marked image point, 4px tolerance; no GPS-distance target selection.',
            'reference_identity_status':labels['identity_status'],
            'interpretation':'Exploratory conditional GPS residual on sparse visually inferred target labels, not validated dataset-wide absolute accuracy.',
            'limitations':['Unknown gimbal/body angles; altitude datum assumed AGL; locally flat ground.',
                           'Vehicle time synchronization inherited from dataset, not independently calibrated.',
                           'Phone GPS uncertainty, antenna-to-roof/ground-centre offset and approximate manual points remain.',
                           'Sparse labels selected by image visibility, excluded ambiguity listed explicitly.',
                           'All other detected cars lack independent reference trajectories.']}
    write_json(args.output/'accuracy_report.json',report)
    print(json.dumps([{ 'sequence':s['sequence'],'modes':{k:v['detector_coordinate_error'] for k,v in s['modes'].items()}} for s in reports],indent=2))


if __name__=='__main__': main()
