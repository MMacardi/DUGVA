"""Additional bottom-centre hypothesis, identical cached detections/IDs."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from dataset_generator.common import write_json
from dataset_generator.framework_benchmark import score
from scripts.run_scientific_airlock import ReplayTracker
from scripts.score_airlock_experiment import associate_point,distance,stats
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


def main(root):
    output=root/'anchor_ablation'; output.mkdir(exist_ok=False)
    results=[]; cv2.setNumThreads(2)
    simulation=json.loads((root/'simulation/report.json').read_text())
    for item in simulation['datasets']:
        work=root/'simulation'/item['label']; folder=output/item['label']; folder.mkdir()
        replay=ReplayTracker(work/'ground/targets.jsonl')
        config=PipelineConfig(video_path=work/'prepared/video.avi',telemetry_path=work/'prepared/telemetry.csv',
              camera_calibration_path=work/'camera.json',geolocation_anchor='bottom_center',filter_geolocation=True,
              max_sync_gap_s=.04,output_jsonl=folder/'targets.jsonl')
        try: summary=VideoPipeline(config,tracker=replay).run()
        finally: replay.close()
        evaluation=score(Path(item['dataset']),work/'prepared',folder/'targets.jsonl')
        write_json(folder/'evaluation.json',evaluation)
        results.append(dict(dataset=item['label'],kind='simulation',raw=evaluation['aggregate']['detector_pixel_px4_pose']))
    labels=json.loads(Path('configs/airlock_reference_points.json').read_text())
    for sid in ('DJI_1002','DJI_1005'):
        work=root/'airlock'/sid; folder=output/sid; folder.mkdir()
        replay=ReplayTracker(work/'ground/targets.jsonl')
        config=PipelineConfig(video_path=work/'video.mp4',telemetry_path=work/'telemetry_visual_heading.csv',
              camera_calibration_path=work/'camera.json',geolocation_anchor='bottom_center',filter_geolocation=True,
              max_sync_gap_s=.11,output_jsonl=folder/'targets.jsonl')
        try: summary=VideoPipeline(config,tracker=replay).run()
        finally: replay.close()
        records=[json.loads(line) for line in (folder/'targets.jsonl').read_text().splitlines()]
        mapping=[json.loads(line) for line in (work/'frame_mapping.jsonl').read_text().splitlines()]
        old=[json.loads(line) for line in (Path('runs/airlock_20261030_verified')/sid/'frame_mapping.jsonl').read_text().splitlines()]
        lookup={r['source_frame_index']:r['frame_id'] for r in mapping}
        errors=[]; filtered=[]; samples=[]
        for point in labels['sequences'][sid]['points']:
            index=lookup[old[point['frame_id']]['source_frame_index']]; ref=mapping[index]
            match=associate_point(records[index]['targets'],point['pixel'])
            item=dict(frame_id=index,status='unmatched')
            if match is not None and ref['vehicle_data_status']!='unavailable':
                target=records[index]['targets'][match]
                if target['latitude'] is not None:
                    lat,lon=float(ref['vehicle_lat']),float(ref['vehicle_lon'])
                    error=distance(target['latitude'],target['longitude'],lat,lon); errors.append(error)
                    item.update(status='matched',raw_error_m=error)
                    loc=target.get('filtered_geolocation',{})
                    if loc.get('latitude') is not None:
                        error=distance(loc['latitude'],loc['longitude'],lat,lon); filtered.append(error)
                        item['filtered_error_m']=error
            samples.append(item)
        result=dict(dataset=sid,kind='airlock',raw=stats(errors,len(samples)),filtered=stats(filtered,len(samples)),samples=samples)
        results.append(result); write_json(folder/'evaluation.json',result)
    write_json(output/'report.json',dict(results=results,note='Post-protocol exploratory bottom-centre hypothesis. No parameter selection by errors.'))
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
