"""Strict prepared input, real YOLO/BoT-SORT and paired projection/filter ablations."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import cv2
from dataset_generator.common import write_json
from dataset_generator.prepare_framework import prepare
from dataset_generator.framework_benchmark import score
from dataset_generator.validation import read_jsonl
from scripts.run_scientific_airlock import ReplayTracker
from uav_monitoring.config import PipelineConfig
from uav_monitoring.pipeline import VideoPipeline


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--captures',type=Path,required=True); parser.add_argument('--model',type=Path,required=True)
    args=parser.parse_args()
    import torch
    torch.set_num_threads(2); torch.manual_seed(42); cv2.setNumThreads(2); cv2.setRNGSeed(42)
    args.output.mkdir(parents=True,exist_ok=False)
    datasets=[args.captures/f'{mode}_{seed}'/'06/attempt_001' for seed in (101,202)
              for mode in ('legacy','px4_wmm_physical')]
    datasets+=[Path('datasets/timing_125hz_20261026/06/attempt_001')]
    results=[]
    for dataset in datasets:
        label=dataset.parent.parent.name; work=args.output/label; work.mkdir()
        prepared=work/'prepared'; preparation=prepare(dataset,prepared)
        cal=json.loads((dataset/'calibration.json').read_text())
        camera=work/'camera.json'; write_json(camera,dict(width=cal['width'],height=cal['height'],K=cal['K']))
        variants={}; pipelines={}
        for surface in (0.,1.5):
            variant='ground' if surface==0 else 'roof_1_5m'; folder=work/variant; folder.mkdir()
            config=PipelineConfig(video_path=prepared/'video.avi',telemetry_path=prepared/'telemetry.csv',
                 model=str(args.model),classes=(3,4,5,8),device='cpu',camera_calibration_path=camera,
                 surface_height_m=surface,filter_geolocation=True,max_sync_gap_s=preparation['max_sync_gap_s'],
                 output_jsonl=folder/'targets.jsonl',output_video=folder/'annotated.mp4' if surface==0 else None)
            replay=ReplayTracker(work/'ground/targets.jsonl') if surface else None
            print('START '+label+' '+variant,flush=True)
            try: summary=VideoPipeline(config,tracker=replay).run()
            finally:
                if replay: replay.close()
            pipelines[variant]=summary.as_dict()
        # All predictions exist before scoring reads target/camera truth.
        for variant in ('ground','roof_1_5m'):
            folder=work/variant
            raw=score(dataset,prepared,folder/'targets.jsonl'); write_json(folder/'evaluation_raw.json',raw)
            records=read_jsonl(folder/'targets.jsonl')
            with (folder/'filtered_scoring.jsonl').open('w') as handle:
                for record in records:
                    item=copy.deepcopy(record)
                    for target in item['targets']:
                        loc=target.get('filtered_geolocation',{})
                        target['latitude']=loc.get('latitude'); target['longitude']=loc.get('longitude')
                    handle.write(json.dumps(item)+'\n')
            filtered=score(dataset,prepared,folder/'filtered_scoring.jsonl')
            write_json(folder/'evaluation_filtered.json',filtered)
            variants[variant]=dict(raw=raw['aggregate']['detector_pixel_px4_pose'],
                                  filtered=filtered['aggregate']['detector_pixel_px4_pose'],
                                  per_target_raw=raw['per_target'],detected_cars=raw['detected_cars'],
                                  matched_cars=raw['matched_cars'],id_changes=raw['id_changes_between_unambiguous_matches'],
                                  unavailable_telemetry_frames=raw['unavailable_telemetry_frames'])
        results.append(dict(dataset=str(dataset),label=label,variants=variants,pipelines=pipelines))
        write_json(args.output/'report.json',dict(datasets=results,model=str(args.model),
             weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
             scoring='Unique image-space full mesh IoU>=0.25; all variants share detections. Filtered scoring is explicit coordinate substitution after inference.',
             heldout_seed=202))
        print(label+' RESULTS '+json.dumps(variants),flush=True)


if __name__=='__main__': main()
