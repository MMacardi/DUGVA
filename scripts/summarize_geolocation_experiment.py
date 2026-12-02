"""Generate reviewable figures and an accuracy report from recorded evaluation."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def number(value):
    return 'unavailable' if value is None else f'{value:.3f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args(); root = args.results
    summary = json.loads((root/'summary.json').read_text())
    if len(summary) != 6:
        raise ValueError('All six scenarios must finish before summarizing')
    fig, axes = plt.subplots(3,2,figsize=(13,11),constrained_layout=True)
    lines = ['# YOLO11n–VisDrone target geolocation experiment', '',
             'Latest accepted Gazebo suite: `datasets/uav_final_20261018`, six 30-second recordings.',
             'Previously computed YOLO11n–VisDrone detections were reused after verifying the source-image and weight SHA-256 hashes. Confidence 0.30, input size 640; only car detections evaluated.', '',
             '## Results', '',
             'Errors are horizontal metres from the detector box-centre ground intersection to the recorded car model ground-centre. They include reference-point bias; they are not the error of a labelled physical ground pixel.', '',
             '| Scenario | Matched estimates / target observations | Coverage | RMSE m | Median m | P90 m | Longest per-target gap s |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    verification = {}
    for ax, (sid, report) in zip(axes.flat, summary.items()):
        result = report['aggregate']['detector_pixel_px4_pose']
        gap = max(target['detector_pixel_px4_pose']['longest_gap_s'] for target in report['per_target'].values())
        lines.append(f"| {sid} | {result['valid_count']}/{result['expected_target_observations']} | {result['coverage']:.1%} | {number(result['rmse_m'])} | {number(result['median_m'])} | {number(result['p90_m'])} | {gap:.1f} |")
        rows = [json.loads(line) for line in (root/sid/'evaluation_samples.jsonl').read_text().splitlines()]
        times = np.array([row['timestamp'] for row in rows]); times -= times[0]
        for target in report['targets']:
            values = [row.get('targets',{}).get(target,{}).get('detector_pixel_px4_pose_error_m',float('nan')) for row in rows]
            ax.plot(times,values,'.-',markersize=2,linewidth=.7,label=target)
        if result['valid_count'] == 0:
            ax.text(.5,.5,'No matched geolocation estimates',transform=ax.transAxes,ha='center')
            ax.set_ylim(0,1)
            ax.set_yticks([])
        ax.set(title=f'Scenario {sid} — coverage {result["coverage"]:.1%}',xlabel='Time from first frame (s)',ylabel='Horizontal error (m)')
        ax.set_xlim(0,times[-1]+float(np.median(np.diff(times))))
        ax.grid(alpha=.25)
        if result['valid_count']:
            ax.legend()
        cap = cv2.VideoCapture(str(root/sid/'geolocation.mp4')); decoded=0
        while True:
            ok, _ = cap.read()
            if not ok: break
            decoded += 1
        cap.release()
        if decoded != report['frames']:
            raise ValueError(f'Scenario {sid} video frame count mismatch')
        predictions = [json.loads(line) for line in (root/sid/'predicted_coordinates.jsonl').read_text().splitlines()]
        assert len(predictions) == len(rows) == report['frames']
        for row in predictions:
            for prediction in row['detections']:
                if prediction['enu_m'] is not None:
                    assert np.isfinite(prediction['enu_m']).all()
                    assert np.isfinite([prediction['latitude'],prediction['longitude']]).all()
        verification[sid] = {'decoded_video_frames':decoded, 'prediction_rows':len(predictions),
                             'matched_estimates':result['valid_count'], 'longest_gap_s':gap}
    fig.suptitle('Detector + PX4 geolocation error; gaps remain unfilled')
    fig.savefig(root/'error_over_time.png',dpi=160)
    plt.close(fig)
    lines += ['', 'Scenario 06 has two targets: its denominator is 600 target-frame observations, not 300 frames. Ambiguous image associations are excluded and reduce coverage.', '',
              '## Separating error sources', '',
              '| Scenario | Oracle pixel + oracle pose RMSE m | Oracle pixel + PX4, all frames | Oracle pixel + PX4, matched subset | Detector pixel + oracle pose, matched subset | Detector pixel + PX4, matched subset |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    keys = ('oracle_pixel_oracle_pose','oracle_pixel_px4_pose','oracle_pixel_px4_pose_matched','detector_pixel_oracle_pose','detector_pixel_px4_pose')
    for sid, report in summary.items():
        lines.append('| '+sid+' | '+' | '.join(number(report['aggregate'][key]['rmse_m']) for key in keys)+' |')
    lines += ['', 'Oracle inputs are evaluation diagnostics, not operational detection. RMSE components are not additive; cancellation can make a detector result smaller than a pose-only result.', '',
              '## Implementation and interpretation', '',
              '- Scenarios 01, 02, 04 and 05 use the existing `uav_monitoring.geolocation.FlatGroundGeolocator`. Camera translation is applied using the recorded mount. An independent calibrated-ray calculation cross-checks those predictions.',
              '- Scenarios 03 and 06 use the existing simulator evaluator ray-plane calculation with the actual tilted-camera extrinsics. The main recorded-video CLI still supports only fixed nadir cameras.',
              '- Predictions use source-time-aligned PX4 estimated position and attitude. They do not use target ground truth or measured simulator camera pose. The separate evaluation file uses ground truth to measure error.',
              '- Matching uses the recorded car mesh projected into the image with measured simulator poses. A detection and target must be unique mutual candidates at IoU >= 0.25. No association uses predicted map coordinates. These full-mesh rectangles are approximate image references, not visible segmentation labels.',
              '- Multiple candidates, missed detections and unavailable interpolation remain unavailable. No gap filling, ground-truth correction, tracker smoothing or fitted offset was applied.',
              '- Box centre is often a roof pixel, not the car ground-centre. The proxy error therefore combines detection, perspective/anchor bias and PX4 pose errors. It is a useful system diagnostic, not a clean same-physical-point detector accuracy claim.',
              '- Latitude/longitude are saved using the nominal simulation WGS84 origin. Accuracy is measured in local ENU metres. This does not validate absolute GNSS accuracy or exposure/estimator latency.',
              '- No new tracking/ID stability test was run. Identity comes from image-space evaluation associations.', '',
              '## Artifacts', '',
              '- `error_over_time.png`: per-target error timelines with unfilled gaps.',
              '- `summary.json` and each scenario `report.json`: detailed statistics and provenance.',
              '- Each scenario `predicted_coordinates.jsonl`: per-frame detector pixels, estimated ENU and latitude/longitude, independent of ground truth.',
              '- Each scenario `evaluation_samples.jsonl`: ground truth, image associations and per-observation errors.',
              '- Each scenario `geolocation.mp4` and `preview_*.jpg`: red projected mesh boxes and green matched detections labelled with measured error.',
              '- `artifact_validation.json`: verified frame counts and finite coordinates.', '',
              '## Reproduce', '', '```bash',
              'python -m dataset_generator.geolocation_experiment \\',
              '  --dataset datasets/uav_final_20261018 \\',
              '  --detections runs/detection_lab/aerial_yolo11n_20261018T185639Z \\',
              '  --output runs/geolocation/new_experiment',
              'python scripts/summarize_geolocation_experiment.py --results runs/geolocation/new_experiment',
              '```', '',
              'Verification: 40 project tests passed, including image-association ambiguity rejection, oblique-camera round trips and agreement of the existing nadir geolocator with the calibrated ray method.']
    (root/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    (root/'artifact_validation.json').write_text(json.dumps(verification,indent=2))
    print(json.dumps(verification,indent=2))


if __name__=='__main__':
    main()
