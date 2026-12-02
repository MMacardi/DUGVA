"""Offline timing perturbations and measured same-seed repeat comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from dataset_generator.alignment import interpolate
from dataset_generator.common import write_json
from dataset_generator.evaluate import evaluate
from dataset_generator.validation import read_jsonl, save_alignment


def frames(folder):
    with (folder / 'frame_index.csv').open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--repeat', type=Path, required=True)
    args = parser.parse_args()
    shifts = {}
    for scenario in ('01', '04'):
        folder = args.dataset / scenario / 'attempt_001'
        manifest = json.loads((folder / 'manifest.json').read_text())
        raw = read_jsonl(folder / 'telemetry_raw.jsonl')
        shifts[scenario] = {}
        for shift in (-.2, -.1, -.05, .05, .1, .2):
            save_alignment(folder, frames(folder), raw, manifest['max_gap_s'], shift)
            report = evaluate(folder, shift_s=shift)
            shifts[scenario][str(shift)] = report['modes']['oracle_pixel_px4_pose']
            print(scenario, shift, shifts[scenario][str(shift)], flush=True)
    first = args.dataset / '01' / 'attempt_001'
    second = args.repeat / '01' / 'attempt_001'
    histories = []
    for folder in (first, second):
        start = float(frames(folder)[0]['capture_sim_s'])
        history = {}
        for row in read_jsonl(folder / 'ground_truth.jsonl'):
            for pose in row['poses']:
                entry = history.setdefault(pose['name'], {'position': [], 'quaternion': []})
                for key in entry:
                    entry[key].append((row['timestamp'] - start, pose[key]))
        histories.append(history)
    comparison = {}
    for name in histories[0].keys() & histories[1].keys():
        distances, angles = [], []
        for t in np.arange(300) / 10:
            positions = [interpolate(h[name]['position'], t, .2)[0] for h in histories]
            quaternions = [interpolate(h[name]['quaternion'], t, .2, True)[0] for h in histories]
            distances.append(float(np.linalg.norm(positions[0] - positions[1])))
            dot = abs(float(np.dot(quaternions[0], quaternions[1])))
            angles.append(float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))))
        comparison[name] = {'mean_position_difference_m': float(np.mean(distances)),
                            'max_position_difference_m': max(distances),
                            'max_attitude_difference_deg': max(angles)}
    def hashes(folder):
        return {str(p.relative_to(folder / 'assets')): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (folder / 'assets').rglob('*') if p.is_file()}
    report = {'telemetry_shift_sign': 'positive adds seconds to original telemetry timestamps',
              'shifts': shifts, 'repeat': comparison,
              'repeat_assets_identical': hashes(first) == hashes(second),
              'repeat_calibration_identical': (first / 'calibration.json').read_bytes() == (second / 'calibration.json').read_bytes(),
              'comparison_time_basis': 'relative to first captured frame in each run; original clocks preserved',
              'frame_counts': [len(frames(f)) for f in (first, second)]}
    write_json(args.dataset / 'experiment_summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
