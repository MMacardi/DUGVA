"""Run a local aerial detector on saved Gazebo frames and VisDrone validation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from detection_lab.core import frames, match, run


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def vehicle_recall(predictions, labels, names):
    """Class-aware recall only; no claim of official benchmark AP/precision."""
    categories = {'car': 4, 'truck': 6, 'bus': 9}
    counts = {name: {'matched': 0, 'ground_truth': 0} for name in categories}
    for row in predictions:
        annotations = []
        for line in (labels / Path(row['frame']).with_suffix('.txt')).read_text().splitlines():
            values = [float(x) for x in line.strip().rstrip(',').split(',')]
            x, y, w, h, valid, category = values[:6]
            if valid == 1 and w > 0 and h > 0:
                annotations.append({'bbox': [x, y, x+w, y+h], 'class_id': int(category)})
        for name, category in categories.items():
            truth = [obj for obj in annotations if obj['class_id'] == category]
            selected = [dict(pred, class_id=category) for pred in row['detections']
                        if names[pred['class_id']] == name]
            counts[name]['matched'] += len(match(selected, truth, .5))
            counts[name]['ground_truth'] += len(truth)
    for item in counts.values():
        item['recall'] = item['matched'] / item['ground_truth'] if item['ground_truth'] else None
    return counts


def save_video(source, rows, output, names):
    writer = None
    try:
        for (key, image), row in zip(frames(source), rows, strict=True):
            assert key == row['frame']
            if writer is None:
                h, w = image.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
                if not writer.isOpened():
                    raise RuntimeError('Cannot create annotated video')
            for pred in row['detections']:
                x1, y1, x2, y2 = map(int, pred['bbox'])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{names[pred['class_id']]} {pred['score']:.2f}"
                cv2.putText(image, label, (x1, max(15, y1)), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 255, 0), 1)
            writer.write(image)
    finally:
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--image-size', type=int, default=640)
    parser.add_argument('--baseline-visdrone', type=Path)
    args = parser.parse_args()
    root = args.output or Path('runs/detection_lab') / ('aerial_yolo11n_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if root.exists():
        raise FileExistsError(root)
    torch.set_num_threads(2)
    model = YOLO(str(args.weights))
    names = {int(k): v for k, v in model.names.items()}
    classes = [k for k, name in names.items() if name in ('car', 'truck', 'bus')]
    if len(classes) != 3:
        raise ValueError(f'Expected car, truck and bus classes; found {names}')
    root.mkdir(parents=True)
    print('OUTPUT=' + str(root), flush=True)
    print('CLASS_MAP=' + json.dumps(names), flush=True)
    config = dict(weights=str(args.weights.resolve()), classes=classes, confidence=.3,
                  image_size=args.image_size, device='cpu', preview_every=1, sequence=False)

    class Adapter:
        def predict(self, image):
            result = model.predict(image, conf=.3, imgsz=args.image_size, device='cpu', verbose=False)[0]
            return [{'bbox': box.xyxy[0].cpu().tolist(), 'score': float(box.conf[0]),
                     'class_id': int(box.cls[0])} for box in result.boxes]

    detector = Adapter()
    summaries = {}
    for scenario in ('01', '02', '03', '04', '05', '06', 'visdrone'):
        source = (Path('datasets/VisDrone2019-DET-val/images') if scenario == 'visdrone' else
                  Path('datasets/uav_final_20261018') / scenario / 'attempt_001/frames')
        folder = root / scenario
        cfg = dict(config, source=str(source), sequence=scenario != 'visdrone',
                   preview_every=1 if scenario == 'visdrone' else 30)
        report = run(cfg, folder, detector)
        rows = read_rows(folder / 'predictions.jsonl')
        report['class_names'] = names
        report['detections_by_class'] = dict(Counter(names[p['class_id']] for row in rows for p in row['detections']))
        report['frames_with_car'] = sum(any(names[p['class_id']] == 'car' for p in row['detections']) for row in rows)
        report['total_predictions'] = sum(len(row['detections']) for row in rows)
        if scenario != 'visdrone':
            save_video(source, rows, folder / 'annotated.mp4', names)
        else:
            labels = Path('datasets/VisDrone2019-DET-val/annotations')
            report['labelled_recall_at_iou_0_5'] = vehicle_recall(rows, labels, names)
            report['recall_protocol'] = ('confidence .30, greedy class-aware one-to-one IoU >= .50; '
                'only GT score=1; no additional occlusion/truncation filtering. Recall only, '
                'not official VisDrone AP or precision; ignored-region false positives are not scored.')
            if args.baseline_visdrone:
                baseline_report = json.loads((args.baseline_visdrone / 'report.json').read_text())
                if baseline_report['decoded_dataset_sha256'] != report['decoded_dataset_sha256']:
                    raise ValueError('Baseline dataset hash differs')
                baseline_rows = read_rows(args.baseline_visdrone / 'predictions.jsonl')
                report['baseline_labelled_recall_at_iou_0_5'] = vehicle_recall(baseline_rows, labels, {2:'car', 5:'bus', 7:'truck'})
                report['baseline_frames_with_detections'] = baseline_report['frames_with_detections']
                report['baseline_source'] = str(args.baseline_visdrone)
        (folder / 'report.json').write_text(json.dumps(report, indent=2))
        summaries[scenario] = report
        (root / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(f"{scenario}: vehicles in {report['frames_with_detections']}/{report['frames']}; cars in {report['frames_with_car']}; predictions {report['total_predictions']}", flush=True)
    text = ['# VisDrone-trained YOLO11n experiment', '',
            f'Local checkpoint: `{args.weights}`. Input size {args.image_size}, confidence 0.30, CPU.',
            'Classes selected by checkpoint names: car, truck, bus (van excluded for comparability).',
            'Saved source PNGs represent the generated recordings; annotated MP4s use their nominal 10 Hz.', '',
            '| Dataset | Frames | Frames with vehicle predictions | Frames with car predictions | Predictions |',
            '| --- | ---: | ---: | ---: | ---: |']
    for name, report in summaries.items():
        text.append(f"| [{name}]({name}/report.json) | {report['frames']} | {report['frames_with_detections']} | {report['frames_with_car']} | {report['total_predictions']} |")
    text += ['', 'Prediction counts do not measure precision or tracking identity retention.',
             'Each generated scenario has annotated.mp4 and preview images; VisDrone has a preview for every image.', '',
             '## VisDrone labelled recall', '', '| Model | Car | Truck | Bus |', '| --- | ---: | ---: | ---: |']
    report = summaries['visdrone']
    for name, key in [('Aerial YOLO11n', 'labelled_recall_at_iou_0_5'), ('Original YOLO11n', 'baseline_labelled_recall_at_iou_0_5')]:
        if key in report:
            text.append('| '+name+' | '+' | '.join(f"{report[key][c]['recall']:.2%}" for c in ('car','truck','bus'))+' |')
    text += ['', report['recall_protocol'], '',
             'Weights source: https://huggingface.co/dronefreak/visdrone-yolo11n',
             'Annotation format: https://github.com/VisDrone/VisDrone2018-DET-toolkit']
    (root / 'README.md').write_text('\n'.join(text))
    print('COMPLETE=' + str(root), flush=True)


if __name__ == '__main__':
    main()
