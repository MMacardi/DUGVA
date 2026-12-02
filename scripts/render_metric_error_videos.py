"""Render saved evaluation residuals; never infer reference error between labels."""
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path('runs/framework_scientific_20261031')
OUT = ROOT / 'videos_with_errors'


def panel(frame, lines):
    canvas = np.zeros((frame.shape[0] + 140, frame.shape[1], 3), np.uint8)
    canvas[140:] = frame
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (10, 24 + i * 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48 if frame.shape[1] < 1000 else 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def writer(path, fps, width, height):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f'Cannot write {path}')
    return out


def render(folder, name, airlock=False):
    ground = folder / 'ground'
    evaluation = json.loads((folder / 'evaluation.json' if airlock else ground / 'evaluation_raw.json').read_text())
    samples = {s['frame_id']: s for s in evaluation['samples']}
    metric = evaluation['metrics']['ground_raw'] if airlock else evaluation['aggregate']['detector_pixel_px4_pose']
    n = metric['count'] if airlock else metric['valid_count']
    cap = cv2.VideoCapture(str(ground / 'annotated.mp4'))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot read {ground}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    output = OUT / f'{name}_errors.mp4'
    out = writer(output, fps, width, height + 140)
    montage_path = OUT / f'{name}_reference_frames.mp4'
    montage = writer(montage_path, 10, width, height + 140) if airlock else None
    rows = iter((ground / 'targets.jsonl').open())
    count = 0
    reference_count = 0
    last_reference = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        prediction = json.loads(next(rows))
        if prediction['frame_id'] != count:
            raise ValueError('Prediction/video order differs')
        sample = samples.get(count)
        lines = [f'{name} | frame {count} | video t={count / fps:.2f}s',
                 f'Whole-run raw geolocation RMSE: {metric["rmse_m"]:.2f} m | {n} reference matches']
        if airlock:
            if sample and sample.get('ground_raw_error_m') is not None:
                reference_count += 1
                last_reference = (count / fps, sample['ground_raw_error_m'])
                lines.append(f'REFERENCE FRAME: raw error = {sample["ground_raw_error_m"]:.2f} m | ID {sample["track_id"]}')
                for target in prediction['targets']:
                    if target['tracking_id'] == sample['track_id']:
                        b = target['bbox']
                        cv2.rectangle(frame, (int(b['x1']), int(b['y1'])),
                                      (int(b['x2']), int(b['y2'])), (0, 255, 255), 3)
            else:
                lines.append('Current error: unavailable (no reference label at this frame)')
            if last_reference:
                lines.append(f'Last REFERENCE t={last_reference[0]:.2f}s: {last_reference[1]:.2f} m (not current error)')
            else:
                lines.append('No reference frame seen yet')
            lines.append('Exploratory GPS residual; target identity, timing and camera pose are provisional')
        else:
            for target_name, target in (sample or {}).get('targets', {}).items():
                error = target.get('detector_pixel_px4_pose_error_m')
                lines.append(f'{target_name}: {error:.2f} m | ID {target["tracking_id"]}' if error is not None
                             else f'{target_name}: error unavailable (no unique detection match)')
            lines.append('Reference: Gazebo ground centre | detector bbox centre + PX4 pose')
        annotated = panel(frame, lines)
        out.write(annotated)
        if montage is not None and sample and sample.get('ground_raw_error_m') is not None:
            for _ in range(30):
                montage.write(annotated)
        count += 1
    cap.release()
    out.release()
    if montage is not None:
        montage.release()
    if count != expected:
        raise ValueError(f'Incomplete decode: {count}/{expected}')
    if airlock and reference_count != n:
        raise ValueError(f'Reference count differs: {reference_count}/{n}')
    result = {'file': str(output), 'frames': count, 'fps': fps,
              'rmse_m': metric['rmse_m'], 'reference_matches': n}
    if airlock:
        result['reference_montage'] = str(montage_path)
    print(json.dumps(result), flush=True)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    for sid in ('DJI_1002', 'DJI_1005'):
        manifest.append(render(ROOT / 'airlock' / sid, f'AirLock_{sid}', True))
    for label in ('legacy_101', 'legacy_202', 'px4_wmm_physical_101',
                  'px4_wmm_physical_202', 'timing_125hz_20261026'):
        manifest.append(render(ROOT / 'simulation' / label, f'Gazebo_{label}'))
    for item in manifest:
        checks = [(item['file'], item['frames'])]
        if 'reference_montage' in item:
            checks.append((item['reference_montage'], item['reference_matches'] * 30))
        for filename, expected in checks:
            cap = cv2.VideoCapture(filename)
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected:
                raise ValueError(f'Output frame count mismatch: {filename}')
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f'Output first frame cannot decode: {filename}')
            if 'reference_frames' in filename or 'physical_202' in filename:
                cv2.imwrite(str(OUT / (Path(filename).stem + '_preview.jpg')), frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, expected - 1)
            if not cap.read()[0]:
                raise ValueError(f'Output last frame cannot decode: {filename}')
            cap.release()
        item['verification'] = 'frame counts and first/last frame decoding passed'
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (OUT / 'README_RU.md').write_text(
        '# Видео с ошибками геолокации\n\n'
        'Это копии сохранённых annotated.mp4 с подписями из evaluation.json и evaluation_raw.json. '
        'Повторный инференс, подбор параметров и изменение результатов не выполнялись. '
        'RMSE в шапке рассчитана по всему прогону, это не текущая ошибка.\n\n'
        'AirLock: 11 и 6 контрольных кадров. Текущая ошибка указана только на контрольном кадре; '
        'между ними доступен явно подписанный результат последнего контрольного кадра. '
        'В reference_frames.mp4 каждый контрольный кадр удерживается 3 секунды. '
        'Жёлтая рамка выделяет сопоставленный объект. Остальные рамки не имеют GPS-эталона. '
        'Оценка предварительная: идентичность автомобиля, синхронизация и поза камеры не подтверждены эталоном.\n\n'
        'Gazebo: detector_pixel_px4_pose_error_m, без oracle-подмен. '
        'Ошибка показана только для однозначно сопоставленных детекций. '
        'Эталон — центр основания модели автомобиля; оценка использует центр рамки детектора.\n\n'
        'Нумерация кадров и темп видео сохранены. Звуковой дорожки в исходных обработанных видео нет.\n',
        encoding='utf-8')


if __name__ == '__main__':
    main()
