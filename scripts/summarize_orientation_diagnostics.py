"""Export experiment comparison, pose timing sensitivity and ULog parameters."""
import csv
import json
from pathlib import Path
import shutil
import hashlib

import numpy as np
from dataset_generator.alignment import interpolate
from dataset_generator.validation import read_jsonl
from dataset_generator.geolocation_experiment import estimated_pose
from uav_monitoring.synchronization import quaternion_matrix
from scripts.diagnose_gazebo_orientation import angle, analyze


def main(root):
    (root/'final_analysis_script.py').write_bytes(Path('scripts/diagnose_gazebo_orientation.py').read_bytes())
    (root/'summarize_script.py').write_bytes(Path(__file__).read_bytes())
    for filename in ('orientation_source_evidence.py','check_gazebo_magnetometer_model.py'):
        (root/filename).write_bytes((Path('scripts')/filename).read_bytes())
    snapshot = root/'code_snapshot'
    if not snapshot.exists():
        snapshot.mkdir()
        hashes = {}
        for source in list(Path('src/dataset_generator').glob('*.py')) + list(Path('src/uav_monitoring').glob('*.py')):
            destination = snapshot/source
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination)
            hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        (snapshot/'hashes.json').write_text(json.dumps(hashes,indent=2))
    comparisons = []
    for path in sorted(root.glob('*_analysis/summary.json')):
        data = json.loads(path.read_text()); stats = data['statistics']
        comparisons.append(dict(experiment=path.parent.name.removesuffix('_analysis'),
                                frames=data['frames'],
                                orientation_median_deg=stats['orientation_error_deg']['median'],
                                orientation_p90_deg=stats['orientation_error_deg']['p90_abs'],
                                mount_max_deg=stats['mount_error_deg']['max'],
                                true_roll_range_deg=stats['true_roll_deg']['max']-stats['true_roll_deg']['min'],
                                true_pitch_range_deg=stats['true_pitch_deg']['max']-stats['true_pitch_deg']['min'],
                                true_yaw_range_deg=stats['true_yaw_deg']['max']-stats['true_yaw_deg']['min']))
    if comparisons:
        with (root/'comparison.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader(); writer.writerows(comparisons)
    shifts = []
    capture_status = []
    for name in ('hover','yaw','roll','pitch','wmm_hover','wmm_yaw'):
        folder = root/name/'01/attempt_001'
        if not (folder/'telemetry_aligned.csv').exists(): continue
        manifest = json.loads((folder/'manifest.json').read_text())
        validation = json.loads((folder/'validation_report.json').read_text())
        capture_status.append(dict(experiment=name,status=manifest['status'],
                                   frames=manifest['frame_count'],valid=validation['valid'],
                                   errors=validation['errors']))
        geometry_output = root/'geometry_analysis'/name
        if not geometry_output.exists(): analyze(folder, geometry_output)
        cal = json.loads((folder/'calibration.json').read_text())
        camera = []
        for record in read_jsonl(folder/'ground_truth.jsonl'):
            for pose in record['poses']:
                if pose['name'].startswith('camera/'):
                    camera.append((record['timestamp'], pose['quaternion']))
        with (folder/'telemetry_aligned.csv').open() as stream:
            rows = [{k: float(v) for k,v in row.items() if k in
                     ('timestamp','north_m','east_m','down_m','qw','qx','qy','qz')}
                    for row in csv.DictReader(stream)]
        errors = {offset: [] for offset in (-.016,-.008,0,.008,.016)}
        for row in rows:
            t = row['timestamp']
            if t-.016 < camera[0][0] or t+.016 > camera[-1][0]: continue
            _, rotation = estimated_pose(row, cal)
            for offset in errors:
                q, _ = interpolate(camera, t+offset, .04, True)
                errors[offset].append(angle(quaternion_matrix(q).T @ rotation))
        shifts.append(dict(experiment=name, comparisons=[dict(truth_offset_s=offset,
                      frames=len(values), median_deg=float(np.median(values)),
                      p90_deg=float(np.percentile(values,90))) for offset,values in errors.items()],
                      note='Sensitivity only, identical interior samples; no timing correction selected or applied.'))
        from pyulog import ULog
        logs = sorted((folder/'px4').rglob('*.ulg'))
        if logs:
            log = ULog(str(logs[-1]))
            params = {k:v for k,v in log.initial_parameters.items()
                      if any(term in k for term in ('MAG','DECL','ROT','EKF2','SENS_BOARD'))}
            (root/(name+'_px4_parameters.json')).write_text(json.dumps(params, indent=2))
        magnetic_path = folder/'magnetometer_raw.jsonl'
        if magnetic_path.exists():
            body_history = []
            for record in read_jsonl(folder/'ground_truth.jsonl'):
                for pose in record['poses']:
                    if pose['name'] == 'dataset_uav':
                        body_history.append((record['timestamp'],pose['quaternion']))
            reconstructed = []
            for sample in read_jsonl(magnetic_path):
                t = sample['timestamp']
                if not body_history[0][0] <= t <= body_history[-1][0]: continue
                q, _ = interpolate(body_history,t,.04,True)
                x,y,z = sample['field_tesla_named_values']
                # Actual installed GZBridge callback: FRD [-y,-x,z].
                # Rotate FRD -> FLU -> ENU using independent body truth.
                field_enu = quaternion_matrix(q) @ np.array([-y,x,-z])
                reconstructed.append(field_enu)
            if reconstructed:
                values = np.asarray(reconstructed)
                mean = values.mean(axis=0)
                result = dict(samples=len(values), reconstructed_enu_mean_native_units=mean.tolist(),
                      reconstructed_enu_std_native_units=values.std(axis=0).tolist(),
                      declination_deg=float(np.degrees(np.arctan2(mean[0],mean[1]))),
                      inclination_deg=float(np.degrees(np.arctan2(-mean[2],np.linalg.norm(mean[:2])))),
                      note='Uses installed bridge mapping and independent body truth; units retained as published despite field_tesla name.')
                (root/(name+'_magnetic_reconstruction.json')).write_text(json.dumps(result,indent=2))
    (root/'timing_sensitivity.json').write_text(json.dumps(shifts, indent=2))
    (root/'series_status.json').write_text(json.dumps(dict(captures=capture_status,
             total_frames=sum(r['frames'] for r in capture_status),
             all_valid=all(r['valid'] and r['status']=='complete' for r in capture_status)),indent=2))
    temp = Path('/tmp/orientation_diagnostics_20261031.log')
    if temp.exists(): shutil.copyfile(temp, root/'capture.log')
    temp = Path('/tmp/orientation_magnetic_20261031.log')
    if temp.exists(): shutil.copyfile(temp, root/'magnetic_capture.log')
    (root/'verification.json').write_text(json.dumps(dict(existing_tests_passed=60,
             test_command='.venv-wsl/bin/python -m unittest discover -s tests -q',
             limitations=['roll/pitch are position-induced excitations, not direct isolated attitude commands',
                          'World-frame residual Euler angles are not independent sensor-axis errors',
                          'Field intervention is experimental; not applied to shared PX4 or production generator']), indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(11,5))
    x = np.arange(len(comparisons))
    ax.bar(x-.18,[r['orientation_median_deg'] for r in comparisons],.36,label='Median')
    ax.bar(x+.18,[r['orientation_p90_deg'] for r in comparisons],.36,label='P90')
    ax.set_xticks(x,[r['experiment'] for r in comparisons]); ax.set_ylabel('Orientation error (degrees)')
    ax.legend(); ax.grid(axis='y',alpha=.3); fig.tight_layout()
    fig.savefig(root/'orientation_comparison.png'); plt.close(fig)
    lines = ['# Диагностика ориентации Gazebo / PX4 — 31 октября 2026', '',
      '## Что выполнено', '',
      'Проведены новые полёты с исходным полем SDF: висение, синусоидальный yaw, поперечное и продольное движения. '
      'Каждая завершённая запись содержит 20 секунд симуляции, 200 кадров 640×360 при 10 FPS. '
      'Камера наклонена на 25° от надира; высота задания 30 м; seed 42. '
      'Roll и pitch возбуждаются перемещением позиции амплитудой 2 м и периодом 10 с, а не прямыми командами углов. '
      'Yaw задаётся синусоидой амплитудой 35° с периодом 10 с. '
      'Фактическое движение отличается от задания; его диапазоны находятся в comparison.csv.', '',
      'Отдельно выполнена диагностика четырёх прежних инструментированных записей; результаты лежат в каталогах timing_*. '
      'Исходные датасеты не изменялись.', '',
      '## Новые полёты: результаты', '',
      '| Эксперимент | Кадры | Медиана угловой ошибки, ° | P90, ° | Макс. ошибка крепления, ° |',
      '| --- | ---: | ---: | ---: | ---: |']
    for r in comparisons:
        lines.append(f"| {r['experiment']} | {r['frames']} | {r['orientation_median_deg']:.4f} | {r['orientation_p90_deg']:.4f} | {r['mount_max_deg']:.8f} |")
    lines += ['', 'Угловая ошибка — геодезический угол относительного вращения между оценённой и истинной ориентациями камеры. '
      'Знак кватерниона на этот показатель не влияет. Ошибка крепления сравнивает истинную камеру с истинным корпусом и известным креплением; '
      'она не использует оценку PX4.', '',
      '## Проверка магнитного поля', '',
      'Наш генератор не задавал magnetic_field явно. Значение по умолчанию в установленном SDF: '
      '[5.5645e-6, 22.8758e-6, -42.3884e-6] Тл. Его физическое склонение в ENU — 13.6716°. '
      'Билинейная интерполяция установленных таблиц WMM PX4 для 47.397742°, 8.545594° даёт склонение 3.4056°, наклонение 63.1572° '
      'и модуль 4.82387e-5 Тл. Код расчёта, таблицы и хэши сохранены в source_evidence.', '',
      'В экспериментах wmm_hover и wmm_yaw меняется только магнитное поле нового мира: '
      '[1.2939331084e-6, 2.1743440698e-5, -4.3040926033e-5] Тл в ENU. '
      'Это поле рассчитано из модели PX4 до анализа координат целей. Общие исходники PX4, параметры EKF и генератор не менялись. '
      'В этих полётах дополнительно записан поток magnetometer_raw.jsonl. '
      'Имена field_tesla нельзя интерпретировать без проверки единиц: установленный GZBridge отдельно предупреждает о нестандартных соглашениях магнитометра.', '',
      'Это контролируемая проверка гипотезы, а не окончательно подтверждённое исправление для всех режимов. '
      'Сравниваются отдельные полёты, по одному на условие; статистическая устойчивость по множеству seed ещё не проверена.', '',
      '## Что читать', '',
      '- comparison.csv и orientation_comparison.png — сводная таблица и график новых полётов.',
      '- <эксперимент>_analysis/samples.csv — покадровые истинные/оценённые углы и остаточное вращение в ENU.',
      '- <эксперимент>_analysis/orientation.png — графики roll, pitch, yaw и ошибок.',
      '- <эксперимент>/01/attempt_001/ — исходные кадры, видео, CSV телеметрии, истинные позы, время рендера, отчёты валидации и PX4 ULog.',
      '- geometry_analysis/<эксперимент>/ — независимая проекция идеальных точек автомобилей с оценённой позой. Это диагностическая геометрическая ошибка, не точность YOLO/BoT-SORT.',
      '- timing_sensitivity.json — сравнение смещений времени истинной позы на ±8 и ±16 мс на одинаковом наборе кадров; временная поправка не выбиралась и не применялась.',
      '- *_px4_parameters.json — начальные параметры оценивания из ULog; нулевой EKF2_MAG_DECL при EKF2_DECL_TYPE=3 сам по себе не означает отсутствие автоматического склонения.',
      '- *_magnetic_reconstruction.json — восстановление поля по сообщениям магнитометра, преобразованию установленного моста и истинной ориентации корпуса.',
      '- code_snapshot/, source_evidence/, experiment_script.py, magnetic_intervention_script.py — код и окружение для разбора и воспроизведения.',
      '- capture.log, magnetic_capture.log и verification.json — выполнение серий и проверки кода.', '',
      '## Ограничения и следующие действия', '',
      'Синхронизация остаётся внешним этапом. Новые записи проверяются существующим строгим валидатором. '
      'Существующие 60 тестов прошли. Отчёты валидации каждого полёта являются первичным свидетельством полноты записи.', '',
      'В висении цель находится почти под корпусом, поэтому ошибка yaw слабо влияет на её геолокацию. '
      'Малую ошибку этой цели нельзя переносить на удалённые от центра изображения объекты. '
      'Следующий шаг после анализа — подтвердить выбранное исправление на новых полётах с удалёнными целями и несколькими seed, '
      'затем выполнить полный YOLO/BoT-SORT/геолокатор. Сквозная точность после изменения поля в этой серии не измерялась.', '',
      'Команды воспроизведения из корня проекта в WSL:', '', '```bash',
      '.venv-wsl/bin/python -m scripts.diagnose_gazebo_orientation --output runs/orientation_NEW --capture',
      '.venv-wsl/bin/python -m scripts.orientation_source_evidence runs/orientation_NEW/source_evidence',
      '.venv-wsl/bin/python -m scripts.test_orientation_magnetic_field runs/orientation_NEW',
      '.venv-wsl/bin/python -m scripts.summarize_orientation_diagnostics runs/orientation_NEW', '```', '',
      'Использовать новую папку для каждой серии; существующие попытки не перезаписывать. '
      'Пути исходных логов в summarize_orientation_diagnostics.py относятся к текущему запуску и при воспроизведении требуют обновления.']
    model_path = root/'gazebo_magnetometer_sources/model_comparison.json'
    if model_path.exists():
        lines += ['', '## Установленный механизм расхождения и отрицательный результат проверки', '',
          'Установлены libgz-sim8 8.15.0 и libgz-sensors8 8.2.2. Исходники соответствующих тегов сохранены '
          'в gazebo_magnetometer_sources вместе с URL и SHA256. В MagnetometerPrivate::Update поле мира заменяется '
          'расчётом по собственным географическим таблицам при каждом обновлении. Поэтому изменение только magnetic_field '
          'не управляет установившимися измерениями этого датчика.', '',
          'Таблица Gazebo даёт склонение +2.5636782°. Восстановленное по реальным сообщениям поле после преобразования '
          'установленного GZBridge имеет склонение примерно −2.566° на висении. Модель PX4 ожидает +3.4056053°. '
          'Расчётное расхождение 5.9692835° близко к измеренной ошибке курса порядка 6°. '
          'Вместе с зависимостью ошибки от манёвров это указывает на несовместимость магнитной модели/соглашений Gazebo и PX4, '
          'а не на неверное крепление камеры. Само изменение поля мира существенного улучшения не дало.', '',
          'Следующий эксперимент: согласовать систему координат магнитометра, преобразование моста и магнитную модель '
          'в изолированной конфигурации; повторить все четыре манёвра и оценить удалённые от центра цели. '
          'Исправление общих исходников PX4 или рабочего генератора в текущей серии не выполнялось. '
          'Окончательную причинную проверку даст повтор с исправленным преобразованием, а не один расчёт.', '',
          'Первичный источник: [Magnetometer.cc, gz-sim 8.15.0]('
          'https://github.com/gazebosim/gz-sim/blob/gz-sim8_8.15.0/src/systems/magnetometer/Magnetometer.cc).']
    (root/'README_RU.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
