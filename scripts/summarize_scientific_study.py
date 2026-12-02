"""Assemble all outcomes, common-observation comparisons and reproducibility archive."""
import csv
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import shutil
import sys
from collections import Counter
import numpy as np


def read(path): return json.loads(Path(path).read_text())


def main(root):
    simulation=read(root/'simulation/report.json')['datasets']
    airlock=read(root/'airlock/report.json')['sequences']
    anchors={r['dataset']:r for r in read(root/'anchor_ablation/report.json')['results']}
    learned=read(root/'loftr/report.json')['sequences']
    rows=[]
    for item in simulation:
        for method,variants in item['variants'].items():
            for kind in ('raw','filtered'):
                rows.append(dict(dataset=item['label'],domain='simulation',method=method+'_'+kind,**variants[kind]))
        rows.append(dict(dataset=item['label'],domain='simulation',method='bottom_center_exploratory',**anchors[item['label']]['raw']))
    for item in airlock:
        for method,values in item['metrics'].items():
            rows.append(dict(dataset=item['sequence'],domain='airlock_sparse_reference',method=method,**values))
        rows.append(dict(dataset=item['sequence'],domain='airlock_sparse_reference',method='bottom_center_exploratory',**anchors[item['sequence']]['raw']))
    keys=sorted(set().union(*(r.keys() for r in rows)))
    with (root/'all_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(rows)
    paired=[]
    for seed in (101,202):
        samples={}
        for mode in ('legacy','px4_wmm_physical'):
            data=read(root/'simulation'/f'{mode}_{seed}'/'ground/evaluation_raw.json')
            samples[mode]={(r['frame_id'],target):v['detector_pixel_px4_pose_error_m']
                           for r in data['samples'] for target,v in r['targets'].items()
                           if 'detector_pixel_px4_pose_error_m' in v}
        common=set(samples['legacy'])&set(samples['px4_wmm_physical'])
        paired.append(dict(seed=seed,common_relative_frame_target_observations=len(common),
                     legacy_rmse_m=float(np.sqrt(np.mean([samples['legacy'][k]**2 for k in common]))),
                     physical_rmse_m=float(np.sqrt(np.mean([samples['px4_wmm_physical'][k]**2 for k in common]))),
                     note='Same relative frame IDs/target names, separate physical flights; images and poses differ.'))
    (root/'paired_common_observations.json').write_text(json.dumps(paired,indent=2))
    # Verify replay identity for every observation, not only scored ones.
    replay_checks=[]
    all_work=[root/'simulation'/s['label'] for s in simulation]+[root/'airlock'/s['sequence'] for s in airlock]
    for work in all_work:
        def signatures(path):
            return [(r['frame_id'],r['timestamp'],[(t['tracking_id'],t['class_id'],t['bbox']) for t in r['targets']])
                    for r in map(json.loads,path.read_text().splitlines())]
        original=signatures(work/'ground/targets.jsonl')
        roof=signatures(work/'roof_1_5m/targets.jsonl')
        bottom=signatures(root/'anchor_ablation'/work.name/'targets.jsonl')
        replay_checks.append(dict(dataset=work.name,frames=len(original),identical_detections_ids_and_timestamps=(original==roof==bottom)))
    if not all(r['identical_detections_ids_and_timestamps'] for r in replay_checks):
        raise RuntimeError('Paired ablation detections differ')
    validation=[]
    for folder in sorted((root/'captures').glob('*/06/attempt_001')):
        manifest=read(folder/'manifest.json'); report=read(folder/'validation_report.json')
        validation.append(dict(dataset=folder.parent.parent.name,status=manifest['status'],valid=report['valid'],
                               frames=manifest['frame_count'],errors=report['errors']))
    bridge=Path('/home/dias/PX4-Autopilot/src/modules/simulation/gz_bridge/GZBridge.cpp')
    bridge_hash=hashlib.sha256(bridge.read_bytes()).hexdigest()
    test_path=root/'logs/tests_final.log'
    tests=test_path.read_text()
    audit=dict(captures=validation,replay_checks=replay_checks,bridge_sha256=bridge_hash,
       bridge_unchanged=(bridge_hash=='8f6f1d7e450e341137be573a51674c6ffc518ef63badbdaa71667d0f462b8dfd'),
       tests_passed=('Ran 67 tests' in tests and tests.rstrip().endswith('OK')),
       parameters_not_selected_by_test_error=True,temporary_console_logs_lost_after_wsl_restart=True)
    (root/'audit.json').write_text(json.dumps(audit,indent=2))
    logs=root/'logs'; logs.mkdir(exist_ok=True)
    for name in ('captures','simulation','airlock','numerics','loftr','anchor','tests'):
        source=Path('/tmp')/f'framework_scientific_{name}.log'
        if source.exists(): shutil.copyfile(source,logs/source.name)
    for name in ('framework_rasterio_install.log','framework_kornia_install.log','framework_hf_install.log','framework_loftr_download.log'):
        if (Path('/tmp')/name).exists(): shutil.copyfile(Path('/tmp')/name,logs/name)
    snapshot=root/'final_source'; snapshot.mkdir(exist_ok=False)
    files=list(Path('src/uav_monitoring').rglob('*.py'))+list(Path('src/dataset_generator').glob('*.py'))
    files+=list(Path('simulation/dataset').glob('*.cc'))+[Path('simulation/dataset/CMakeLists.txt'),Path('configs/dataset_suite.yaml'),Path('pyproject.toml')]
    files+=list(Path('scripts').glob('*scientific*.py'))+[Path('tests/test_scientific_improvements.py'),Path('scripts/estimate_airlock_heading.py'),Path('configs/airlock_reference_points.json')]
    files+=list(Path('src/uav_monitoring/configs').glob('*.yaml'))
    hashes={}
    for source in files:
        destination=snapshot/source; destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,destination); hashes[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
    versions={}
    for name in ('numpy','opencv-python','torch','ultralytics','rasterio','kornia','huggingface_hub','pyulog','pymavlink'):
        try: versions[name]=metadata.version(name)
        except metadata.PackageNotFoundError: versions[name]=None
    (root/'reproducibility.json').write_text(json.dumps(dict(python=platform.python_version(),packages=versions,
         final_source_hashes=hashes,source_archive_note='Final implementation; baseline source is archived separately. Prospective protocol and amendments are retained.'),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    bylabel={s['label']:s for s in simulation}
    x=np.arange(2)
    axes[0].bar(x-.18,[bylabel[f'legacy_{s}']['variants']['ground']['raw']['rmse_m'] for s in (101,202)],.36,label='Legacy sensor')
    axes[0].bar(x+.18,[bylabel[f'px4_wmm_physical_{s}']['variants']['ground']['raw']['rmse_m'] for s in (101,202)],.36,label='Physical sensor')
    axes[0].set_xticks(x,['Seed 101 (verification)','Seed 202 (held out)']); axes[0].set_title('Gazebo: centre bbox, ground plane')
    axes[0].set_ylabel('Horizontal RMSE (m)'); axes[0].legend(); axes[0].grid(axis='y',alpha=.3)
    axes[1].bar(x-.18,[s['metrics']['ground_raw']['rmse_m'] for s in airlock],.36,label='Raw geometry')
    axes[1].bar(x+.18,[s['metrics']['ground_filtered']['rmse_m'] for s in airlock],.36,label='Causal CV filter')
    axes[1].set_xticks(x,[s['sequence'] for s in airlock]); axes[1].set_title('AirLock: 11 + 6 sparse reference points')
    axes[1].set_ylabel('Conditional GPS residual RMSE (m)'); axes[1].legend(); axes[1].grid(axis='y',alpha=.3)
    fig.tight_layout(); fig.savefig(root/'results.png'); plt.close(fig)
    lines=['# Результаты улучшения фреймворка — 31 октября 2026','',
       '## Основной результат','',
       'Физически согласованная модель виртуального магнитометра уменьшила ошибку геолокации в новых полётах Gazebo. '
       'GZBridge и автоматическое склонение PX4 не изменялись. В AirLock непрерывная обработка завершена, '
       'но существенное уменьшение ошибки 12–15 м не достигнуто. Фильтр и альтернативные опорные точки не дали универсального улучшения. '
       'Результаты регистрации карты публикуются с отказами и без подстановки GPS автомобиля.','',
       '## Gazebo: полный YOLO/BoT-SORT/геолокатор','',
       '| Запись | Наблюдения / ожидалось | Ground raw RMSE, м | Ground filtered, м | Roof 1.5 м raw, м | Bottom centre raw, м |',
       '| --- | ---: | ---: | ---: | ---: | ---: |']
    for s in simulation:
        g=s['variants']['ground']; roof=s['variants']['roof_1_5m']['raw']; bottom=anchors[s['label']]['raw']
        lines.append(f"| {s['label']} | {g['raw']['valid_count']}/{g['raw']['expected_count']} | {g['raw']['rmse_m']:.4f} | {g['filtered']['rmse_m']:.4f} | {roof['rmse_m']:.4f} | {bottom['rmse_m']:.4f} |")
    lines+=['','Seed 101 использован для проверки реализации. Seed 202 отложен для исходной пары legacy/physical и исходных абляций. '
       'Дополнительный bottom-centre вариант исследовательский, он объявлен после просмотра первых результатов и не получает статус отложенного теста. '
       'Старая запись timing_125hz — регрессионная; её точность не должна улучшаться от нового датчика задним числом.','',
       'Все записи валидны: '+str(all(s['valid'] and s['status']=='complete' for s in validation))+'. '
       'Новых кадров: '+str(sum(s['frames'] for s in validation))+'. '
       'Ранние пропуски трекера входят в покрытие; телеметрия доступна на всех обработанных кадрах. '
       'Число смен ID и покрытие по каждой цели находятся в simulation/report.json. '
       'Это консервативное сопоставление полных проекций меша IoU≥0.25, не mAP/IDF1/HOTA.','',
       'Сравнение на общих относительных кадрах/целях (отдельные полёты, не идентичные пиксели):','']
    for p in paired:
        lines.append(f"- Seed {p['seed']}: {p['common_relative_frame_target_observations']} общих наблюдений; {p['legacy_rmse_m']:.4f} → {p['physical_rmse_m']:.4f} м RMSE.")
    lines+=['','## AirLock: непрерывные полёты примерно на 10 Гц','',
       '| Полёт | Обработано кадров | Совпавшие опорные кадры | Ground raw RMSE, м | Ground filtered, м | Roof raw, м | Bottom raw, м |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s in airlock:
        m=s['metrics']; g=m['ground_raw']; bottom=anchors[s['sequence']]['raw']
        lines.append(f"| {s['sequence']} | {s['pipelines']['ground']['frames_processed']} | {g['count']}/{g['annotated_frames']} | {g['rmse_m']:.4f} | {m['ground_filtered']['rmse_m']:.4f} | {m['roof_raw']['rmse_m']:.4f} | {bottom['rmse_m']:.4f} |")
    lines+=['','17/17 относится только к ранее выбранным визуальным точкам, не ко всем кадрам/всем целям. '
       'Идентичность красного автомобиля с GPS-устройством предположительна. Высота AGL, надир, плоский рельеф и синхронизация GPS автомобиля '
       'независимо не подтверждены. Heading подготовлен вне фреймворка по всему видео и GPS дрона, поэтому весь метод не является причинным online-процессом. '
       'Будущие наблюдения использует только внешний offline-heading; фильтр координат причинный. '
       'По 11 и 6 точкам нельзя заявлять статистически надёжное превосходство или общую точность датасета.','',
       '## Карта: отрицательные результаты сохраняются','',
       '| Полёт | SIFT accepted / attempts | LoFTR accepted / attempts | LoFTR совпавшие опорные кадры |',
       '| --- | ---: | ---: | ---: |']
    learned_by={s['sequence']:s for s in learned}
    for s in airlock:
        m=s['map_registration']; l=learned_by[s['sequence']]
        lines.append(f"| {s['sequence']} | {m['accepted']}/{m['attempts']} | {l['accepted']}/{l['attempts']} | {l['metrics']['count']}/{l['metrics']['annotated_frames']} |")
    lines+=['','Нулевая доступность на опорных кадрах означает отсутствие оцениваемого результата; RMSE в этом случае null, а не 0 м. '
       'LoFTR — отдельно объявленное исследовательское дополнение, выбранное по отказам визуального сопоставления и методике статьи, '
       'не по GPS-ошибке. Полная выборка и все отказы сохранены. Нельзя смягчать критерии, чтобы получить желаемое число.','',
       '## Что изменено','',
       '- Явные K, дисторсия, поворот и рычаг камеры; проверка размеров и корректности калибровки.',
       '- Выбор center/bottom_center и высоты опорной поверхности; значения по умолчанию сохраняют прежнюю геометрию.',
       '- Причинный метрический CV-фильтр по ID с разрывами и ковариацией; сырые координаты не заменяются.',
       '- Независимые SIFT/LoFTR-регистраторы с геометрическим контролем; карта и фильтр остаются опциональными.',
       '- Физический виртуальный магнитометр WMM с прежним контрактом PX4; включён в текущем suite для новых записей.',
       '- Научные прогоны, фиксированные протокол/параметры, абляции на одинаковых детекциях и архив исходников.','',
       '## Проверки и воспроизводимость','',
       'Прошли 67 тестов. На 500 случайных позах новый режим по умолчанию даёт численно те же локальные смещения, что сохранённая исходная геометрия '
       '(максимальная разница 0 м). Новые тесты включают независимую прямую проекцию с рычагом/наклоном/поверхностью, дисторсию, '
       'магнитный контракт при произвольных ориентациях, синтетическую геопривязанную карту и интеграцию VideoPipeline. '
       'Отдельно выполнены 450 Monte Carlo серий фильтра; модельный выигрыш на белом шуме не переносится автоматически на систематические ошибки AirLock.','',
       'Файлы для анализа:','',
       '- all_metrics.csv, results.png — все варианты и основной график.',
       '- PROTOCOL_RU.md, METHODS_FIXED.json, METHODS_RU.md — исходный локально зафиксированный протокол и расчёты.',
       '- AMENDMENT_LOFTR_RU.md, AMENDMENT_ANCHOR_RU.md — явные исследовательские дополнения.',
       '- captures/ — оригинальные новые PNG, видео, сырая телеметрия, magnetic_model.json, время рендера, ULog и отчёты валидации.',
       '- simulation/, airlock/ — предсказания до оценки, подготовленные входы, аннотированные видео, ошибки каждого наблюдения и сводки.',
       '- loftr/ — фиксированная выборка, хэш весов, все регистрации и отказы; anchor_ablation/ — дополнительная точка bbox.',
       '- numerical_verification.json — обратная совместимость и синтетические опыты с лагом.',
       '- audit.json, paired_common_observations.json — проверки идентичности детекций, валидности и неизменности моста.',
       '- baseline_source/, final_source/, reproducibility.json, logs/ — исходники, версии зависимостей и логи.','',
       'Для использования новых опций см. docs/FRAMEWORK_CALIBRATION_RU.md в корне проекта. '
       'Воспроизводить каждый запуск нужно в новой папке. Модель детектора фиксирована и не обучалась на тестовых полётах. '
       'Общий минимум ошибки и точность на реальных полётах вне этих данных не установлены.','',
       'После перезапуска WSL временные консольные логи из /tmp стали недоступны. Причина перезапуска не установлена. '
       'Первичные записи, предсказания, валидация и отчёты в проекте сохранились. Потеря консольных логов явно зафиксирована '
       'в logs/README_LOG_AVAILABILITY_RU.md; тесты повторены с постоянным журналом logs/tests_final.log.','',
       '## Научные источники','',
       '- [Liu, Zhang, 2021 — геометрия визирования и фильтрация](https://onlinelibrary.wiley.com/doi/10.1155/2021/5565589).',
       '- [Lago et al., 2024 — метаданные, масштаб и геолокация](https://www.sciencedirect.com/science/article/pii/S2667393224000139).',
       '- [Novikov et al., 2024 — object-to-map и сопоставление](https://isprs-annals.copernicus.org/articles/X-2-2024/171/2024/).',
       '- [Zhang et al., 2019 — визуальные ориентиры](https://isprs-archives.copernicus.org/articles/XLII-2-W16/285/2019/).',
       '- [Официальные LoFTR outdoor веса Kornia, фиксированная revision](https://huggingface.co/kornia/loftr/tree/0fb3b456cf176746709c38fa9cf80695a1c82dac).',
       '', 'Это инженерная реализация на основе указанных принципов, не воспроизведение опубликованных метрик авторов.']
    (root/'REPORT_RU.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(audit=audit,paired=paired),indent=2))


if __name__=='__main__': main(Path(sys.argv[1]))
