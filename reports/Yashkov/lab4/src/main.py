#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ЛР № 4 — Яшков П. А., вариант № 4
Обработка изображений в интеллектуальных системах
Тема: «Трекинг множественных объектов» (класс cat)

Полная воспроизводимая программа: подготовка видео, проверка детектора YOLO11s,
трекинг BoT-SORT и ByteTrack, создание шести конфигураций с изменёнными
параметрами, вычисление метрик, экспорт CSV, графиков и размеченных MP4.

Для Google Colab предварительно подключите Google Drive:
    from google.colab import drive
    drive.mount('/content/drive')

Затем загрузите main.py в Colab и выполните:
    !pip install -q ultralytics==8.4.218 opencv-python-headless pyyaml pandas matplotlib
    !python main.py

На обычном компьютере задайте расположение проекта/модели вручную:
    python main.py --root /путь/к/OIIS_LR4_Yashkov --model /путь/к/best.pt

Вход:
    OIIS_LR4_Yashkov/videos/cats_video.mp4
    OIIS_LR3_Yashkov/results/training/yolo11s_cats_v3/weights/best.pt

Выход:
    OIIS_LR4_Yashkov/configs/*.yaml
    OIIS_LR4_Yashkov/results/{cats_detection_check.png,
      tracking_comparison.csv, tracking_comparison.png,
      additional_experiments.csv, final_comparison.csv,
      final_parameter_comparison.png,
      botsort_result/cats_clip.mp4,
      bytetrack_result/cats_clip.mp4}
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


COLUMNS = [
    'tracker', 'frames', 'unique_ids', 'tracked_frames',
    'multi_object_frames', 'short_tracks_lt10',
    'median_track_frames', 'max_track_frames',
]
BASE_TRACKERS = [('BoT-SORT', 'botsort.yaml'), ('ByteTrack', 'bytetrack.yaml')]
VARIANTS = [
    ('buffer60', 'track_buffer', 60),
    ('high018', 'track_high_thresh', 0.18),
    ('new018', 'new_track_thresh', 0.18),
]


def arguments():
    p = argparse.ArgumentParser(description='ЛР №4 Яшков: YOLO11s, BoT-SORT и ByteTrack')
    p.add_argument('--root', type=Path, default=Path('/content/drive/MyDrive/OIIS_LR4_Yashkov'),
                   help='Папка четвёртой лабораторной на Google Drive или локальном диске')
    p.add_argument('--model', type=Path, default=Path('/content/drive/MyDrive/OIIS_LR3_Yashkov/results/training/yolo11s_cats_v3/weights/best.pt'),
                   help='Весовой файл best.pt из третьей лабораторной')
    p.add_argument('--video', type=Path, default=None,
                   help='Исходное видео (по умолчанию <root>/videos/cats_video.mp4)')
    p.add_argument('--workdir', type=Path, default=Path('/content/lr4_yashkov'),
                   help='Папка временной обработки; для Windows можно задать локальную папку')
    p.add_argument('--device', default='auto', help='auto / cpu / 0 (CUDA GPU)')
    p.add_argument('--only-plots', action='store_true',
                   help='Перестроить итоговые графики из уже сохранённых CSV без запуска YOLO')
    return p.parse_args()


def check_deps():
    try:
        import cv2
        import numpy as np
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import torch
        import yaml
        from ultralytics import YOLO
        import ultralytics
    except ImportError as exc:
        raise SystemExit(
            f'Не установлена библиотека: {exc}.\n'
            'Команда: pip install ultralytics==8.4.218 opencv-python-headless pyyaml pandas matplotlib'
        ) from exc
    return cv2, np, pd, plt, torch, yaml, YOLO, ultralytics


def prepare_video(source: Path, clip: Path, cv2):
    if not source.is_file():
        raise FileNotFoundError(f'Видеофайл отсутствует: {source}')
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('Требуется ffmpeg. В Google Colab он обычно уже установлен.')
    clip.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error', '-i', str(source),
        '-t', '12', '-vf', 'fps=10,scale=640:-2', '-an',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(clip)
    ]
    subprocess.run(cmd, check=True)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f'Подготовленное видео не открылось: {clip}')
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if frames <= 0:
        raise RuntimeError('В подготовленном видео нет кадров')
    print(f'ВИДЕО ПОДГОТОВЛЕНО: {clip} | кадров {frames} | FPS {fps:.2f}')
    return frames


def check_detector(model_path, clip, out_dir, cv2, plt, YOLO, device):
    print('\n=== ПРОВЕРКА ДЕТЕКТОРА YOLO11s ===')
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(clip))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sorted(set([0, total // 5, 2 * total // 5,
                          3 * total // 5, 4 * total // 5, total - 1]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    detected = 0
    for ax, idx in zip(axes.flat, indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            ax.axis('off')
            continue
        result = model.predict(frame, conf=0.20, imgsz=640,
                               device=device, verbose=False)[0]
        count = len(result.boxes) if result.boxes is not None else 0
        detected += count
        img = result.plot()
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f'Кадр {idx} | Котов: {count}')
        ax.axis('off')
        print(f'Кадр {idx}: {count} обнаружений')
    for ax in list(axes.flat)[len(indices):]:
        ax.axis('off')
    cap.release()
    fig.tight_layout()
    path = out_dir / 'cats_detection_check.png'
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Проверка детектора завершена. Всего обнаружений: {detected}. Рисунок: {path}')


def convert_video_to_mp4(run_dir: Path, cv_source_stem='cats_clip'):
    """Ultralytics может сохранить AVI; конвертируем в совместимый MP4."""
    mp4 = run_dir / f'{cv_source_stem}.mp4'
    avi = run_dir / f'{cv_source_stem}.avi'
    if avi.is_file():
        subprocess.run([
            'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(avi), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(mp4)
        ], check=True)
    if not mp4.is_file():
        candidates = sorted(run_dir.glob('*.mp4')) + sorted(run_dir.glob('*.avi'))
        if not candidates:
            raise RuntimeError(f'Трекер не записал видео в {run_dir}')
        src = candidates[0]
        if src.suffix.lower() == '.avi':
            subprocess.run(['ffmpeg', '-y', '-i', str(src), '-c:v', 'libx264',
                            '-pix_fmt', 'yuv420p', str(mp4)], check=True,
                           capture_output=True)
        else:
            mp4 = src
    print(f'Видеорезультат: {mp4}')
    return mp4


def evaluate_tracker(name, tracker_config, model_path, clip, out_dir, YOLO, np, device, save_video=False):
    """Один запуск YOLO.track, тот же способ подсчёта, что и в Colab-лабораторной."""
    print(f'\n=== ТРЕКИНГ: {name} ===')
    model = YOLO(str(model_path))  # отдельный трекер/состояние для каждого эксперимента
    lengths = Counter()
    frames = tracked = multiple = 0
    output_name = name.lower().replace('-', '') + '_result'
    if name == 'BoT-SORT':
        output_name = 'botsort_result'
    if name == 'ByteTrack':
        output_name = 'bytetrack_result'

    stream = model.track(
        source=str(clip), tracker=str(tracker_config),
        conf=0.20, imgsz=640, device=device, stream=True,
        save=save_video, project=str(out_dir), name=output_name,
        exist_ok=True, verbose=False
    )
    for result in stream:
        frames += 1
        ids = []
        if result.boxes is not None and result.boxes.id is not None:
            ids = result.boxes.id.int().cpu().tolist()
        if ids:
            tracked += 1
        if len(ids) >= 2:
            multiple += 1
        for track_id in set(ids):
            lengths[int(track_id)] += 1
        if frames % 30 == 0:
            print(f'  Обработано {frames} кадров')

    durations = list(lengths.values())
    summary = {
        'tracker': name,
        'frames': frames,
        'unique_ids': len(lengths),
        'tracked_frames': tracked,
        'multi_object_frames': multiple,
        'short_tracks_lt10': sum(x < 10 for x in durations),
        'median_track_frames': float(np.median(durations)) if durations else 0.0,
        'max_track_frames': max(durations, default=0),
    }
    print('Итоги:', summary)
    if save_video:
        convert_video_to_mp4(out_dir / output_name, clip.stem)
    return summary


def generate_configs(config_dir, ultralytics, yaml):
    default_dir = Path(ultralytics.__file__).resolve().parent / 'cfg' / 'trackers'
    output = []
    for tracker, filename in [('botsort', 'botsort.yaml'), ('bytetrack', 'bytetrack.yaml')]:
        source = default_dir / filename
        if not source.is_file():
            raise FileNotFoundError(f'Не найдена стандартная конфигурация: {source}')
        with source.open('r', encoding='utf-8') as fh:
            base = yaml.safe_load(fh)
        for suffix, key, value in VARIANTS:
            new_cfg = dict(base)
            new_cfg[key] = value
            name = f'{tracker}_{suffix}'
            target = config_dir / f'{name}.yaml'
            with target.open('w', encoding='utf-8') as fh:
                yaml.safe_dump(new_cfg, fh, sort_keys=False, allow_unicode=True)
            print(f'Создано: {name}, {key}={value}')
            output.append((name, target))
    return output


def make_plots(results_dir, pd, plt):
    """Графики строятся из сохранённых чисел, без подстановки придуманных значений."""
    base_file = results_dir / 'tracking_comparison.csv'
    extra_file = results_dir / 'additional_experiments.csv'
    if not base_file.is_file() or not extra_file.is_file():
        raise FileNotFoundError('Нет CSV со сравнением трекеров или дополнительных экспериментов')
    baseline = pd.read_csv(base_file)
    additional = pd.read_csv(extra_file)
    final = pd.concat([baseline, additional], ignore_index=True)
    final.to_csv(results_dir / 'final_comparison.csv', index=False)

    def annotate(ax):
        for bar in ax.patches:
            y = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, y, f'{y:g}',
                    ha='center', va='bottom', fontsize=9)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, title in zip(axes,
                              ['unique_ids', 'multi_object_frames'],
                              ['Количество уникальных ID', 'Кадры с двумя и более треками']):
        ax.bar(baseline['tracker'], baseline[col], color=['steelblue', 'darkorange'])
        ax.set_title(title)
        ax.set_ylabel('Количество')
        ax.grid(axis='y', alpha=.3)
        annotate(ax)
    fig.suptitle('ЛР № 4 — Яшков П. А. — Сравнение трекеров')
    fig.tight_layout()
    fig.savefig(results_dir / 'tracking_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)

    metrics = [
        ('unique_ids', 'Количество уникальных ID'),
        ('multi_object_frames', 'Кадры с 2+ треками'),
        ('median_track_frames', 'Медианная длина трека'),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(12, 14))
    for ax, (col, title) in zip(axes, metrics):
        ax.bar(final['tracker'], final[col])
        ax.set_title(title)
        ax.grid(axis='y', alpha=.3)
        ax.tick_params(axis='x', rotation=25)
        annotate(ax)
    fig.suptitle('ЛР № 4 — Яшков П. А. — Сравнение параметров')
    fig.tight_layout()
    fig.savefig(results_dir / 'final_parameter_comparison.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('\nИТОГОВАЯ ТАБЛИЦА:')
    print(final.to_string(index=False))
    print('Графики и таблица сохранены:', results_dir)
    return final


def verify_results(results_dir):
    expected = [
        'cats_detection_check.png',
        'tracking_comparison.csv',
        'tracking_comparison.png',
        'additional_experiments.csv',
        'final_comparison.csv',
        'final_parameter_comparison.png',
        'botsort_result/cats_clip.mp4',
        'bytetrack_result/cats_clip.mp4',
    ]
    print('\n=== ФИНАЛЬНАЯ ПРОВЕРКА ЛР №4 ===')
    missing = []
    for name in expected:
        path = results_dir / name
        ok = path.is_file() and path.stat().st_size > 0
        print(('OK    ' if ok else 'НЕТ   ') + name)
        if not ok:
            missing.append(name)
    print(f'Проверено {len(expected)}; отсутствует {len(missing)}')
    return missing


def main():
    args = arguments()
    cv2, np, pd, plt, torch, yaml, YOLO, ultralytics = check_deps()
    root = args.root.expanduser().resolve()
    source_video = (args.video or (root / 'videos' / 'cats_video.mp4')).expanduser().resolve()
    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        alt = root / 'models' / 'best.pt'
        if alt.is_file():
            model_path = alt
        elif not args.only_plots:
            raise FileNotFoundError(f'best.pt не найден: {model_path}. Укажите --model или поместите в {alt}')

    results = root / 'results'
    configs = root / 'configs'
    results.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)

    print('=' * 62)
    print('ЛАБОРАТОРНАЯ №4 — ЯШКОВ П. А. — ВАРИАНТ №4')
    print('Тема: Трекинг множественных объектов (коты)')
    print('Папка проекта:', root)
    print('Модель:', model_path)
    print('Устройство:', 'GPU: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    print('=' * 62)

    if args.only_plots:
        make_plots(results, pd, plt)
        return

    device = '0' if torch.cuda.is_available() else 'cpu'
    if args.device != 'auto':
        device = args.device

    workdir = args.workdir.expanduser().resolve()
    clip = workdir / 'cats_clip.mp4'
    prepare_video(source_video, clip, cv2)
    check_detector(model_path, clip, results, cv2, plt, YOLO, device)

    baseline = []
    for name, cfg in BASE_TRACKERS:
        baseline.append(evaluate_tracker(name, cfg, model_path, clip, results,
                                         YOLO, np, device, save_video=True))
    pd.DataFrame(baseline, columns=COLUMNS).to_csv(
        results / 'tracking_comparison.csv', index=False)

    variants = generate_configs(configs, ultralytics, yaml)
    additional = []
    for name, cfg_file in variants:
        row = evaluate_tracker(name, cfg_file, model_path, clip, results,
                               YOLO, np, device, save_video=False)
        additional.append(row)
        # Промежуточное сохранение: результаты не теряются при прерывании.
        pd.DataFrame(additional, columns=COLUMNS).to_csv(
            results / 'additional_experiments.csv', index=False)

    make_plots(results, pd, plt)
    missing = verify_results(results)
    if missing:
        raise RuntimeError(f'Результаты созданы не полностью: {missing}')
    print('\nЛР №4 завершена успешно. Все результаты находятся в папке results.')


if __name__ == '__main__':
    main()
