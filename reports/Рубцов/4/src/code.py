!nvidia-smi
!pip install -q -U ultralytics yt-dlp pandas
import ultralytics
print('ultralytics', ultralytics.__version__)

from google.colab import files
uploaded = files.upload()   
WEIGHTS = [k for k in uploaded if k.endswith('.pt')][0]
print('Веса:', WEIGHTS)
!yt-dlp --no-playlist --download-sections "*0:00-0:30" --force-keyframes-at-cuts -f "bv*[height<=720]+ba/b[height<=720]" -o "/content/video.%(ext)s" "https://youtu.be/LNwODJXcvt4"

import glob, os
vids = glob.glob('/content/video.*')
VIDEO = vids[0] if vids else 'https://ultralytics.com/assets/solutions_ci_demo.mp4'
print('Видео:', VIDEO)

import cv2
cap = cv2.VideoCapture(VIDEO)
TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
print('Кадров:', TOTAL_FRAMES)
import os, ultralytics
CFG_DIR = os.path.join(os.path.dirname(ultralytics.__file__), 'cfg', 'trackers')
OUT_DIR = 'src/tracking_results'
os.makedirs(OUT_DIR, exist_ok=True)
print(os.listdir(CFG_DIR))
print(open(os.path.join(CFG_DIR, 'bytetrack.yaml')).read())
print(open(os.path.join(CFG_DIR, 'botsort.yaml')).read())
import time, cv2, numpy as np, pandas as pd
from collections import defaultdict
from ultralytics import YOLO

all_rows = []

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / area if area else 0.0

def track_once(label, tracker_cfg, conf=0.20, imgsz=640):
    model = YOLO(WEIGHTS)
    t0 = time.time()
    frames = frames_det = switches = flicker = 0
    id_frames, last_cls = defaultdict(int), {}
    prev_boxes, prev_ids, prev_cls = [], [], []
    save_idx = {0, max(0, TOTAL_FRAMES // 2), max(0, TOTAL_FRAMES - 1)}

    for fi, res in enumerate(model.track(
            source=VIDEO, tracker=tracker_cfg, stream=True,
            imgsz=imgsz, conf=conf, iou=0.5, persist=True,
            save=True, project=OUT_DIR, name=label)):
        frames += 1
        boxes = res.boxes
        if boxes is None or boxes.id is None:
            frames_det += 0
            prev_boxes, prev_ids, prev_cls = [], [], []
            continue

        frames_det += 1
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        cls = boxes.cls.int().cpu().tolist()
        for tid in ids:
            id_frames[tid] += 1

        used = set()
        cur_ids = [None] * len(ids)
        for j, b in enumerate(xyxy):
            best_i, best_v = -1, 0.3
            for k, pb in enumerate(prev_boxes):
                if k in used:
                    continue
                v = iou(b, pb)
                if v > best_v:
                    best_i, best_v = k, v
            if best_i >= 0:
                used.add(best_i)
                cur_ids[j] = prev_ids[best_i]
                if prev_ids[best_i] != ids[j]:
                    switches += 1
                if prev_cls[best_i] != cls[j]:
                    flicker += 1
        for tid, c in zip(ids, cls):
            if tid in last_cls and last_cls[tid] != c:
                flicker += 1
            last_cls[tid] = c
        prev_boxes, prev_ids, prev_cls = xyxy.tolist(), ids, cls

        if fi in save_idx:
            cv2.imwrite(f'{OUT_DIR}/{label}_frame{fi}.jpg', res.plot())

    dt = time.time() - t0
    longest = max(id_frames.values()) if id_frames else 0
    row = {
        'experiment': label,
        'config': tracker_cfg,
        'conf': conf,
        'frames': frames,
        'FPS': round(frames / max(dt, 1e-6), 1),
        'unique_ID': len(id_frames),
        'ID_switches': switches,
        'class_flicker': flicker,
        'longest_track': f'{longest}/{frames}',
        'frames_with_det_%': round(100 * frames_det / max(frames, 1), 1),
    }
    all_rows.append(row)
    print(row)
    return row
exp1 = [
    track_once('01_bytetrack', 'bytetrack.yaml', conf=0.20),
    track_once('02_botsort', 'botsort.yaml', conf=0.20),
]
display(pd.DataFrame(exp1))
import yaml, shutil

def make_cfg(name, base, changes):
    path = f'/content/{name}.yaml'
    shutil.copy(os.path.join(CFG_DIR, base), path)
    cfg = yaml.safe_load(open(path))
    for k, v in changes.items():
        if k in cfg:
            cfg[k] = v
    yaml.safe_dump(cfg, open(path, 'w'), sort_keys=False)
    return path

grids = {
    'track_high_thresh': (0.2, 0.3, 0.5),
    'track_buffer':      (15, 30, 45),
    'match_thresh':      (0.5, 0.8, 0.95),
    'new_track_thresh':  (0.2, 0.3, 0.5),
}

grid_tables = {}
for param, values in grids.items():
    rows = []
    for v in values:
        cfg = make_cfg(f'grid_{param}_{v}', 'bytetrack.yaml', {param: v})
        rows.append(track_once(f'grid_{param}_{v}', cfg, conf=0.20))
    grid_tables[param] = pd.DataFrame(rows)
    print(f'--- {param} ---')
    display(grid_tables[param])
rows = []
for gmc in ['none', 'sparseOptFlow']:
    cfg = make_cfg(f'grid_gmc_{gmc}', 'botsort.yaml', {'gmc_method': gmc})
    rows.append(track_once(f'grid_gmc_{gmc}', cfg, conf=0.20))
for reid in [False, True]:
    cfg = make_cfg(f'grid_reid_{reid}', 'botsort.yaml', {'with_reid': reid})
    rows.append(track_once(f'grid_reid_{reid}', cfg, conf=0.20))
grid_tables['botsort'] = pd.DataFrame(rows)
display(grid_tables['botsort'])
rows = []
for c in [0.1, 0.15, 0.25, 0.4]:
    rows.append(track_once(f'conf_{c}', 'bytetrack.yaml', conf=c))
grid_tables['conf'] = pd.DataFrame(rows)
display(grid_tables['conf'])
summary = pd.DataFrame(all_rows)
summary.to_csv(f'{OUT_DIR}/all_results.csv', index=False)
for name, t in grid_tables.items():
    t.to_csv(f'{OUT_DIR}/grid_{name}.csv', index=False)
print('CSV сохранены в', OUT_DIR)
display(summary)
from IPython.display import Image as IPImage, Video, display

for jpg in sorted(glob.glob(f'{OUT_DIR}/*_frame*.jpg')):
    print(jpg)
    display(IPImage(filename=jpg))

for label in ['01_bytetrack', '02_botsort']:
    vids_out = glob.glob(f'{OUT_DIR}/{label}/*.mp4')
    if vids_out:
        print(vids_out[0])
        display(Video(vids_out[0], embed=True, width=640))
