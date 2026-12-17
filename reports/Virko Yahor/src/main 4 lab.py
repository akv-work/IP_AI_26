import cv2
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import os

VIDEO_PATH = r'C:\Users\user\PycharmProjects\OIIS4\example.mp4'
MODEL_NAME = r'C:\Users\user\PycharmProjects\OIIS3\yolo11n.pt'

os.makedirs('results', exist_ok=True)


def track_video(video_path, model_name, tracker_config, output_name):
    print(f"--- Запуск трекинга с конфигурацией: {tracker_config} ---")

    model = YOLO(model_name)

    results = model.track(
        source=video_path,
        tracker=tracker_config,
        persist=True,
        save=True,
        project='results',
        name=output_name,
        exist_ok=True,
        stream=True
    )

    data = []

    for i, r in enumerate(results):
        if r.boxes is not None and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            cls = r.boxes.cls.cpu().numpy().astype(int)

            data.append({
                'frame': i,
                'num_objects': len(ids),
                'unique_tracks': len(set(ids)),
                'classes': [model.names[c] for c in cls]
            })
        else:
            data.append({
                'frame': i,
                'num_objects': 0,
                'unique_tracks': 0,
                'classes': []
            })

    return pd.DataFrame(data)


print("Запуск BoT-SORT...")
df_botsort = track_video(VIDEO_PATH, MODEL_NAME, 'botsort.yaml', 'botsort_run')

print("Запуск ByteTrack...")
df_bytetrack = track_video(VIDEO_PATH, MODEL_NAME, 'bytetrack.yaml', 'bytetrack_run')

plt.figure(figsize=(12, 6))
plt.plot(df_botsort['frame'], df_botsort['num_objects'], label='BoT-SORT', alpha=0.7)
plt.plot(df_bytetrack['frame'], df_bytetrack['num_objects'], label='ByteTrack', alpha=0.7)
plt.title('Сравнение количества обнаруженных объектов по кадрам')
plt.xlabel('Номер кадра')
plt.ylabel('Количество объектов')
plt.legend()
plt.grid(True)
plt.savefig('results/objects_comparison.png')
plt.show()
