
from ultralytics import YOLO
from pathlib import Path

model = YOLO("best.pt")

video = "video.mp4"

if not Path(video).exists():
    raise FileNotFoundError("Файл video.mp4 не найден!")

print("Запуск трекинга автомобильных номеров ByteTrack...")

results = model.track(
    source=video,
    tracker="bytetrack.yaml",
    conf=0.25,
    imgsz=640,
    save=True,
    stream=True,
    project="results",
    name="bytetrack",
    device="cpu"
)

frame_count = 0

for result in results:
    frame_count += 1

    if frame_count % 500 == 0:
        print(f"Обработано кадров: {frame_count}")

print("Трекинг ByteTrack завершён!")
print(f"Всего обработано кадров: {frame_count}")
print("Результат сохранён в папке results/bytetrack")
