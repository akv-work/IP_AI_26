
from ultralytics import YOLO
from pathlib import Path

model = YOLO("best.pt")

video = "video.mp4"

if not Path(video).exists():
    raise FileNotFoundError("Файл video.mp4 не найден!")

print("Запуск распознавания автомобильных номеров...")

results = model.predict(
    source=video,
    conf=0.25,
    imgsz=640,
    save=True,
    stream=True,
    project="results",
    name="detection",
    device="cpu"
)

frame_count = 0

for result in results:
    frame_count += 1

    if frame_count % 500 == 0:
        print(f"Обработано кадров: {frame_count}")

print("Распознавание завершено!")
print(f"Всего обработано кадров: {frame_count}")
print("Результат сохранён в папке results/detection")
