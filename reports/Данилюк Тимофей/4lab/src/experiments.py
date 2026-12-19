
from ultralytics import YOLO
from pathlib import Path
import ultralytics
import yaml
import pandas as pd
import time

# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

WEIGHTS = Path("best.pt")
VIDEO = Path("video.mp4")

OUTPUT = Path("result/experiments")
CONFIG_DIR = OUTPUT / "configs"

CONF = 0.25
IMGSZ = 640
DEVICE = "cpu"
VID_STRIDE = 3

OUTPUT.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

if not WEIGHTS.exists():
    raise FileNotFoundError("Не найден best.pt")

if not VIDEO.exists():
    raise FileNotFoundError("Не найден video.mp4")

TRACKER_DIR = (
    Path(ultralytics.__file__).parent
    / "cfg"
    / "trackers"
)

# ==========================================
# 2. ПЯТЬ ЭКСПЕРИМЕНТОВ
# ==========================================

EXPERIMENTS = [
    ("ByteTrack", "bytetrack", "bytetrack.yaml", {}, CONF),

    ("BoT-SORT", "botsort", "botsort.yaml", {}, CONF),

    ("ByteTrack buffer=10", "bytetrack",
     "bytetrack.yaml", {"track_buffer": 10}, CONF),

    ("BoT-SORT gmc=none", "botsort",
     "botsort.yaml", {"gmc_method": "none"}, CONF),

    ("BoT-SORT ReID=True", "botsort",
     "botsort.yaml", {"with_reid": True}, CONF),
]

# ==========================================
# 3. СОЗДАНИЕ КОНФИГУРАЦИИ
# ==========================================

def create_config(base_name, changes, filename):

    source = TRACKER_DIR / base_name

    if not source.exists():
        raise FileNotFoundError(f"Не найден конфиг: {source}")

    with open(source, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    config.update(changes)

    destination = CONFIG_DIR / filename

    with open(destination, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            config,
            file,
            allow_unicode=True,
            sort_keys=False
        )

    return str(destination)


# ==========================================
# 4. ЗАПУСК ЭКСПЕРИМЕНТА
# ==========================================

def run_experiment(label, config_path):

    print("\n" + "=" * 50)
    print("ЭКСПЕРИМЕНТ:", label)
    print("=" * 50)

    model = YOLO(str(WEIGHTS))

    track_lengths = {}
    track_frames = {}

    frame_count = 0
    detection_count = 0

    start = time.time()

    results = model.track(
        source=str(VIDEO),
        tracker=config_path,
        conf=CONF,
        imgsz=IMGSZ,
        stream=True,
        persist=True,
        save=False,
        verbose=False,
        device=DEVICE,
        vid_stride=VID_STRIDE
    )

    for result in results:

        frame_count += 1

        if result.boxes is None:
            continue

        if result.boxes.id is None:
            continue

        ids = result.boxes.id.int().tolist()

        detection_count += len(ids)

        for track_id in ids:

            track_lengths[track_id] = (
                track_lengths.get(track_id, 0) + 1
            )

            track_frames.setdefault(
                track_id, []
            ).append(frame_count)

        if frame_count % 500 == 0:
            print(f"Обработано кадров: {frame_count}")

    elapsed = time.time() - start

    lengths = list(track_lengths.values())

    gaps = sum(
        sum(
            1 for a, b in zip(frames, frames[1:])
            if b - a > 1
        )
        for frames in track_frames.values()
    )

    average_length = (
        sum(lengths) / len(lengths)
        if lengths else 0
    )

    short_tracks = sum(
        length < 15 for length in lengths
    )

    fps = (
        frame_count / elapsed
        if elapsed > 0 else 0
    )

    data = {
        "Эксперимент": label,
        "Кадров обработано": frame_count,
        "Обнаружений": detection_count,
        "Уникальных ID": len(track_lengths),
        "Средняя длина трека": round(average_length, 2),
        "Коротких треков": short_tracks,
        "Разрывов треков": gaps,
        "FPS": round(fps, 2),
        "Время (сек)": round(elapsed, 2)
    }

    print("Результат:", data)

    return data


# ==========================================
# 5. ВЫПОЛНЕНИЕ ЭКСПЕРИМЕНТОВ
# ==========================================

all_results = []

for number, experiment in enumerate(EXPERIMENTS, start=1):

    label, tracker, base_yaml, changes, conf = experiment

    print(f"\nЭКСПЕРИМЕНТ {number} ИЗ {len(EXPERIMENTS)}")

    try:

        config_path = create_config(
            base_yaml,
            changes,
            f"experiment_{number}.yaml"
        )

        result = run_experiment(
            label,
            config_path
        )

        all_results.append(result)

        pd.DataFrame(all_results).to_csv(
            OUTPUT / "experiments_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

    except Exception as error:

        print("Ошибка:", label)
        print(type(error).__name__, error)


# ==========================================
# 6. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================

if all_results:

    df = pd.DataFrame(all_results)

    df.to_excel(
        OUTPUT / "experiments_results.xlsx",
        index=False
    )

    print("\nИТОГОВАЯ ТАБЛИЦА")
    print(df.to_string(index=False))

    # График количества ID
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 5))

    plt.bar(
        df["Эксперимент"],
        df["Уникальных ID"]
    )

    plt.title("Сравнение количества треков")
    plt.xlabel("Эксперимент")
    plt.ylabel("Количество ID")
    plt.xticks(rotation=25, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "comparison.png",
        dpi=150
    )

    plt.show()

    print("\nЭКСПЕРИМЕНТЫ ЗАВЕРШЕНЫ")
    print("Результаты:", OUTPUT.resolve())

else:

    print("Нет успешных экспериментов.")
