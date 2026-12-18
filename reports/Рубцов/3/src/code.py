!nvidia-smi
!pip install -q -U ultralytics roboflow
import ultralytics, roboflow
print('ultralytics', ultralytics.__version__, '| roboflow', roboflow.__version__)
API_KEY = "4wma82oHBnFQXKp9lYDu"

from roboflow import Roboflow
rf = Roboflow(api_key=API_KEY)
project = rf.workspace("leo-ueno").project("people-detection-o4rdr")
dataset = project.version(10).download("yolov8")  
data_yaml = f"{dataset.location}/data.yaml"
print(data_yaml)
print(open(data_yaml).read())
from ultralytics import YOLO

model = YOLO("yolo26n.pt")   
model.info()

results = model.train(
    data=data_yaml,
    epochs=10,          
    imgsz=640,
    batch=16,          
    device=0,
    project="runs",
    name="yolo26n_people",
    plots=True,
    save=True,
)
metrics = model.val(data=data_yaml, split="test", imgsz=640, batch=16, plots=True)

print(f"Precision : {metrics.box.mp:.4f}")
print(f"Recall    : {metrics.box.mr:.4f}")
print(f"mAP50     : {metrics.box.map50:.4f}")
print(f"mAP50-95  : {metrics.box.map:.4f}")
import glob, os
from IPython.display import Image as IPImage, display

csvs = sorted(glob.glob('runs/**/results.csv', recursive=True), key=os.path.getmtime)
print('Найденные запуски:', csvs)

res_png = sorted(glob.glob('runs/**/results.png', recursive=True), key=os.path.getmtime)

if res_png:
    print('results.png:', res_png[-1])
    display(IPImage(filename=res_png[-1]))
else:
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csvs[-1])
    df.columns = [c.strip() for c in df.columns]

    def col(fragment):
        return next((c for c in df.columns if fragment.lower() in c.lower()), None)

    specs = [
        ('box_loss',           ['train/box_loss', 'val/box_loss']),
        ('cls_loss',           ['train/cls_loss', 'val/cls_loss']),
        ('dfl_loss',           ['train/dfl_loss', 'val/dfl_loss']),
        ('Precision / Recall', ['metrics/precision', 'metrics/recall']),
        ('mAP50 / mAP50-95',   ['map50(', 'map50-95']),
        ('learning rate',      ['lr/pg']),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for ax, (title, keys) in zip(axes.ravel(), specs):
        for key in keys:
            c = col(key)
            if c:
                ax.plot(df[c], label=c, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    out = '/content/results_manual.png'
    plt.savefig(out, dpi=150)
    display(IPImage(filename=out))
import io, requests
from PIL import Image as PILImage
from IPython.display import display

url = "https://ultralytics.com/images/bus.jpg"   
img = PILImage.open(io.BytesIO(requests.get(url).content)).convert("RGB")

res = model.predict(img, imgsz=640, conf=0.25)[0]
display(PILImage.fromarray(res.plot()[:, :, ::-1]))
print("Найдено объектов:", len(res.boxes))