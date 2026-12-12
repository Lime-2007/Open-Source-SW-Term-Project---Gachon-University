
import random
import shutil
from getpass import getpass
from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO


rf = Roboflow(api_key=getpass("Roboflow API 키: "))
project = rf.workspace("rommel").project("egg-detection-grhtb-2qyic")
dataset = project.version(1).download("yolov8")


src = Path(dataset.location)
out = Path("eggs").resolve()
imgs = sorted(p for p in src.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"])
pairs = [(p, p.parent.parent / "labels" / (p.stem + ".txt")) for p in imgs]
pairs = [(i, l) for i, l in pairs if l.exists()]
random.seed(0)
random.shuffle(pairs)
a, b = int(len(pairs) * 0.8), int(len(pairs) * 0.9)
for name, part in [("train", pairs[:a]), ("valid", pairs[a:b]), ("test", pairs[b:])]:
    (out / name / "images").mkdir(parents=True, exist_ok=True)
    (out / name / "labels").mkdir(parents=True, exist_ok=True)
    for img, lab in part:
        shutil.copy(img, out / name / "images" / img.name)
        shutil.copy(lab, out / name / "labels" / lab.name)
    print(name, len(part))
(out / "data.yaml").write_text(
    f"path: {out}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames: ['egg']\n"
)


model = YOLO("yolov8n.pt")
model.train(data=str(out / "data.yaml"), epochs=50, imgsz=640)
print("학습된 모델:", model.trainer.best)
