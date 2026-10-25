"""
Fine-tune YOLO11n (COCO, person) into a one-class HEAD detector.

    python src/head_model/train_head.py             # from the repository root

Data: data/heads/yolo (src/head_model/build_dataset.py). CPU only here:
2 h time budget at 512 px (one epoch at 640 px took ~18 min on 4 cores).
Result: data/heads/runs/yolo11n_head/weights/best.pt -> models/yolo11n_head.pt
"""
import os

from ultralytics import YOLO
m = YOLO("yolo11n.pt")
m.train(data="data/heads/yolo/heads.yaml", time=2.0, epochs=100, imgsz=512, batch=16, device="cpu",
        workers=4, cache=True, project=os.path.abspath("data/heads/runs"),
        name="yolo11n_head", exist_ok=True, seed=0, deterministic=True, plots=True, verbose=False)
