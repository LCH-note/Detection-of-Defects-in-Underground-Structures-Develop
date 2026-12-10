"""COCO 초기 가중치에서 같은 학습 목록으로 YOLOv8s-Seg를 미세 조정한다."""
import os
import shutil
from data import ARCHIVE, HERE, RUNS, WORK

os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config")
os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO


def train():
    model = YOLO(ARCHIVE / "YOLO model/yolov8s-seg.pt")
    model.train(data=str(WORK / "data.yaml"), project=str(WORK), name="yolo",
                exist_ok=True, epochs=30, patience=8, imgsz=960, batch=4,
                workers=0, cache="ram", device=0, amp=True, seed=42,
                optimizer="AdamW", lr0=0.0003, warmup_epochs=2, weight_decay=0.0005,
                mosaic=0, mixup=0, plots=False, verbose=False)
    (HERE / "checkpoints").mkdir(exist_ok=True)
    (RUNS / "yolo").mkdir(exist_ok=True, parents=True)
    shutil.copyfile(model.trainer.best, HERE / "checkpoints/yolo.pt")
    shutil.copyfile(model.trainer.csv, RUNS / "yolo/history.csv")


if __name__ == "__main__":
    train()
