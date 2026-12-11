"""이미 준비한 공통 영상 목록에 YOLO 다각형 라벨을 대응시킨다."""
import csv
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "segformer_reference/work"
ARCHIVE = HERE.parents[2] / "Practical_3"
LABELS = ARCHIVE / "data/labels"


def main():
    with (WORK / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            split, filename = row["split"], row["image"]
            label = Path(filename).with_suffix(".txt").name
            destination = WORK / "labels" / split / label
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(LABELS / split / label, destination)
    (WORK / "data.yaml").write_text(
        f"path: {json.dumps(WORK.as_posix(), ensure_ascii=False)}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names: [crack, efflorescence, spall_detach]\n", encoding="utf-8")
    cache = WORK / "torch/checkpoints/resnet50-11ad3fa6.pth"
    cache.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE.parent / "five/.runtime/weights/resnet50.pth", cache)
    print("YOLO labels, dataset YAML and Hybrid pretrained cache ready.")


if __name__ == "__main__":
    main()
