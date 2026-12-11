"""중복 원천을 제거하고 증강과 손실 변경을 하나씩 비교한다."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "segformer_reference/work"
DATA = ORIGINAL.with_name("work-3918")
RUNS = HERE / "runs"
VARIANTS = ("baseline", "augment", "loss")
BATCHES = {"deeplab": 1, "segformer": 1, "unet": 2, "yolo": 4, "hybrid": 1}
MODEL_FOLDERS = {"deeplab": "DeepLabv3Plus", "segformer": "SegFormer_B2",
                 "unet": "UnetPlusPlus_ResNet34_960", "yolo": "YOLOv8s_Seg_rerun_20261111",
                 "hybrid": "Hybrid_Segmentor_960_final"}
METRICS = ("mIoU", "Dice", "macro_F1")
# 강의 11쪽 및 '각모델 성능 기준치.xlsx'의 mIoU, Dice, ON/OFF Macro F1.
REFERENCE = {"deeplab": (0.546, 0.706, 0.904), "segformer": (0.649, 0.785, 0.974),
             "unet": (0.405, 0.567, 0.934), "yolo": (0.591, 0.743, 0.883),
             "hybrid": (0.258, 0.374, 0.613)}


def augment_image(image):
    import cv2
    import numpy as np

    # 밝기가 다른 촬영 조건을 흉내 내며 정답 마스크는 유지한다.
    gamma = np.random.uniform(0.7, 1.5)
    lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return cv2.LUT(image, lut)


def selected_rows(manifest):
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    holdout = {row["source_id"] for row in rows if row["split"] in ("val", "test")}
    kept = [row for row in rows if row["split"] != "train" or row["source_id"] not in holdout]
    counts = Counter(row["split"] for row in kept)
    if counts != {"train": 3918, "val": 40, "test": 40} or len(rows) - len(kept) != 55:
        raise ValueError(f"준비한 원본의 분할 또는 제외 개수가 예상과 다릅니다. {counts}")
    return kept


def prepare():
    if DATA.exists():
        return
    rows = selected_rows(ORIGINAL / "manifest.csv")
    # 별도 폴더에 복사하고 준비가 끝나면 이름을 확정한다.
    with TemporaryDirectory(prefix=".work-3918-", dir=DATA.parent) as temporary:
        staged = Path(temporary)
        for split in ("train", "val", "test"):
            for kind in ("images", "semantic_gt", "labels"):
                (staged / kind / split).mkdir(parents=True)
        for row in rows:
            image = Path(row["image"])
            for kind, filename in (("images", image), ("semantic_gt", image.with_suffix(".png")),
                                   ("labels", image.with_suffix(".txt"))):
                relative = Path(kind) / row["split"] / filename
                shutil.copyfile(ORIGINAL / relative, staged / relative)
        with (staged / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (staged / "data.yaml").write_text(
            f"path: {json.dumps(DATA.as_posix(), ensure_ascii=False)}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names: [crack, efflorescence, spall_detach]\n", encoding="utf-8")
        staged.rename(DATA)
    print(f"[DATA] {DATA} (학습 3,918장, 검증 40장, 시험 40장)", flush=True)


def result_folder(variant, model):
    return RUNS / f"dedup-640-{variant}" / MODEL_FOLDERS[model]


def compare():
    missing = [f"{variant}/{model}" for variant in VARIANTS for model in BATCHES
               if not (result_folder(variant, model) / "summary.json").is_file()]
    if missing:
        raise ValueError(f"시험 결과가 아직 없습니다. {', '.join(missing)}")
    manifest_hashes = set()
    results = {}
    for variant in VARIANTS:
        for model, batch in BATCHES.items():
            folder = result_folder(variant, model)
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
            manifest_hashes.add(settings["manifest_sha256"])
            expected = dict(model=MODEL_FOLDERS[model], train_images=3918, test_images=40,
                            batch=batch, workers=4, img_size=640, epochs=30, variant=variant,
                            source_overlap={"val": {}, "test": {}})
            if any(summary[key] != value for key, value in expected.items()):
                raise ValueError(f"실험 조건이 일치하지 않습니다. {folder}")
            results[variant, model] = summary
    if len(manifest_hashes) != 1:
        raise ValueError("실험에 사용한 데이터 목록이 서로 다릅니다.")

    rows = []
    for (variant, model), summary in results.items():
        row = dict(variant=variant, model=model)
        for metric, reference in zip(METRICS, REFERENCE[model]):
            value = summary[metric]
            baseline = results["baseline", model][metric]
            row.update({metric: value, f"course_{metric}": reference,
                        f"delta_course_{metric}": round(value - reference, 6),
                        f"delta_baseline_{metric}": round(value - baseline, 6)})
        rows.append(row)
    output = RUNS / "dedup-640-comparison.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"[ALL DONE] {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "run", "compare"))
    parser.add_argument("--variant", choices=("all", *VARIANTS), default="all")
    parser.add_argument("--model", choices=("all", *BATCHES), default="all")
    args = parser.parse_args()
    if args.stage == "compare":
        compare()
        return
    prepare()
    if args.stage == "prepare":
        return
    variants = VARIANTS if args.variant == "all" else (args.variant,)
    models = BATCHES if args.model == "all" else (args.model,)
    for variant in variants:
        env = dict(os.environ, REFERENCE_SUITE_DATA=DATA.name, REFERENCE_SUITE_VARIANT=variant,
                   REFERENCE_SUITE_IMG_SIZE="640")
        for model in models:
            command = [sys.executable, "-B", "-u", str(HERE / "run.py"), args.stage,
                       "--model", model, "--run", f"dedup-640-{variant}",
                       "--batch", str(BATCHES[model]), "--workers", "4", "--img-size", "640",
                       "--epochs", "30"]
            print(f"[{args.stage.upper()}] {variant} / {model}", flush=True)
            subprocess.run(command, env=env, check=True)
    if args.stage == "run" and args.variant == args.model == "all":
        compare()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
