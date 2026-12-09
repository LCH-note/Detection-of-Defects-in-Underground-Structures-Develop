"""검증 점수로 고정한 영상 클래스 판정을 U-Net++ 마스크에 적용한다."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PRACTICE = HERE.parents[1] / "실행실습" / "실행실습"
sys.path.insert(0, str(PRACTICE))
import run_practice as practice


def correct_mask(mask, scores, thresholds):
    """표면 결함 간의 혼동을 교정하고 지지가 없는 전경을 제거한다."""
    active = {name: scores[name] >= thresholds[name] for name in practice.CLASSES}
    labels = np.arange(4, dtype=np.uint8)
    if any(active.values()):
        labels[1] = int(active["crack"])
        labels[2] = 2 if active["efflorescence"] else 3 * int(active["spall_detach"])
        labels[3] = 3 if active["spall_detach"] else 2 * int(active["efflorescence"])
    return labels[mask]


def class_metrics(matrix):
    rows = []
    for class_id, name in enumerate(practice.CLASSES, start=1):
        tp = int(matrix[class_id, class_id])
        fp = int(matrix[:, class_id].sum()) - tp
        fn = int(matrix[class_id, :].sum()) - tp
        rows.append({"class": name, "TP_pixels": tp, "FP_pixels": fp, "FN_pixels": fn,
                     "IoU": tp / (tp + fp + fn), "Dice": 2 * tp / (2 * tp + fp + fn)})
    return rows


def evaluate():
    out = HERE / "results"
    raw = out / "original"
    data = practice.DATA / "unet"
    val = practice.read_csv(data / "val_scores.csv")
    thresholds = {name: practice.choose_threshold(val, name)[0] for name in practice.CLASSES}
    # 추론에 사용하는 입력은 마스크와 세 개의 신뢰도뿐이다.
    test = practice.read_csv(data / "test_scores.csv")
    scores = {Path(row["image"]).stem: {
        name: float(row[f"max_conf_{name}"]) for name in practice.CLASSES
    } for row in test}
    assert scores.keys().isdisjoint(Path(row["image"]).stem for row in val)
    assert scores.keys() == {p.stem for p in (data / "gt").glob("*.png")}
    assert scores.keys() == {p.stem for p in (data / "pred").glob("*.png")}
    matrix = np.zeros((4, 4), dtype=np.int64)
    details = []
    for stem, image_scores in scores.items():
        with Image.open(data / "pred" / f"{stem}.png") as image:
            mask = np.array(image.convert("L"))
        corrected = correct_mask(mask, image_scores, thresholds)
        # 마스크 확정 후에만 대응 정답으로 픽셀 혼동행렬을 계산한다.
        with Image.open(data / "gt" / f"{stem}.png") as image:
            gt = np.array(image.convert("L"))
        confusion = np.bincount((gt * 4 + corrected).ravel(), minlength=16).reshape(4, 4)
        matrix += confusion
        details.append({"image": f"{stem}.png", "changed_pixels": int((mask != corrected).sum()),
                        **{f"on_{name}": int(image_scores[name] >= thresholds[name])
                           for name in practice.CLASSES},
                        **{f"gt{i}_pred{j}": int(confusion[i, j]) for i in range(4) for j in range(4)}})

    rows = class_metrics(matrix)
    practice.write_csv(out / "pixel_class_metrics.csv", rows)
    practice.write_csv(out / "per_image_confusion.csv", details)
    practice.write_csv(out / "pixel_confusion_matrix.csv", [
        {"GT_class": name, **dict(zip(practice.ALL_NAMES, map(int, matrix[i])))}
        for i, name in enumerate(practice.ALL_NAMES)
    ])

    # 원 실습 출력에는 원 마스크의 지표와 정답·예측 비교 그림이 포함된다.
    practice.run_unet(raw, iou_cutoff=0.30)
    baseline = json.loads((raw / "unet_summary.json").read_text(encoding="utf-8"))
    corrected_metrics = {"mIoU": float(np.mean([r["IoU"] for r in rows])),
                         "Dice": float(np.mean([r["Dice"] for r in rows]))}
    sheet = {"mIoU": 0.405, "Dice": 0.567}
    original = {"mIoU": baseline["foreground_mIoU"], "Dice": baseline["foreground_Dice"]}
    result = {
        "model": "U-Net++ ResNet34 960", "validation_images": len(val), "test_images": len(test),
        "model_inputs": ["predicted semantic mask", "U-Net++ class confidence scores"],
        "class_thresholds": thresholds, "spreadsheet_baseline": sheet, "recomputed_baseline": original,
        "corrected": corrected_metrics,
        "delta_vs_spreadsheet": {k: corrected_metrics[k] - sheet[k] for k in sheet},
        "delta_vs_recomputed": {k: corrected_metrics[k] - original[k] for k in original},
        "original_onoff_macro_f1": baseline["onoff_macro_F1"],
        "modified_images": sum(row["changed_pixels"] > 0 for row in details),
        "modified_pixels": sum(row["changed_pixels"] for row in details),
    }
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    evaluate()
