"""검증 대리 마스크로 RGB 경계 보정을 선택한다. refine은 시험 정답을 받지 않는다."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLASSES = ("background", "crack", "efflorescence", "spall_detach")
OPTIONS = ("original", "snap", "grow")


def boundary_moves(bgr, original, label):
    """픽셀 중심을 보존하고 기존 표면 결함의 경계 띠에서만 색상 대비를 이용한다."""
    h, w = original.shape
    scale = min(1.0, 768 / max(h, w))
    size = (round(w * scale), round(h * scale))
    rgb_small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    binary = cv2.resize((original == label).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    radius = max(1, round(min(size) * 0.02))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    inner = cv2.erode(binary, kernel)
    outer = cv2.dilate(binary, kernel)
    changed = np.zeros_like(binary, dtype=np.int8)
    if inner.any() and np.any(outer == 0):
        states = np.full_like(binary, cv2.GC_BGD)
        states[outer == 1] = cv2.GC_PR_BGD
        states[binary == 1] = cv2.GC_PR_FGD
        states[inner == 1] = cv2.GC_FGD
        bg = np.zeros((1, 65), dtype=np.float64)
        fg = np.zeros_like(bg)
        cv2.setRNGSeed(42)
        cv2.grabCut(rgb_small, states, None, bg, fg, 2, cv2.GC_INIT_WITH_MASK)
        changed = (states % 2).astype(np.int8) - binary.astype(np.int8)
    return cv2.resize(changed, (w, h), interpolation=cv2.INTER_NEAREST)


def apply_moves(mask, moves, rules):
    corrected = mask.copy()
    claims = []
    for c in (2, 3):
        rule = rules[CLASSES[c]]
        claims.append((mask == 0) & (moves[c] > 0) & (rule != "original"))
        if rule == "snap":
            corrected[(mask == c) & (moves[c] < 0)] = 0
    # 이미 있던 다른 클래스와 양쪽이 동시에 요구한 배경 픽셀은 보존한다.
    corrected[claims[0] & ~claims[1]] = 2
    corrected[claims[1] & ~claims[0]] = 3
    return corrected


def refine(bgr, mask, rules):
    moves = {c: boundary_moves(bgr, mask, c) for c in (2, 3)}
    return apply_moves(mask, moves, rules)


def load_truth(path, shape):
    h, w = shape
    mask = np.zeros(shape, dtype=np.uint8)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        points = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
        points *= (w, h)
        points = np.clip(points, (0, 0), (w - 1, h - 1)).astype(np.int32)
        cv2.fillPoly(mask, [points], int(parts[0]) + 1)
    return mask


def make_proxy(bgr, model):
    result = model.predict(bgr, imgsz=960, conf=0.25, iou=0.5, verbose=False)[0]
    mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    if result.masks is not None:
        polygons = result.masks.xy
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for index in np.argsort(result.boxes.conf.cpu().numpy()):
            cv2.fillPoly(mask, [polygons[index].astype(np.int32)], int(classes[index]) + 1)
    return mask


def metric_table(matrix):
    tp = matrix.diagonal()[1:]
    support = (matrix.sum(axis=0) + matrix.sum(axis=1))[1:]
    iou = tp / (support - tp)
    dice = 2 * tp / support
    return {
        "mIoU": float(iou.mean()), "Dice": float(dice.mean()),
        "classes": {name: {"IoU": float(i), "Dice": float(d)}
                    for name, i, d in zip(CLASSES[1:], iou, dice)},
    }


def validate(source, output):
    from ultralytics import YOLO
    sys.path.insert(0, str(HERE.parent))
    import refinement

    output.mkdir(parents=True, exist_ok=True)
    weights = source / "runs/step3/weights/best.pt"
    model = YOLO(weights)
    listed = ROOT / "실행실습/실행실습/data/unet/val_scores.csv"
    with listed.open(encoding="utf-8-sig") as f:
        score_rows = list(csv.DictReader(f))
    class_thresholds = {c: refinement.base.practice.choose_threshold(score_rows, c)[0] for c in CLASSES[1:]}
    shape_policy = json.loads(refinement.POLICY.read_text(encoding="utf-8"))
    # 두 클래스의 세 선택지 전부에 대해 픽셀 충돌까지 포함해 계산한다.
    candidates = [(a, b) for a in OPTIONS for b in OPTIONS]
    matrices = {pair: np.zeros((4, 4), np.int64) for pair in candidates}
    raw_matrix = np.zeros((4, 4), np.int64)
    details = []
    for row in score_rows:
        image_name = row["image"]
        path = source / "data/images/val" / image_name
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        raw = make_proxy(bgr, model)
        gt = load_truth(source / "data/labels/val" / path.with_suffix(".txt").name, raw.shape)
        raw_matrix += np.bincount((gt * 4 + raw).ravel(), minlength=16).reshape(4, 4)
        scores = {c: float(row[f"max_conf_{c}"]) for c in CLASSES[1:]}
        first = refinement.base.correct_mask(raw, scores, class_thresholds)
        proxy = refinement.correct(first, shape_policy)
        moves = {c: boundary_moves(bgr, proxy, c) for c in (2, 3)}
        for a, b in candidates:
            rules = {CLASSES[2]: a, CLASSES[3]: b}
            corrected = apply_moves(proxy, moves, rules)
            matrix = np.bincount((gt * 4 + corrected).ravel(), minlength=16).reshape(4, 4)
            matrices[(a, b)] += matrix
            details.append({
                "image": image_name, "efflorescence": a, "spall_detach": b,
                **{f"gt{i}_pred{j}": int(matrix[i, j]) for i in range(4) for j in range(4)},
            })
    baseline = metric_table(matrices[("original", "original")])
    single_class = {}
    selected = {}
    for index, name in enumerate(CLASSES[2:]):
        isolate = lambda method: (method, "original") if index == 0 else ("original", method)
        records = {m: metric_table(matrices[isolate(m)])["classes"][name] for m in OPTIONS}
        best = max(OPTIONS, key=lambda m: records[m]["IoU"])
        gain = [records[best][metric] - records["original"][metric] for metric in ("IoU", "Dice")]
        selected[name] = best if min(gain) >= 0.003 else "original"
        single_class[name] = records
    key = (selected[CLASSES[2]], selected[CLASSES[3]])
    report = {
        "validation_images": len(score_rows), "proxy_weights": "runs/step3/weights/best.pt",
        "proxy_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "proxy_input_size": 960, "proxy_conf": 0.25, "proxy_nms_iou": 0.5,
        "raw_proxy": metric_table(raw_matrix), "class_thresholds": class_thresholds,
        "shape_policy_sha256": hashlib.sha256(refinement.POLICY.read_bytes()).hexdigest(),
        "baseline": baseline, "one_class_options": single_class,
        "selected_rules": selected, "combined": metric_table(matrices[key]),
    }
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output / "validation_cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(details)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT.parent / "Practical_3")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    validate(args.source, args.output)
