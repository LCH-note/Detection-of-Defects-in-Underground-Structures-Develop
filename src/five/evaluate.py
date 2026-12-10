"""검증에서 픽셀·존재 판정을 고정한 뒤 동일한 시험 정답으로 평가한다."""
import argparse
import hashlib
import json
import os
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from data import CLASSES, PROJECT, RUNS, WORK, manifest
from train import CHECKPOINTS, load_example, logits, model_for, normalize

sys.path.insert(0, str(PROJECT / "실행실습/실행실습"))
import run_practice as practice

os.environ["YOLO_CONFIG_DIR"] = str(WORK / "config")
os.environ["YOLO_OFFLINE"] = "true"
MIN_AREA = (0.000003, 0.000050, 0.000080)
CONF_GRID = np.arange(1, 91) / 100
BACKGROUND = (-1., -0.5, 0., 0.5, 1., 1.5, 2.)


def pixel_metrics(matrix):
    tp = matrix.diagonal()[1:]
    total = (matrix.sum(0) + matrix.sum(1))[1:]
    return tp / (total - tp), 2 * tp / total


def confusion(gt, pred):
    return np.bincount((gt * 4 + pred).ravel(), minlength=16).reshape(4, 4)


def load_model(name):
    path = CHECKPOINTS / f"{name}.pt"
    if name == "yolo":
        from ultralytics import YOLO
        return YOLO(path)
    model = model_for(name)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().cuda()


@torch.inference_mode()
def semantic_logits(model, image):
    # 두 축척과 좌우 반전에서 얻은 로짓을 정방향 좌표에 맞춘다.
    views = []
    for size in [(512, 288), (960, 544)]:
        resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)).cuda()
        x = normalize(x.permute(2, 0, 1)[None].float() / 255)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = (logits(model, x).float() + logits(model, x.flip(3)).flip(3).float()) / 2
        views.append(F.interpolate(result, (544, 960), mode="bilinear", align_corners=False))
    return torch.stack(views).mean(0)[0].cpu().numpy()


def component_scores(pred, raw):
    prob = torch.as_tensor(raw, device="cuda")[None]
    prob = F.interpolate(prob, pred.shape, mode="bilinear", align_corners=False).softmax(1)[0].cpu().numpy()
    scores = []
    for j, minimum in enumerate(MIN_AREA, 1):
        _, labels, stats, _ = cv2.connectedComponentsWithStats((pred == j).astype(np.uint8))
        areas = stats[1:, cv2.CC_STAT_AREA]
        sums = np.bincount(labels.ravel(), weights=prob[j].ravel(), minlength=len(areas)+1)[1:]
        scores.append(float((sums / areas)[areas >= minimum * pred.size].max(initial=0)))
    return scores


def semantic_mask(raw, shape, offset):
    calibrated = raw.copy()
    calibrated[0] += offset
    mask = np.argmax(calibrated, axis=0).astype(np.uint8)
    return cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)


def instances(model, image):
    result = model.predict(image, imgsz=960, conf=0.001, iou=0.5, max_det=200,
                           device=0, verbose=False)[0]
    scores = [0.] * 3
    objects = []
    if result.masks is not None:
        areas = result.masks.data.float().mean((1, 2)).cpu().numpy()
        for box, xy, area in zip(result.boxes.data.cpu().numpy(), result.masks.xy, areas):
            c, confidence = int(box[-1]), float(box[-2])
            if area >= MIN_AREA[c]:
                scores[c] = max(scores[c], confidence)
            if len(xy) >= 3:
                points = np.clip(xy, 0, np.array(image.shape[1::-1])-1)
                objects.append((confidence, c, np.round(points).astype(np.int32)))
    return sorted(objects, key=lambda item: item[0]), scores


def instance_mask(objects, shape, thresholds):
    pred = np.zeros(shape, np.uint8)
    for score, c, points in objects:
        if score >= thresholds[c]:
            cv2.fillPoly(pred, [points], c+1)
    return pred


def select_yolo(records):
    # 클래스별 픽셀 최대 신뢰도 히스토그램으로 90개 임계값을 동시에 평가한다.
    thresholds = []
    for c in range(3):
        counts = np.zeros((2, 91), np.int64)
        for _, gt, objects, _ in records:
            bins = np.zeros_like(gt)
            for confidence, category, polygon in objects:
                if category == c:
                    cv2.fillPoly(bins, [polygon], int(np.searchsorted(CONF_GRID, confidence, side="right")))
            pos = gt == c+1
            counts[0] += np.bincount(bins[pos], minlength=91)
            counts[1] += np.bincount(bins[~pos], minlength=91)
        tp, fp = np.cumsum(counts[:, ::-1], axis=1)[:, :90]
        iou = tp / (counts[0].sum() + fp)
        recall = tp / counts[0].sum()
        best = np.lexsort((CONF_GRID[::-1], recall, iou))[-1]
        thresholds.append(float(CONF_GRID[::-1][best]))
    return thresholds


def infer(model, name, split):
    for stem in manifest(split):
        image, gt = load_example(split, stem)
        if split == "test":
            gt = cv2.imdecode(np.fromfile(practice.DATA / "unet/gt" / f"{stem}.png", np.uint8), 0)
        if name == "yolo":
            objects, scores = instances(model, image)
            yield stem, gt, objects, scores
        else:
            yield stem, gt, semantic_logits(model, image), None


def predictions(records, name, threshold, archive=None):
    rows, matrices = [], []
    matrix = np.zeros((4, 4), np.int64)
    for stem, gt, raw, scores in records:
        if name == "yolo":
            pred = instance_mask(raw, gt.shape, threshold)
        else:
            pred = semantic_mask(raw, gt.shape, threshold)
            scores = component_scores(pred, raw)
        cm = confusion(gt, pred)
        matrix += cm
        matrices.append(dict(image=stem, **{f"gt{i}_pred{j}": int(cm[i, j])
                                             for i in range(4) for j in range(4)}))
        row = {"image": stem}
        for j, c in enumerate(CLASSES):
            row[f"gt_{c}"] = int(cm[j+1].sum() > 0)
            row[f"max_conf_{c}"] = scores[j]
        rows.append(row)
        if archive is not None:
            archive.writestr(stem + ".png", cv2.imencode(".png", pred)[1].tobytes())
    return rows, matrices, matrix


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate(model, name, out, digest):
    records = list(infer(model, name, "val"))
    if name == "yolo":
        threshold = select_yolo(records)
    else:
        search = {}
        for offset in BACKGROUND:
            matrix = sum(confusion(gt, semantic_mask(raw, gt.shape, offset))
                         for _, gt, raw, _ in records)
            search[offset] = float(pixel_metrics(matrix)[0].mean())
        write_json(out / "validation_grid.json", search)
        threshold = max(search, key=lambda t: (search[t], -abs(t)))
    rows, _, matrix = predictions(records, name, threshold)
    practice.write_csv(out / "validation_scores.csv", rows)
    selected = {c: practice.choose_threshold(rows, c)[0] for c in CLASSES}
    write_json(out / "policy.json", {"name": name, "weights_sha256": digest, "pixel": threshold,
                                    "presence": selected, "validation_mIoU": float(pixel_metrics(matrix)[0].mean())})


def test(model, name, out, digest):
    policy = json.loads((out / "policy.json").read_text())
    assert digest == policy["weights_sha256"]
    with ZipFile(out / "masks.zip", "w") as archive:
        rows, matrices, matrix = predictions(infer(model, name, "test"), name, policy["pixel"], archive)
    practice.write_csv(out / "test_scores.csv", rows)
    practice.write_csv(out / "test_pixels.csv", matrices)
    iou, dice = pixel_metrics(matrix)
    classes = {c: {**practice.eval_at(rows, c, policy["presence"][c]),
                   "IoU": float(iou[j]), "Dice": float(dice[j])} for j, c in enumerate(CLASSES)}
    result = dict(model=name, images=len(rows), mIoU=float(iou.mean()), Dice=float(dice.mean()),
                  macro_F1=sum(r["f1"] for r in classes.values()) / 3, classes=classes,
                  confusion_matrix=matrix.tolist(), weights_sha256=digest)
    write_json(out / "test.json", result)
    print(name, result["mIoU"], result["Dice"], result["macro_F1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "test"])
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in args.models:
        with (CHECKPOINTS / f"{name}.pt").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        print(args.stage, name, flush=True)
        {"validate": validate, "test": test}[args.stage](load_model(name), name, RUNS / name, digest)
