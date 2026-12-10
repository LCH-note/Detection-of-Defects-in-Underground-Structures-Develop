"""저장된 시험 마스크와 영상 점수로 모델별 표를 독립적으로 검산한다."""
import csv
import hashlib
import json
from zipfile import ZipFile

import cv2
import numpy as np

from data import CLASSES, HERE, PROJECT, RUNS, manifest, source_id


def verify(name):
    folder = RUNS / name
    policy = json.loads((folder / "policy.json").read_text())
    summary = json.loads((folder / "test.json").read_text())
    with (HERE / "checkpoints" / f"{name}.pt").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == policy["weights_sha256"] == summary["weights_sha256"]
    with (folder / "test_scores.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["image"] for r in rows] == manifest("test")
    counts = np.zeros((4, 4), np.int64)
    with ZipFile(folder / "masks.zip") as archive:
        assert len(archive.namelist()) == len(rows) == 40
        for row in rows:
            filename = row["image"] + ".png"
            source = PROJECT / "실행실습/실행실습/data/unet/gt" / filename
            gt = cv2.imdecode(np.fromfile(source, np.uint8), 0)
            pred = cv2.imdecode(np.frombuffer(archive.read(filename), np.uint8), 0)
            assert gt.shape == pred.shape and pred.max() <= 3
            assert all(int(row[f"gt_{c}"]) == int((gt == j).any()) for j, c in enumerate(CLASSES, 1))
            counts += np.bincount((4*gt + pred).ravel(), minlength=16).reshape(4, 4)
    assert counts.tolist() == summary["confusion_matrix"]
    metrics = []
    for j, c in enumerate(CLASSES, 1):
        gt = np.array([int(r[f"gt_{c}"]) for r in rows])
        pred = np.array([float(r[f"max_conf_{c}"]) >= policy["presence"][c] for r in rows])
        hits = (gt * pred).sum()
        f1 = 2 * hits / (gt.sum() + pred.sum())
        intersection = counts[j, j]
        total = counts[j].sum() + counts[:, j].sum()
        metrics.append((intersection / (total-intersection), 2*intersection / total, f1))
        assert [int(hits), int(pred.sum()-hits), int(gt.sum()-hits)] == [
            summary["classes"][c][key] for key in ("TP", "FP", "FN")]
    values = np.mean(metrics, axis=0)
    assert np.allclose(values, [summary[k] for k in ("mIoU", "Dice", "macro_F1")], atol=1e-12, rtol=0)
    print(name, values, flush=True)
    return [name, len(rows), *values]


if __name__ == "__main__":
    stems = [source_id(x) for split in ("train", "val", "test") for x in manifest(split)]
    assert len(set(stems)) == len(stems) == 213
    records = [verify(n) for n in ("deeplab", "segformer", "unet", "yolo", "hybrid")]
    with (RUNS / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "test_images", "mIoU", "Dice", "ON_OFF_macro_F1"])
        writer.writerows(records)
