"""U-Net++ 영상별 ON/OFF 보조 실험. 검증 촬영군을 교대로 제외해 보정 강도를 선택한다."""

import argparse
import json

import numpy as np

from evaluate import HERE, practice

CLASSES = practice.CLASSES
GRID = np.asarray(practice.THRESHOLDS)
OUTPUT = HERE / "results"
DATA = practice.DATA / "unet"


def read_split(split):
    rows = practice.read_csv(DATA / f"{split}_scores.csv")
    images = [row["image"] for row in rows]
    scores = np.array([[float(row[f"max_conf_{c}"]) for c in CLASSES] for row in rows])
    truth = np.array([[int(row[f"gt_{c}"]) for c in CLASSES] for row in rows])
    return images, scores, truth


def adjust(scores, strength):
    # 가장 강한 다른 결함의 신호로 점수를 완만히 낮춘다. 복수 결함도 ON이 될 수 있다.
    rival = np.column_stack([np.delete(scores, j, axis=1).max(axis=1) for j in range(len(CLASSES))])
    return scores / (1.0 + strength * rival)


def select_thresholds(scores, truth, use_center):
    selected = []
    for j, name in enumerate(CLASSES):
        predictions = scores[:, j, None] >= GRID
        labels = truth[:, j, None]
        tp = (labels * predictions).sum(axis=0)
        pos = predictions.sum(axis=0)
        f1 = 2 * tp / np.maximum(1, labels.sum() + pos)
        precision = tp / np.maximum(1, pos)
        recall = tp / max(1, labels.sum())
        # 원 실습과 같은 동점 처리로 판정 벡터를 정한 뒤 동일 판정 구간 안에서만 이동한다.
        priority = (-GRID, precision, recall, f1) if name == "crack" else (GRID, recall, precision, f1)
        best = np.lexsort(priority)[-1]
        threshold = GRID[best]
        if use_center:
            same = GRID[np.all(predictions == predictions[:, best, None], axis=0)]
            threshold = float(np.sqrt(same[0] * same[-1]))
        selected.append(float(threshold))
    return selected


def class_f1(truth, predictions):
    tp = (truth * predictions).sum(axis=0)
    return 2 * tp / np.maximum(1, truth.sum(axis=0) + predictions.sum(axis=0))


def validate():
    images, scores, truth = read_split("val")
    groups = np.array([name.split("_")[0] for name in images])
    candidates = [("original", 0., False)] + [(f"center_{a:g}", a, True) for a in (0., 0.25, 0.5, 1.)]
    comparisons = []
    for name, strength, center in candidates:
        adjusted = adjust(scores, strength)
        held_out = np.empty_like(truth, dtype=bool)
        for group in np.unique(groups):
            held = groups == group
            thresholds = select_thresholds(adjusted[~held], truth[~held], center)
            held_out[held] = adjusted[held] >= thresholds
        thresholds = select_thresholds(adjusted, truth, center)
        comparisons.append({
            "name": name, "strength": strength, "thresholds": thresholds,
            "grouped_macro_f1": float(class_f1(truth, held_out).mean()),
            "full_validation_macro_f1": float(class_f1(truth, adjusted >= thresholds).mean()),
        })
    best = max(comparisons, key=lambda c: c["grouped_macro_f1"])
    record = {"selected": best["name"], "groups": sorted(set(groups)), "candidates": comparisons}
    (OUTPUT / "presence_policy.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def test():
    record = json.loads((OUTPUT / "presence_policy.json").read_text(encoding="utf-8"))
    policy = next(c for c in record["candidates"] if c["name"] == record["selected"])
    images, scores, truth = read_split("test")
    adjusted = adjust(scores, policy["strength"])
    predictions = adjusted >= policy["thresholds"]
    rows = []
    for i, image in enumerate(images):
        for j, name in enumerate(CLASSES):
            rows.append({"image": image, "class": name, "score": scores[i, j],
                         "adjusted": adjusted[i, j], "threshold": policy["thresholds"][j],
                         "pred": int(predictions[i, j]), "gt": int(truth[i, j])})
    practice.write_csv(OUTPUT / "presence_test_cases.csv", rows)
    values = class_f1(truth, predictions)
    summary = {"selected": policy["name"], "class_f1": dict(zip(CLASSES, values.tolist())),
               "macro_f1": float(values.mean()), "delta_vs_workbook": float(values.mean() - 0.934)}
    (OUTPUT / "presence_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validate", "test"])
    stage = parser.parse_args().stage
    OUTPUT.mkdir(parents=True, exist_ok=True)
    {"validate": validate, "test": test}[stage]()
