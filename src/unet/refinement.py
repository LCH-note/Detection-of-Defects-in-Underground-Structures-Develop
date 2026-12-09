"""별도 검증 폴리곤으로 정한 형태 사전분포를 U-Net++ 마스크에 적용한다."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import evaluate as base


WIDTH = 480  # 합성 실험에서 장축을 맞춰 원본 해상도 차이를 보정한다.
STRENGTHS = (0, 0.5, 1)
CLOSINGS = (0, 1, 2, 4, 8)  # 480픽셀 장축에서의 원반 반지름
POLICY = base.HERE / "refinement_policy.json"


def reference_mask(image_path, label_path):
    with Image.open(image_path) as image:
        width, height = image.size
    scale = WIDTH / max(width, height)
    size = (round(width * scale), round(height * scale))
    mask = np.zeros((size[1], size[0]), np.uint8)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        points = (np.array(fields[1:], float).reshape(-1, 2) * size).astype(np.int32)
        cv2.fillPoly(mask, [points], int(fields[0]) + 1)
    return mask


def distances(binary):
    return cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)


def strip_width(binary):
    # 폭이 일정한 띠에서 경계까지의 평균 거리는 폭의 약 1/4이다.
    return 4 * (distances(binary)[binary].mean() - 0.5)


def grow(binary, radius):
    return distances(~binary) <= radius if radius > 0 else distances(binary) > -radius


def close_mask(binary, radius):
    return grow(grow(binary, radius), -radius) if radius else binary


def corrected_class(binary, label, target_width, strength, radius):
    if label == 1 and binary.any() and strength:
        correction = (target_width - strip_width(binary)) * strength / 2
        # 하나의 평균 폭이 가는 가지를 모두 지우지 않도록 변형 폭을 제한한다.
        limit = target_width / 4
        return grow(binary, float(np.clip(correction, -limit, limit)))
    if label in (2, 3) and radius:
        return close_mask(binary, radius)
    return binary


def synthesize(binary, offset, rng):
    # 저해상도 격자, 양방향 폭 편향, 공간적으로 연결된 경계 흔들림을 모사한다.
    h, w = binary.shape
    small = cv2.resize(binary.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    field = cv2.resize(rng.standard_normal((h // 12, w // 12)).astype(np.float32),
                       (w, h), interpolation=cv2.INTER_CUBIC)
    distance = distances(coarse) - distances(~coarse)
    return distance + offset + 2 * field > 0


def intersection_union(pred, gt):
    return np.array([np.count_nonzero(pred & gt), np.count_nonzero(pred | gt)], np.int64)


def fit(archive):
    val_ids = {Path(row["image"]).stem for row in
               base.practice.read_csv(base.practice.DATA / "unet" / "val_scores.csv")}
    masks = {stem: reference_mask(archive / "images" / "val" / (stem + ".jpg"),
                                  archive / "labels" / "val" / (stem + ".txt"))
             for stem in sorted(val_ids)}
    width_by_image = {stem: float(strip_width(mask == 1)) for stem, mask in masks.items()
                      if np.any(mask == 1)}
    scores = {}
    for stem, mask in masks.items():
        # 검증 영상 자신을 빼고 폭 사전분포를 추정한다.
        widths = [x for key, x in width_by_image.items() if key != stem]
        target = float(np.median(widths))
        for label in (1, 2, 3):
            gt = mask == label
            if not gt.any():
                continue
            candidates = STRENGTHS if label == 1 else CLOSINGS
            for seed, offset in enumerate((-3, 0, 3), start=1):
                rng = np.random.default_rng(seed + sorted(masks).index(stem) * 10)
                surrogate = synthesize(gt, offset, rng)
                for setting in candidates:
                    pred = corrected_class(surrogate, label, target,
                                           setting if label == 1 else 0,
                                           setting if label in (2, 3) else 0)
                    key = (label, setting)
                    scores[key] = scores.get(key, np.zeros(2, np.int64)) + intersection_union(pred, gt)
    grid = {str(i): {str(p): float(tp / union) for (j, p), (tp, union) in scores.items() if j == i}
            for i in (1, 2, 3)}
    best = {i: float(max(row, key=row.get)) for i, row in grid.items()}
    policy = {"calibration": "40 validation polygons only; synthetic degradation, leave-one-image-out crack width",
              "validation_images": len(masks), "validation_crack_images": len(width_by_image),
              "seed": "1/2/3 + 10 * sorted validation index", "reference_long_edge": WIDTH,
              "median_crack_width": float(np.median(list(width_by_image.values()))),
              "crack_strength": best["1"], "efflo_close_radius": best["2"],
              "spall_close_radius": best["3"], "synthetic_validation_iou": grid}
    POLICY.write_text(json.dumps(policy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(POLICY.read_text(encoding="utf-8"))


def correct(mask, policy):
    scale = max(mask.shape) / policy["reference_long_edge"]
    original = {i: mask == i for i in (1, 2, 3)}
    radii = {1: 0, 2: policy["efflo_close_radius"], 3: policy["spall_close_radius"]}
    proposed = {i: corrected_class(original[i], i, policy["median_crack_width"] * scale,
                                   policy["crack_strength"], radii[i] * scale)
                for i in original}
    # 기존 전경은 다른 종류로 덮지 않고, 확장 영역이 충돌하면 배경으로 남긴다.
    result = mask.copy()
    claims = sum(region.astype(np.uint8) for region in proposed.values())
    for i in original:
        result[original[i] & ~proposed[i]] = 0
        result[(mask == 0) & (claims == 1) & proposed[i]] = i
    return result


def test(archive):
    from rgb.rgb_refinement import refine

    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    rgb_policy = json.loads((base.HERE / "rgb/validation.json").read_text(encoding="utf-8"))
    rules = rgb_policy["selected_rules"]
    summary = json.loads((base.HERE / "results" / "summary.json").read_text(encoding="utf-8"))
    data = base.practice.DATA / "unet"
    matrices = {stage: np.zeros((4, 4), np.int64) for stage in ("geometry", "final")}
    cases = {stage: [] for stage in matrices}
    for row in base.practice.read_csv(data / "test_scores.csv"):
        name = Path(row["image"]).with_suffix(".png").name
        image_scores = {c: float(row[f"max_conf_{c}"]) for c in base.practice.CLASSES}
        with Image.open(data / "pred" / name) as image:
            first = base.correct_mask(np.array(image.convert("L")), image_scores, summary["class_thresholds"])
        geometry = correct(first, policy)
        bgr = cv2.imdecode(np.fromfile(archive / "images/test" / row["image"], np.uint8), cv2.IMREAD_COLOR)
        assert bgr.shape[:2] == geometry.shape
        final = refine(bgr, geometry, rules)
        # 두 단계의 예측을 확정한 후 원 실습 정답으로 각각 집계한다.
        with Image.open(data / "gt" / name) as image:
            gt = np.array(image.convert("L"))
        for stage, prediction in (("geometry", geometry), ("final", final)):
            cm = np.bincount((gt * 4 + prediction).ravel(), minlength=16).reshape(4, 4)
            matrices[stage] += cm
            cases[stage].append({"image": name, "changed_vs_first_pixels": int((first != prediction).sum()),
                                 **{f"gt{i}_pred{j}": int(cm[i, j]) for i in range(4) for j in range(4)}})
    out = base.HERE / "results"
    stages = {}
    for stage, matrix in matrices.items():
        rows = base.class_metrics(matrix)
        base.practice.write_csv(out / f"{stage}_per_image.csv", cases[stage])
        base.practice.write_csv(out / f"{stage}_class_metrics.csv", rows)
        stages[stage] = {"mIoU": float(np.mean([r["IoU"] for r in rows])),
                         "Dice": float(np.mean([r["Dice"] for r in rows]))}
    result = {"test_images": len(cases["final"]), "stages": stages, "rgb_rules": rules,
              "delta_vs_sheet": {k: v - summary["spreadsheet_baseline"][k] for k, v in stages["final"].items()},
              "delta_vs_original": {k: v - summary["recomputed_baseline"][k] for k, v in stages["final"].items()}}
    (out / "refinement_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "test"])
    parser.add_argument("--archive", type=Path, default=base.HERE.parents[2] / "Practical_3" / "data")
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.archive)
    else:
        test(args.archive)
