"""기존 가중치의 해상도 평가 후 네 모델의 단일 조건 실험을 순서대로 실행한다."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from ablation import BATCHES, DATA, HERE, METRICS, MODEL_FOLDERS, REFERENCE, RUNS, prepare, result_folder

# (실험 이름, 모델, 변경 조건, 학습 해상도, 추론 해상도, 평가할 가중치의 실행 이름)
PLAN = (
    ("infer-unet640", "unet", "inference", 640, 640, "baseline"),
    ("infer-unet960", "unet", "inference", 640, 960, "baseline"),
    ("infer-yolo640", "yolo", "inference", 640, 640, "baseline"),
    ("infer-yolo960", "yolo", "inference", 640, 960, "baseline"),
    ("p1-crack15", "deeplab", "crack15", 640, 640, None),
    ("p2-patch50", "unet", "patch50", 640, 640, None),
    ("p3-yolo960", "yolo", "train960", 960, 640, None),
    ("p3-yolo960-eval960", "yolo", "inference", 960, 960, "p3-yolo960"),
    ("p4-representative", "segformer", "representative", 640, 640, None),
    ("p4-matched", "segformer", "inference", 640, 640, "p4-representative"),
    ("p5-dice", "deeplab", "loss", 640, 640, None),
    ("p6-steps", "segformer", "steps", 640, 640, None),
)
SNAPSHOTS = (552, 3918, 7836, 19590)


def defect_patch(image, mask):
    import numpy as np

    if np.random.random() < 0.5:
        h, w = mask.shape
        pixels = np.flatnonzero((mask > 0) & (mask < 4))
        if pixels.size:
            y, x = divmod(int(np.random.choice(pixels)), w)
            ph, pw = max(1, h // 2), max(1, w // 2)
            top = min(max(y - ph // 2, 0), h - ph)
            left = min(max(x - pw // 2, 0), w - pw)
            return image[top:top + ph, left:left + pw], mask[top:top + ph, left:left + pw]
    return image, mask


def representative_images(images, manifest, folder):
    rows = read_rows(manifest)
    ids = {row["image"]: row["source_id"] for row in rows if row["split"] == "train"}
    representatives = {}
    for path in sorted(images, key=lambda p: (p.stem != ids[p.name], "_aug" in p.stem, p.name)):
        representatives.setdefault(ids[path.name], path)
    mapped = [representatives[ids[path.name]] for path in images]
    write_rows(folder / "training_slots.csv", [
        dict(slot=i, source_id=ids[path.name], original=path.name, selected=mapped[i].name)
        for i, path in enumerate(images)])
    return mapped


def validate_snapshot(ref, model, dataset, folder, updates):
    import numpy as np
    import torch
    from checkpoints import save_file

    # 같은 학습 경로에서 검증 분할만 평가한다. 학습 로더와 난수 순서는 유지한다.
    matrix = np.zeros((4, 4), dtype=np.int64)
    model.eval()
    with torch.inference_mode():
        for i in range(len(dataset)):
            sample = dataset[i]
            logits = ref.forward_model(model, sample["image"][None].to(ref.DEVICE), "segformer")
            pred = logits.argmax(1)[0].cpu().numpy()
            ref.update_confusion(matrix, sample["mask"].numpy(), pred)
    classes, summary = ref.calculate_metrics(matrix)
    metrics = dict(updates=updates, val_mIoU=summary["mIoU"], val_Dice=summary["Dice"])
    metrics.update({f"val_IoU_{r['class']}": r["iou"] for r in classes.to_dict("records")})
    save_file(dict(model=model.state_dict(), **metrics), folder / f"step-{updates}.pt")
    write_rows(folder / f"step-{updates}.csv", [metrics])
    model.train()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def folder_for(name, model):
    if name == "baseline":
        return result_folder("baseline", model)
    return RUNS / f"priority-{name}" / MODEL_FOLDERS[model]


def checkpoint(name, model):
    if name == "p4-representative":
        return folder_for(name, model) / "matched.pt"
    relative = "train/comparison/weights/best.pt" if model == "yolo" else "best.pt"
    return folder_for(name, model) / relative


def measurements(folder, model):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    metrics = {key: summary[key] for key in METRICS}
    pixel_file = ("common_semantic_eval/test_class_metrics_common.csv" if model == "yolo"
                  else "test_class_metrics.csv")
    for row in read_rows(folder / pixel_file):
        for key in ("iou", "precision", "recall"):
            metrics[f"{row['class']}_pixel_{key}"] = float(row[key])
    onoff = folder / "onoff" / MODEL_FOLDERS[model] / "onoff_test_summary_val_thresholds.csv"
    validation = read_rows(onoff.with_name("onoff_val_selected_thresholds.csv"))
    metrics["val_macro_F1"] = sum(float(r["f1"]) for r in validation) / len(validation)
    for row in read_rows(onoff):
        for key in ("TP", "FP", "FN"):
            metrics[f"{row['class']}_{key}"] = int(row[key])
    return metrics


def compare():
    rows = []
    for name, model, variant, train_size, eval_size, source in PLAN:
        folder = folder_for(name, model)
        if not (folder / "summary.json").exists():
            continue
        base = measurements(folder_for("baseline", model), model)
        current = measurements(folder, model)
        row = dict(experiment=name, model=model, condition=variant, train_size=train_size,
                   inference_size=eval_size, weights=source or name)
        control_name = {"infer-unet960": "infer-unet640", "infer-yolo960": "infer-yolo640",
                        "p3-yolo960": "infer-yolo640", "p3-yolo960-eval960": "infer-yolo960"}.get(name)
        control = measurements(folder_for(control_name, model), model) if control_name else base
        row["control"] = control_name or "baseline"
        for metric, value in current.items():
            row[metric] = value
            row[f"delta_baseline_{metric}"] = round(value - base[metric], 6)
            row[f"delta_control_{metric}"] = round(value - control[metric], 6)
        for metric, course in zip(METRICS, REFERENCE[model]):
            row[f"delta_course_{metric}"] = round(current[metric] - course, 6)
        rows.append(row)
    if rows:
        write_rows(RUNS / "priority-comparison.csv", rows)
    steps = folder_for("p6-steps", "segformer")
    curve = [read_rows(steps / f"step-{s}.csv")[0] for s in SNAPSHOTS if (steps / f"step-{s}.csv").exists()]
    if curve:
        write_rows(RUNS / "priority-validation-steps.csv", curve)
    print(f"비교 가능한 결과 {len(rows)}/{len(PLAN)}건", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "inference", "run", "compare"))
    args = parser.parse_args()
    if args.action == "compare":
        compare()
        return
    if args.action != "plan":
        prepare()
        fingerprint = hashlib.sha256((DATA / "manifest.csv").read_bytes()).hexdigest()
        required = ("unet", "yolo") if args.action == "inference" else ("deeplab", "unet", "yolo", "segformer")
        for model in required:
            folder = folder_for("baseline", model)
            settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
            assert settings["manifest_sha256"] == fingerprint and settings["batch"] == BATCHES[model]
            assert (settings["variant"], settings["img_size"], settings["workers"], settings["epochs"]) == (
                "baseline", 640, 4, 30)
            measurements(folder, model)
    for name, model, variant, train_size, eval_size, source in PLAN:
        if args.action == "inference" and not name.startswith("infer-"):
            break
        size = eval_size if source else train_size
        print(f"{name}: {model}, 학습 {train_size}, 추론 {eval_size}, "
              f"{'가중치 ' + source if source else '재학습'}", flush=True)
        if args.action != "plan":
            command = [sys.executable, "-B", "-u", str(HERE / "run.py"), "run", "--model", model,
                       "--run", f"priority-{name}", "--batch", str(BATCHES[model]), "--workers", "4",
                       "--img-size", str(size), "--epochs", "30"]
            if source:
                command.extend(["--weights-from", str(checkpoint(source, model))])
            env = dict(os.environ, REFERENCE_SUITE_VARIANT=variant, REFERENCE_SUITE_DATA=DATA.name,
                       REFERENCE_SUITE_IMG_SIZE=str(size))
            subprocess.run(command, env=env, check=True)
            compare()


if __name__ == "__main__":
    main()
