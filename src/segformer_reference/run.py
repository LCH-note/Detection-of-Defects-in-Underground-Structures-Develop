"""수업 코드로 SegFormer-B2만 실행한다. check는 추론과 학습을 하지 않는다."""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REFERENCE = PROJECT / "실행실습/실험코드_참고용"
RUNTIME = HERE.parent / "five/.runtime"
NAME = "SegFormer_B2"
os.chdir(HERE)
sys.path[:0] = [str(REFERENCE), str(RUNTIME / "packages")]
sys.dont_write_bytecode = True
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["YOLO_CONFIG_DIR"] = str(HERE / "work/config")

import numpy as np
import torch
import comparison_experiment as ref
import evaluate_onoff_confidence as onoff

# Windows의 자식 프로세스에서도 OpenCV가 같은 영문 상대 경로를 읽는다.
ref.DATA_ROOT = Path("work")
ref.OUT_ROOT = Path("runs")
ref.SEMANTIC_ROOT = onoff.GT_ROOT = Path("work/semantic_gt")
ref.RUN_YOLO = ref.RUN_DEEPLAB = False
onoff.MODELS = (NAME,)


def local_model():
    # 참고 코드와 같은 NVIDIA ADE20K 가중치를 오프라인에서 읽는다.
    return ref.SegformerForSemanticSegmentation.from_pretrained(
        RUNTIME / "weights", num_labels=ref.NUM_CLASSES,
        ignore_mismatched_sizes=True, local_files_only=True,
    )


ref.build_segformer = local_model


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings():
    with Path("work/manifest.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    train = [r["source_id"] for r in rows if r["split"] == "train"]
    overlap = {split: {r["source_id"]: train.count(r["source_id"]) for r in rows
                       if r["split"] == split and r["source_id"] in train}
               for split in ("val", "test")}
    return dict(model=NAME, input_size=ref.IMG_SIZE, epochs=ref.EPOCHS,
                patience=ref.PATIENCE, batch_fallbacks=ref.BATCH_FALLBACKS,
                workers=ref.WORKERS, lr=ref.SEGFORMER_LR, weight_decay=ref.WEIGHT_DECAY,
                seed=ref.SEED, torch_version=torch.__version__, source_overlap=overlap,
                manifest_sha256=digest(Path("work/manifest.csv")),
                weights_sha256=digest(RUNTIME / "weights/pytorch_model.bin"),
                reference_sha256={p.name: digest(p) for p in
                                  (Path(ref.__file__), Path(onoff.__file__), REFERENCE / "make_semantic_masks.py")})


def check():
    # 준비 상태만 확인한다. 모델의 forward나 optimizer는 호출하지 않는다.
    model = local_model()
    print("Output classes:", model.config.num_labels, "Parameters:", sum(p.numel() for p in model.parameters()))
    print("Validation input:", tuple(ref.ConcreteDataset("val")[0]["image"].shape))
    print("[READY] No training or inference performed.")


def train(config):
    run = Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    ref.OUT_ROOT = run
    (run / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Run:", run.resolve(), flush=True)
    ref.set_seed(ref.SEED)
    path = ref.train_semantic("segformer", NAME, ref.SEGFORMER_LR)
    (run / "best.sha256").write_text(digest(path), encoding="ascii")
    Path("work/latest.txt").write_text(run.name, encoding="ascii")
    return run


@torch.inference_mode()
def confidence(path):
    # 원본 ON/OFF 코드의 서버 전용 경로 대신 동일한 로컬 체크포인트를 사용한다.
    model = local_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    model.to(ref.DEVICE).eval()
    rows = []
    matrix = np.zeros((4, 4), dtype=np.int64)
    for split in ("val", "test"):
        dataset = ref.ConcreteDataset(split, training=False)
        for index in range(len(dataset)):
            sample = dataset[index]
            image = Path(sample["path"])
            gt = onoff.ground_truth(split, image.stem)
            x = sample["image"].unsqueeze(0).to(ref.DEVICE)
            logits = ref.forward_model(model, x, "segformer")[0].float().cpu().numpy()
            pred = ref.restore_prediction(logits.argmax(axis=0).astype(np.uint8), sample["meta"])
            probs = onoff.original_probabilities(logits, sample["meta"])
            scores = onoff.semantic_scores(pred, probs)
            rows.append(onoff.make_row(split, image, gt, scores, "max_component_mean_softmax"))
            if split == "test":
                onoff.update_confusion(matrix, gt, pred)
        print("ON/OFF:", split, len(dataset), flush=True)
    return rows, matrix


def test(run):
    ref.OUT_ROOT = onoff.OUT_ROOT = run
    folder = run / NAME
    path = folder / "best.pt"
    np.testing.assert_equal(digest(path), (run / "best.sha256").read_text(encoding="ascii"))
    ref.set_seed(ref.SEED)
    pixels = ref.test_semantic("segformer", NAME, path)
    rows, matrix = confidence(path)
    # 두 추론 경로의 픽셀 집계를 대조한 뒤 검증 F1로 임계값을 고른다.
    np.testing.assert_allclose(ref.calculate_metrics(matrix)[1]["mIoU"], pixels["mIoU"],
                               rtol=0, atol=1e-4)
    onoff.evaluate_model(NAME, rows)
    onoff.write_combined_summary()
    with (run / "onoff_model_comparison.csv").open(encoding="utf-8-sig") as stream:
        macro = float(next(csv.DictReader(stream))["macro_F1"])
    result = dict(model=NAME, test_images=len([r for r in rows if r["split"] == "test"]),
                  mIoU=pixels["mIoU"], Dice=pixels["Dice"], macro_F1=macro,
                  checkpoint_sha256=digest(path),
                  source_overlap=json.loads((run / "settings.json").read_text())["source_overlap"])
    (run / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[DONE]", (run / "summary.json").resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "train", "test", "all"])
    parser.add_argument("--workers", type=int, default=ref.WORKERS)
    args = parser.parse_args()
    ref.WORKERS = args.workers
    ref.print_environment()
    ref.verify_dataset_counts()
    config = settings()
    print("Training source IDs also in validation/test:", config["source_overlap"], flush=True)
    if args.stage == "check":
        check()
    elif args.stage == "test":
        test(Path("runs") / Path("work/latest.txt").read_text(encoding="ascii"))
    else:
        run = train(config)
        if args.stage == "all":
            test(run)


if __name__ == "__main__":
    main()
