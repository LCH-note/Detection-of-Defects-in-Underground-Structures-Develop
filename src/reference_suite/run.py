"""수업의 모델 다섯 종을 각 실행 폴더에서 순서대로 학습하고 시험한다."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from ablation import MODEL_FOLDERS as MODELS, augment_image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REFERENCE = PROJECT / "실행실습/실험코드_참고용"
RUNTIME = HERE.parent / "five/.runtime"
SHARED_WORK = HERE.parent / "segformer_reference/work"
WORK = SHARED_WORK.with_name(os.environ.get("REFERENCE_SUITE_DATA", "work"))
TRAIN_COUNT = {"work": 3973, "work-3918": 3918}[WORK.name]
VARIANT = os.environ.get("REFERENCE_SUITE_VARIANT", "baseline")
YOLO_BASE = PROJECT.parent / "Practical_3/YOLO model/yolov8s-seg.pt"
DEFAULT_IMG_SIZE = 960
DEFAULT_EPOCHS = 30
IMG_SIZE_ENV = "REFERENCE_SUITE_IMG_SIZE"
os.chdir(WORK.parent)
sys.path[:0] = [str(REFERENCE), str(RUNTIME / "packages")]
os.environ.update(HF_HOME=str(RUNTIME / "hf-reference"), HF_HUB_OFFLINE="1",
                  YOLO_CONFIG_DIR=str(SHARED_WORK / "config"), YOLO_OFFLINE="true")

# Windows의 DataLoader 자식 프로세스도 참고 클래스의 전역 경로를 초기화한다.
import comparison_experiment as ref

ref.DATA_ROOT = Path(WORK.name)
ref.SEMANTIC_ROOT = ref.DATA_ROOT / "semantic_gt"
ref.IMG_SIZE = int(os.environ.get(IMG_SIZE_ENV, DEFAULT_IMG_SIZE))


if VARIANT == "augment":
    original_augmentation = ref.augmentation

    def augment(image, mask):
        image, mask = original_augmentation(image, mask)
        return augment_image(image), mask

    ref.augmentation = augment

if VARIANT == "patch50":
    from priority import defect_patch
    reference_augmentation = ref.augmentation

    def patch_augmentation(image, mask):
        image, mask = defect_patch(image, mask)
        return reference_augmentation(image, mask)

    ref.augmentation = patch_augmentation


def crack_weighted_loss(logits, target):
    weights = logits.new_tensor([1.0, 1.5, 1.0, 1.0])
    ce = ref.F.cross_entropy(logits, target, weight=weights, ignore_index=ref.IGNORE_INDEX)
    return ce + 0.5 * ref.dice_loss(logits, target)

def dice_weighted_loss(logits, target):
    ce = ref.F.cross_entropy(logits, target, ignore_index=ref.IGNORE_INDEX)
    return ce + ref.dice_loss(logits, target)


def load_source(filename, name, edits):
    path = REFERENCE / filename
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    code = path.read_text(encoding="utf-8")
    for before, after in edits:
        if before not in code:
            raise ValueError(f"참고 코드에서 적용 위치를 찾지 못했습니다: {path.name}")
        code = code.replace(before, after)
    sys.modules[name] = module
    exec(compile(code, str(path), "exec"), vars(module))
    return module


def configure(args, folder):
    import evaluate_onoff_confidence as onoff
    import torch

    onoff.DATA_ROOT = ref.DATA_ROOT
    onoff.GT_ROOT = ref.SEMANTIC_ROOT
    os.environ[IMG_SIZE_ENV] = str(args.img_size)
    ref.IMG_SIZE = args.img_size
    ref.EPOCHS = args.epochs
    ref.WORKERS = args.workers
    if VARIANT == "loss":
        ref.segmentation_loss = dice_weighted_loss
    elif VARIANT == "crack15":
        ref.segmentation_loss = crack_weighted_loss
    onoff.OUT_ROOT = folder / "onoff"
    torch.hub.set_dir(str(SHARED_WORK / "torch"))
    if args.model == "segformer":
        def local_segformer():
            return ref.SegformerForSemanticSegmentation.from_pretrained(
                RUNTIME / "weights", num_labels=ref.NUM_CLASSES, ignore_mismatched_sizes=True,
                local_files_only=True)
        ref.build_segformer = local_segformer
    if args.model == "unet":
        unet = load_source("06_unetplusplus_960.py", "reference_unet", [
            ("import resource\n", "import psutil\n"),
            ("resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)",
             "psutil.Process().memory_info().peak_wset / 1024**3"),
            ('ROOT / "model_comparison" / "dataset"', f"Path({str(ref.DATA_ROOT)!r})"),
            ('ROOT / "model_comparison" / "semantic_gt"', f"Path({ref.SEMANTIC_ROOT.as_posix()!r})"),
            ('"train": 3973', f'"train": {TRAIN_COUNT}'),
            ('print("[Data] train=3973 val=40 test=40, 960 px, 4 classes"',
             f'print(f"[Data] train={TRAIN_COUNT} val=40 test=40, {{IMG_SIZE}} px, 4 classes"'),
            ("if not args.resume and (LAST.exists() or BEST.exists()):",
             "if not args.resume and LAST.exists():")])
        unet.OUT = folder
        unet.IMG_SIZE = args.img_size
        unet.BEST, unet.LAST, unet.HISTORY = (folder / f for f in ("best.pt", "last.pt", "history.csv"))
        unet.PRED_DIR = folder / "test_pred_semantic_masks"
        return ref, onoff, unet
    if args.model == "hybrid":
        import hybrid_reference as hybrid
        torch.set_float32_matmul_precision("high")
        hybrid.configure(folder, args.batch, args.workers, args.img_size)
        hybrid.EPOCHS = args.epochs
        if VARIANT == "loss":
            hybrid.DICE_WEIGHT = 1.0
        onoff.import_source = lambda *unused: hybrid
        return ref, onoff, hybrid
    if args.model == "yolo":
        yolo = load_source("01_yolo_960.py", "reference_yolo", [
            ("ROOT = find_root()", 'ROOT = Path(".")'),
            ('YOLO("yolov8s-seg.pt")', 'YOLO(str(INITIAL_WEIGHTS))'),
            ('("train", 3973)', '("train", TRAIN_COUNT)'),
            ('project=str(OUTPUT_ROOT / "train")', 'project=str((OUTPUT_ROOT / "train").resolve())'),
            ('project=str(OUTPUT_ROOT / "instance_eval")', 'project=str((OUTPUT_ROOT / "instance_eval").resolve())'),
            ("if RUN_DIR.exists():", "if LAST_PT.exists():")])
        yolo.TRAIN_COUNT = TRAIN_COUNT
        yolo.DATA_ROOT, yolo.DATA_YAML, yolo.SEMANTIC_ROOT = (
            ref.DATA_ROOT, WORK / "data.yaml", ref.SEMANTIC_ROOT)
        yolo.OUTPUT_ROOT, yolo.RUN_DIR = folder, folder / "train/comparison"
        yolo.WEIGHTS_DIR = yolo.RUN_DIR / "weights"
        yolo.BEST_PT, yolo.LAST_PT = (yolo.WEIGHTS_DIR / f for f in ("best.pt", "last.pt"))
        yolo.EVAL_DIR = folder / "common_semantic_eval"
        yolo.BATCH, yolo.WORKERS, yolo.INITIAL_WEIGHTS = args.batch, args.workers, YOLO_BASE
        yolo.IMG_SIZE = args.img_size
        yolo.EPOCHS = args.epochs
        onoff.import_source = lambda *unused: yolo
        return ref, onoff, yolo
    return ref, onoff, ref


def save_json(value, path):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def semantic_confidence(ref, onoff, name, kind, builder, best):
    import numpy as np
    import torch
    model = builder().to(ref.DEVICE).eval()
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True)["model"])
    rows = []
    with torch.inference_mode():
        for split in ("val", "test"):
            for sample in ref.ConcreteDataset(split):
                path = Path(sample["path"])
                gt = onoff.ground_truth(split, path.stem)
                x = sample["image"].unsqueeze(0).to(ref.DEVICE)
                logits = ref.forward_model(model, x, kind)[0].float().cpu().numpy()
                pred = ref.restore_prediction(logits.argmax(axis=0).astype(np.uint8), sample["meta"])
                probs = onoff.original_probabilities(logits, sample["meta"])
                rows.append(onoff.make_row(split, path, gt, onoff.semantic_scores(pred, probs),
                                           "max_component_mean_softmax"))
    onoff.evaluate_model(name, rows)


def train_yolo(yolo):
    from ultralytics import YOLO
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class AtomicTrainer(SegmentationTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            # 960 학습 실험에서도 체크포인트 선택에 쓰는 검증 영상은 640으로 유지한다.
            if VARIANT == "train960" and mode == "val":
                from copy import copy
                original = self.args
                self.args = copy(original)
                self.args.imgsz = 640
                try:
                    return super().build_dataset(img_path, mode, batch)
                finally:
                    self.args = original
            return super().build_dataset(img_path, mode, batch)

        def get_validator(self):
            validator = super().get_validator()
            if VARIANT == "train960":
                validator.args.imgsz = 640
            return validator

        def save_model(self):
            last, best = self.last, self.best
            self.last, self.best = last.with_suffix(".tmp"), best.with_suffix(".tmp")
            try:
                saved = super().save_model()
                if saved:
                    if self.best_fitness == self.fitness:
                        self.best.replace(best)
                    self.last.replace(last)
                    if self.stop:
                        save_json({"epoch": self.epoch + 1}, yolo.OUTPUT_ROOT / "trained.json")
                return saved
            finally:
                self.last, self.best = last, best

        def final_eval(self):
            # 별도 시험 단계에서 best.pt를 읽는다. 학습 상태는 파일에 유지한다.
            pass

    class ResumableYOLO(YOLO):
        def train(self, **kwargs):
            if kwargs.get("resume"):
                kwargs.update(data=str(yolo.DATA_YAML), save_dir=str(yolo.RUN_DIR.resolve()), imgsz=yolo.IMG_SIZE)
            elif TRAIN_COUNT == 3918:
                kwargs.update(hsv_v=0.40 if VARIANT == "augment" else 0.25,
                              cls=0.75 if VARIANT == "loss" else 0.50)
            return super().train(trainer=AtomicTrainer, **kwargs)

    yolo.YOLO = ResumableYOLO
    yolo.train("resume" if yolo.LAST_PT.exists() else "train")


def run_model(args, folder, ref, onoff, source):
    import checkpoints
    import torch
    kind, name = args.model, MODELS[args.model]
    trained = folder / "trained.json"
    pixels = folder / "test_summary.csv"
    if kind in ("deeplab", "segformer"):
        ref.OUT_ROOT = folder.parent
        builder = ref.build_deeplab if kind == "deeplab" else ref.build_segformer
        best = folder / "best.pt"
        if args.weights_from:
            best = args.weights_from
        elif not trained.exists():
            checkpoints.train(ref, kind, name, folder, args.batch, args.workers, builder)
            save_json({"checkpoint": best.name}, trained)
        torch.cuda.empty_cache()
        ref.test_semantic(kind, name, best)
        semantic_confidence(ref, onoff, name, kind, builder, best)
    elif kind == "unet":
        source.verify_data()
        source.set_seed()
        evaluate = source.evaluate_best
        if args.weights_from:
            state = torch.load(args.weights_from, map_location="cpu", weights_only=False)
            assert state["model_name"] == name and state["img_size"] == 640
            model = source.build_model(pretrained=False)
            model.load_state_dict(state["model"])
            source.test_pixel_metrics(model)
            source.test_onoff(model)
        elif not trained.exists():
            source.evaluate_best = lambda: None
            source.train(argparse.Namespace(batch_size=args.batch, workers=args.workers, accum_steps=2,
                                            epochs=args.epochs, patience=8, lr=1.5e-4,
                                            resume=source.LAST.exists(), stop_after_epoch=None))
            save_json({"checkpoint": source.BEST.name}, trained)
        if not args.weights_from:
            evaluate()
    elif kind == "yolo":
        yolo = source
        yolo.check_data()
        if args.weights_from:
            yolo.BEST_PT = args.weights_from
        elif not trained.exists():
            train_yolo(yolo)
            save_json({"checkpoint": yolo.BEST_PT.name}, trained)
        torch.cuda.empty_cache()
        if VARIANT == "train960":
            yolo.IMG_SIZE = 640
        yolo.evaluate()
        onoff.evaluate_model(name, onoff.infer_yolo())
        pixels = yolo.EVAL_DIR / "test_summary_common.csv"
    else:
        if not trained.exists():
            source.main()
            save_json({"checkpoint": source.BEST_PT.name}, trained)

        def check_pixel_miou(_name, matrix):
            import numpy as np
            reproduced = ref.calculate_metrics(matrix)[1]["mIoU"]
            np.testing.assert_allclose(reproduced, float(read_rows(pixels)[0]["mIoU"]), rtol=0, atol=1e-4)

        onoff.verify_pixel_miou = check_pixel_miou
        onoff.evaluate_model(name, onoff.infer_hybrid())
    pixel = read_rows(pixels)[0]
    scores = read_rows(folder / "onoff" / name / "onoff_test_summary_val_thresholds.csv")
    config = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    result = dict(model=name, train_images=config["counts"]["train"], test_images=config["counts"]["test"],
                  batch=args.batch, workers=args.workers,
                  img_size=args.img_size, epochs=args.epochs,
                  mIoU=float(pixel["mIoU"]), Dice=float(pixel["Dice"]),
                  macro_F1=sum(float(row["f1"]) for row in scores) / len(scores),
                  source_overlap=config["source_overlap"])
    if TRAIN_COUNT == 3918:
        result["variant"] = VARIANT
    if args.weights_from or VARIANT == "train960":
        result["inference_size"] = source.IMG_SIZE
    save_json(result, folder / "summary.json")
    print(f"[DONE] {folder / 'summary.json'}", flush=True)


def data_settings(args):
    from collections import Counter
    manifest = WORK / "manifest.csv"
    rows = read_rows(manifest)
    counts = Counter(row["split"] for row in rows)
    if counts != {"train": TRAIN_COUNT, "val": 40, "test": 40}:
        raise ValueError(f"데이터 개수가 참고 코드와 다릅니다: {counts}")
    source_counts = Counter(row["source_id"] for row in rows if row["split"] == "train")
    overlap = {split: {row["source_id"]: source_counts[row["source_id"]] for row in rows
                       if row["split"] == split and row["source_id"] in source_counts}
               for split in ("val", "test")}
    config = dict(batch=args.batch, workers=args.workers, img_size=args.img_size, epochs=args.epochs,
                  counts=dict(counts), source_overlap=overlap,
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    if TRAIN_COUNT == 3918:
        assert not any(overlap.values()), f"평가 영상과 학습 원천 ID 중복: {overlap}"
        for split in counts:
            names = {row["image"] for row in rows if row["split"] == split}
            paths = ref.list_images(ref.DATA_ROOT / "images" / split)
            assert {path.name for path in paths} == names, f"{split} 영상 목록 불일치"
            stems = {Path(name).stem for name in names}
            for kind, suffix in (("semantic_gt", "png"), ("labels", "txt")):
                files = (WORK / kind / split).glob(f"*.{suffix}")
                assert {path.stem for path in files} == stems, f"{split} {kind} 목록 불일치"
        config["variant"] = VARIANT
    return config


def worker(args, folder):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("기존 Practical_3 CUDA Python 환경으로 실행하세요.")
    ref, onoff, source = configure(args, folder)
    if TRAIN_COUNT == 3973:
        ref.verify_dataset_counts()
    config = data_settings(args)
    if args.weights_from:
        with args.weights_from.open("rb") as stream:
            config["weights_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        config["weights_from"] = str(args.weights_from)
    print(f"Input: {args.img_size}×{args.img_size}", flush=True)
    print(f"Max epochs: {args.epochs}", flush=True)
    if args.stage == "check":
        check_models(args, ref, source)
        print(f"[READY] {MODELS[args.model]}", flush=True)
        return
    settings = folder / "settings.json"
    if settings.exists():
        saved = json.loads(settings.read_text(encoding="utf-8"))
        saved.setdefault("img_size", 960)  # 옵션 추가 전의 실행은 항상 960이었다.
        saved.setdefault("epochs", 60)  # 이전 체크포인트에는 60에포크 스케줄이 저장돼 있다.
        if saved != config:
            raise ValueError("저장된 에포크·해상도·배치·워커·데이터 설정이 다릅니다. 새 --run 이름을 사용하세요.")
    if (folder / "summary.json").exists():
        print(f"[SKIP] {MODELS[args.model]} 시험 완료", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    save_json(config, settings)
    run_model(args, folder, ref, onoff, source)


def check_models(args, ref, source):
    from torch.utils.data import DataLoader

    kind = args.model
    if kind == "yolo":
        source.check_data()
        model = source.YOLO(str(YOLO_BASE)).model
    elif kind == "hybrid":
        source.verify_dataset()
        model = source.build_model()
    elif kind == "unet":
        source.verify_data()
        model = source.build_model(pretrained=True)
    else:
        model = ref.build_deeplab() if kind == "deeplab" else ref.build_segformer()
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}")
    if kind != "yolo":
        dataset = source.HybridTrainDataset("train") if kind == "hybrid" else ref.ConcreteDataset("train", training=True)
        loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, drop_last=True)
        sample = next(iter(loader))
        images = sample[0] if kind == "hybrid" else sample["image"]
        if tuple(images.shape[-2:]) != (args.img_size, args.img_size):
            raise RuntimeError(f"데이터 로더 입력 크기 불일치: {tuple(images.shape)}")
        print(f"DataLoader: workers={args.workers}, batch_shape={tuple(images.shape)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run"))
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--run", default="reference-3973")
    parser.add_argument("--weights-from", type=Path, help="학습 없이 평가할 체크포인트의 절대 경로")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE,
                        help=f"정사각형 입력의 한 변 픽셀 수 (기본 {DEFAULT_IMG_SIZE}, 32의 배수)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help=f"모델별 최대 학습 에포크 (기본 {DEFAULT_EPOCHS})")
    args = parser.parse_args()
    if args.weights_from and args.model not in ("unet", "yolo", "segformer"):
        parser.error("--weights-from은 단일 U-Net++, YOLO 또는 SegFormer 평가에 사용합니다.")
    if args.epochs < 1:
        parser.error("--epochs는 1 이상이어야 합니다.")
    if args.img_size < 32 or args.img_size % 32 != 0:
        parser.error("--img-size는 32 이상의 32의 배수로 지정하세요.")
    if Path(args.run).name != args.run or args.run in (".", "..") or args.batch < 1 or args.workers < 0:
        parser.error("단일 실행 폴더 이름, 양수 배치, 0 이상의 워커를 지정하세요.")
    root = HERE / "runs" / args.run
    if args.model != "all":
        worker(args, Path(os.path.relpath(root / MODELS[args.model])))
        return
    for model in MODELS:
        command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), args.stage,
                   "--model", model, "--run", args.run, "--batch", str(args.batch),
                   "--workers", str(args.workers), "--img-size", str(args.img_size),
                   "--epochs", str(args.epochs)]
        subprocess.run(command, check=True)
    if args.stage == "run":
        results = [json.loads((root / n / "summary.json").read_text(encoding="utf-8")) for n in MODELS.values()]
        save_json(results, root / "summary.json")
        print(f"[ALL DONE] {root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n중단했습니다. 같은 실행 명령으로 마지막 체크포인트부터 재개합니다.", flush=True)
        raise SystemExit(130)
