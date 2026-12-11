"""Windows 경로와 GPU 메모리에 맞춰 Hybrid 참고 구현을 불러온다."""
from functools import partial
import os
from pathlib import Path

from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from ablation import augment_image
from checkpoints import restore_rng, rng_state, save_file

REFERENCE = Path(__file__).resolve().parents[2] / "실행실습/실험코드_참고용"
source = REFERENCE / "04_hybrid_segmentor_960.py"
code = source.read_text(encoding="utf-8")
code = code.replace('ROOT = Path("/home/dilab/Desktop/gunsul")', 'ROOT = Path(".")')
code = code.replace("OUT_DIR.mkdir(\n    parents=True,\n    exist_ok=True,\n)", "")
code = code.replace("torch.save(", "save_file(").replace("map_location=DEVICE", 'map_location="cpu"')
code = code.replace('"960x960 | Stable Resume]"', 'f"{IMG_SIZE}x{IMG_SIZE} | Stable Resume]"')
code = code.replace('"[960x960 forward sanity test]"', 'f"[{IMG_SIZE}x{IMG_SIZE} forward sanity test]"')
code = code.replace('"960x960 4-class forward test: OK"', 'f"{IMG_SIZE}x{IMG_SIZE} 4-class forward test: OK"')
DATA_FOLDER = os.environ.get("REFERENCE_SUITE_DATA", "work")
if DATA_FOLDER == "work-3918":
    code = code.replace('"train": 3973', '"train": 3918')
if os.environ.get("REFERENCE_SUITE_VARIANT") == "augment":
    transform = "        (\n            image_lb,\n            mask_lb,\n            _,"
    assert code.count(transform) == 1
    code = code.replace(transform, '        if self.split == "train":\n'
                                   "            image_rgb = augment_image(image_rgb)\n" + transform)
exec(compile(code, str(source), "exec"))

IMG_SIZE = int(os.environ.get("REFERENCE_SUITE_IMG_SIZE", IMG_SIZE))
DATA_ROOT = Path(DATA_FOLDER)
SEMANTIC_ROOT = DATA_ROOT / "semantic_gt"
HYBRID_DIR = REFERENCE / "Hybrid-Segmentor"
original_builder = build_model
original_checkpoint = make_checkpoint


def memory_efficient_attention(forward, *args, **kwargs):
    # 원본이 버리던 attention 가중치 행렬은 생성하지 않는다.
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
        return forward(*args, **kwargs, need_weights=False)


def build_model():
    model = original_builder()
    for _, layers in model.mix_transformer.stages:
        for attention, ffn in layers:
            attention.attention.forward = partial(memory_efficient_attention, attention.attention.forward)
            for part in (attention, ffn):
                part.forward = partial(recompute_forward, part.forward)
    return model


def recompute_forward(forward, x):
    if torch.is_grad_enabled():
        return checkpoint(forward, x, use_reentrant=False)
    return forward(x)


def configure(folder, batch, workers, img_size):
    global OUT_DIR, BEST_PT, LAST_PT, HISTORY_CSV, TEST_CLASS_CSV, TEST_SUMMARY_CSV, TEST_CM_CSV
    global TEST_PRED_DIR, BATCH_SIZE, NUM_WORKERS, IMG_SIZE
    OUT_DIR = folder
    BEST_PT, LAST_PT, HISTORY_CSV = (folder / f for f in ("best.pt", "last.pt", "history.csv"))
    TEST_CLASS_CSV, TEST_SUMMARY_CSV, TEST_CM_CSV = (
        folder / f for f in ("test_class_metrics.csv", "test_summary.csv", "test_confusion_matrix.csv"))
    TEST_PRED_DIR = folder / "test_pred_semantic_masks"
    BATCH_SIZE, NUM_WORKERS = batch, workers
    IMG_SIZE = img_size


def resume_if_available(model, optimizer, scheduler):
    if not LAST_PT.exists():
        return 1, -1.0, 0
    state = torch.load(LAST_PT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    restore_rng(state["rng"])
    epoch, bad = state["epoch"] + 1, state["bad_epochs"]
    print(f"[Resume] Hybrid epoch {epoch}", flush=True)
    return (EPOCHS + 1 if bad >= PATIENCE else epoch), state["best_val_mIoU"], bad


def make_checkpoint(*args):
    return dict(original_checkpoint(*args), rng=rng_state())
