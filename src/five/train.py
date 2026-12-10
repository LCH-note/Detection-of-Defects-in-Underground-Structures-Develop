"""네 의미 분할 모델을 동일한 영상 목록에서 독립적으로 미세 조정한다."""
import argparse
import csv
import json
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from data import HERE, RUNS, WORK, manifest

sys.path.insert(0, str(HERE / ".runtime/packages"))
WEIGHTS = HERE / ".runtime/weights"
CHECKPOINTS = HERE / "checkpoints"
SIZE = (512, 288)
cv2.setNumThreads(1)


def model_for(name):
    if name == "segformer":
        from transformers import SegformerForSemanticSegmentation
        return SegformerForSemanticSegmentation.from_pretrained(
            WEIGHTS, num_labels=4, id2label=dict(enumerate(("background", "crack", "efflorescence", "spall"))),
            ignore_mismatched_sizes=True, local_files_only=True)
    if name == "hybrid":
        from hybrid import HybridSegmentor
        return HybridSegmentor(WEIGHTS / "resnet50.pth")
    import segmentation_models_pytorch as smp
    encoder, constructor = {"unet": ("resnet34", smp.UnetPlusPlus),
                            "deeplab": ("resnet50", smp.DeepLabV3Plus)}[name]
    model = constructor(encoder_name=encoder, encoder_weights=None, classes=4)
    state = torch.load(WEIGHTS / f"{encoder}.pth", map_location="cpu", weights_only=True)
    model.encoder.load_state_dict({k: v for k, v in state.items() if not k.startswith("fc.")})
    return model


def logits(model, images):
    out = model(images)
    if hasattr(out, "logits"):
        return F.interpolate(out.logits, images.shape[-2:], mode="bilinear", align_corners=False)
    return out


def load_example(split, stem):
    image = cv2.imdecode(np.fromfile(WORK / "images" / split / f"{stem}.jpg", np.uint8), cv2.IMREAD_COLOR)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for line in (WORK / "labels" / split / f"{stem}.txt").read_text().splitlines():
        parts = line.split()
        xy = np.array(parts[1:], float).reshape(-1, 2) * image.shape[1::-1]
        points = np.clip(xy, 0, np.array(image.shape[1::-1])-1).astype(np.int32)
        cv2.fillPoly(mask, [points], int(parts[0])+1)
    return image, mask


def cache(split):
    records = []
    for stem in manifest(split):
        im, mask = load_example(split, stem)
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        # 같은 장면에서 전체 영상과 실제 시험 축척의 국소 패치를 모두 학습한다.
        views = []
        for size in ([SIZE, (960, 540)] if split == "train" else [SIZE]):
            x = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            y = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
            views.append((x, y, np.argwhere(y[::8, ::8] != 0) * 8))
        records.append(views)
    return records


def batch(records, indices, training):
    images, masks = [], []
    w, h = SIZE
    for idx in indices:
        views = records[idx]
        x, y, coords = random.choice(views)
        if x.shape[1] > w:
            cy, cx = random.choice(coords)
            left = int(np.clip(cx - random.randrange(w), 0, x.shape[1]-w))
            top = int(np.clip(cy - random.randrange(h), 0, x.shape[0]-h))
            x, y = x[top:top+h, left:left+w], y[top:top+h, left:left+w]
        if training and random.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        images.append(x)
        masks.append(y)
    x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
    if training:
        x = (x * (0.85 + 0.3 * torch.rand(len(images), 1, 1, 1, device="cuda"))).clamp(0, 1)
    return normalize(x), torch.from_numpy(np.stack(masks)).cuda().long()


def normalize(x):
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


def loss_fn(output, y):
    weights = output.new_tensor([0.25, 1.5, 1., 1.])
    ce = F.cross_entropy(output, y, weight=weights)
    p = output.softmax(1)[:, 1:]
    targets = F.one_hot(y, 4).permute(0, 3, 1, 2)[:, 1:].float()
    axes = (0, 2, 3)
    dice = (2 * (p * targets).sum(axes) + 1) / ((p + targets).sum(axes) + 1)
    return ce + 1 - dice.mean()


@torch.no_grad()
def validate(model, val, bs):
    model.eval()
    matrix = np.zeros((4, 4), np.int64)
    for start in range(0, len(val), bs):
        x, y = batch(val, range(start, min(start+bs, len(val))), False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = logits(model, x).argmax(1)
        matrix += np.bincount((4*y+pred).cpu().numpy().ravel(), minlength=16).reshape(4, 4)
    tp = np.diag(matrix)
    return float((tp / (matrix.sum(0) + matrix.sum(1) - tp))[1:].mean())


def train(name):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    bs = {"hybrid": 2, "segformer": 6, "deeplab": 8, "unet": 6}[name]
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    model = model_for(name).cuda()
    print(name, "parameters", sum(p.numel() for p in model.parameters()), flush=True)
    train_set, val = cache("train"), cache("val")
    base, head = [], []
    for key, p in model.named_parameters():
        (base if key.startswith(("encoder.", "segformer.", "cnn.")) else head).append(p)
    lr = 0.0003 if name in ("segformer", "hybrid") else 0.001
    optimizer = torch.optim.AdamW([{"params": base, "lr": 0.00006},
                                   {"params": head, "lr": lr}], weight_decay=0.0005, fused=True)
    epochs = 24
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.000005)
    best, best_epoch = -1, 0
    order = list(range(len(train_set)))
    with (out / "history.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "loss", "val_mIoU", "seconds"])
        for epoch in range(1, epochs+1):
            started = time.monotonic()
            random.shuffle(order)
            model.train()
            losses = []
            for start in range(0, len(order), bs):
                x, y = batch(train_set, order[start:start+bs], True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = logits(model, x)
                loss = loss_fn(output.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
                losses.append(loss.detach())
            scheduler.step()
            score = validate(model, val, bs)
            row = [epoch, torch.stack(losses).mean().item(), score, round(time.monotonic()-started, 2)]
            assert np.isfinite(row).all()
            writer.writerow(row)
            stream.flush()
            print(name, row, flush=True)
            if score > best:
                best, best_epoch = score, epoch
                path = CHECKPOINTS / f"{name}.pt"
                torch.save(model.state_dict(), path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
            if epoch - best_epoch >= 6:
                break
    metadata = dict(model=name, best_epoch=best_epoch, epochs=epoch, val_mIoU=best,
                    train_images=len(order), validation_images=len(val), batch_size=bs,
                    seed=42, input_size=SIZE, learning_rates=[0.00006, lr])
    (out / "training.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["segformer", "unet", "deeplab", "hybrid"])
    train(parser.parse_args().name)
