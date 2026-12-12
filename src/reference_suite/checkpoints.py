"""참고 코드의 DeepLabv3+와 SegFormer-B2 학습에 에포크 재개를 추가한다."""
import random
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def save_file(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def train(ref, kind, name, folder, batch, workers, builder):
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / "last.pt"
    best = folder / "best.pt"
    variant = os.environ.get("REFERENCE_SUITE_VARIANT", "baseline")
    final_epoch = ref.EPOCHS
    if variant == "representative":
        from ablation import result_folder
        baseline_history = pd.read_csv(result_folder("baseline", kind) / "history.csv")
        final_epoch = int(baseline_history["epoch"].max())
        matched_epoch = int(baseline_history.loc[baseline_history["val_mIoU"].idxmax(), "epoch"])
    state = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    if state is not None:
        pd.DataFrame(state["history"]).to_csv(folder / "history.csv", index=False, encoding="utf-8-sig")
        if state["epoch"] >= final_epoch or (variant != "representative" and state["bad_epochs"] >= ref.PATIENCE):
            return best
    ref.set_seed(ref.SEED)
    lr = ref.DEEPLAB_LR if kind == "deeplab" else ref.SEGFORMER_LR
    model = builder().to(ref.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=ref.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, ref.EPOCHS, eta_min=lr * 0.01)
    scaler = torch.amp.GradScaler("cuda")
    first, best_miou, bad_epochs, history = 1, -1.0, 0, []
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        first, best_miou = state["epoch"] + 1, state["best_miou"]
        bad_epochs, history = state["bad_epochs"], state["history"]
        restore_rng(state["rng"])
        del state
        print(f"[Resume] {name} epoch {first}", flush=True)
    dataset = ref.ConcreteDataset("train", training=True)
    if variant == "representative":
        from priority import representative_images
        dataset.images = representative_images(dataset.images, ref.DATA_ROOT / "manifest.csv", folder)
    train_data = DataLoader(dataset, batch_size=batch, shuffle=True,
                            num_workers=workers, pin_memory=True, persistent_workers=bool(workers),
                            drop_last=True)
    valid_data = DataLoader(ref.ConcreteDataset("val"), batch_size=1, num_workers=workers,
                            pin_memory=True, persistent_workers=bool(workers))
    pooled_norms = []
    if kind == "deeplab" and batch == 1:
        from segmentation_models_pytorch.decoders.deeplabv3.decoder import ASPPPooling

        pooled_norms = [layer[2] for layer in model.decoder.modules() if isinstance(layer, ASPPPooling)]
    updates = history[-1]["updates"] if variant == "steps" and history else 0
    for epoch in range(first, final_epoch + 1):
        model.train()
        # 전역 평균 풀링 뒤 1×1 특징에는 단일 샘플의 배치 통계를 사용할 수 없다.
        for layer in pooled_norms:
            layer.eval()
        losses = []
        for step, sample in enumerate(train_data, 1):
            images = sample["image"].to(ref.DEVICE, non_blocking=True)
            masks = sample["mask"].to(ref.DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = ref.forward_model(model, images, kind)
                loss = ref.segmentation_loss(logits, masks)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {loss.item()}")
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale() if variant == "steps" else None
            scaler.step(optimizer)
            scaler.update()
            if variant == "steps" and scaler.get_scale() >= old_scale:
                from priority import SNAPSHOTS, validate_snapshot
                updates += 1
                if updates in SNAPSHOTS:
                    validate_snapshot(ref, model, valid_data.dataset, folder, updates)
            losses.append(loss.item())
            if step % 200 == 0:
                print(f"{name} epoch={epoch}/{ref.EPOCHS} step={step}/{len(train_data)} "
                      f"loss={np.mean(losses[-200:]):.5f}", flush=True)
        scheduler.step()
        miou = ref.validate(model, valid_data, kind)
        if variant == "representative" and epoch == matched_epoch:
            save_file(dict(model=model.state_dict(), epoch=epoch, best_mIoU=miou), folder / "matched.pt")
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_mIoU=miou,
                            lr=optimizer.param_groups[0]["lr"], batch=batch))
        if variant == "steps":
            history[-1]["updates"] = updates
        if miou > best_miou:
            best_miou, bad_epochs = miou, 0
            save_file(dict(model=model.state_dict(), epoch=epoch, best_mIoU=miou), best)
        else:
            bad_epochs += 1
        save_file(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                       best_miou=best_miou, bad_epochs=bad_epochs, history=history, rng=rng_state()), last)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False, encoding="utf-8-sig")
        print(f"[Checkpoint] {name} epoch={epoch} val_mIoU={miou:.5f}", flush=True)
        if variant != "representative" and bad_epochs >= ref.PATIENCE:
            break
    return best
