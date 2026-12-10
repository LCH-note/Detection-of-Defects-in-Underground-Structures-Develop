"""Hybrid Segmentor의 다섯 특징 맵을 고정하고 기존 1×1 분류층을 다시 적합한다."""
import json
import shutil

import torch
from torch.nn import functional as F

from data import RUNS
from train import CHECKPOINTS, cache, batch, model_for


@torch.no_grad()
def features(model, split):
    data = cache(split)
    maps, targets = [], []
    # 픽셀 표본은 두 축에서 네 칸씩 떨어진 격자점으로 고정한다.
    for start in range(0, len(data), 2):
        x, y = batch([[item[0]] for item in data], range(start, min(start+2, len(data))), False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            side = model(x)
        maps.append(side[:, :, ::4, ::4].float().permute(0, 2, 3, 1).reshape(-1, 5))
        targets.append(y[:, ::4, ::4].flatten())
    return torch.cat(maps), torch.cat(targets)


def refit():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    path = CHECKPOINTS / "hybrid.pt"
    model = model_for("hybrid")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval().cuda()
    head = model.fusion
    model.fusion = torch.nn.Identity()
    train, y = features(model, "train")
    val, truth = features(model, "val")
    print("training pixels", y.shape[0], flush=True)
    weights = torch.bincount(y).float().rsqrt()
    optimizer = torch.optim.Adam(head.parameters(), lr=0.04)
    best, history = -1., []
    for step in range(601):
        if step % 50 == 0:
            with torch.no_grad():
                pred = F.linear(val, head.weight.flatten(1), head.bias).argmax(1)
                cm = torch.bincount(4*truth+pred, minlength=16).reshape(4, 4).cpu()
                tp = cm.diag()
                score = float((tp / (cm.sum(0) + cm.sum(1) - tp))[1:].mean())
                history.append(dict(step=step, val_mIoU=score))
                if score > best:
                    best = score
                    best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
        if step < 600:
            index = torch.randint(len(y), (65536,), device="cuda")
            logits = F.linear(train[index], head.weight.flatten(1), head.bias)
            loss = F.cross_entropy(logits, y[index], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    head.load_state_dict(best_state)
    model.fusion = head
    shutil.copyfile(path, CHECKPOINTS / "hybrid_initial.pt")
    torch.save(model.state_dict(), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    (RUNS / "hybrid/refit.json").write_text(json.dumps(history, indent=2))
    print(history, flush=True)


if __name__ == "__main__":
    refit()
