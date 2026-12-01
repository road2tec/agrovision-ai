"""LAMP (Layer-Adaptive Magnitude-based Pruning) STRUCTURED channel pruning with Torch-Pruning.

Channels are physically removed (dependency-graph aware), so parameters/FLOPs really shrink - weights are NOT merely
zeroed. LAMP score of a channel = its squared L2 norm divided by the sum of squared norms of all channels with an equal
or larger norm in the same layer (Lee et al., 2021), which makes scores comparable across layers for global pruning.

    python -m research.pruning.lamp_prune --weights runs/mld/weights/best.pt --ratio 0.2 --out runs/mld_pruned20.pt

The pruned model must be fine-tuned afterwards (see research/distillation/kd.py).
"""
import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def count(model, imgsz=640):
    from ultralytics.utils.torch_utils import get_flops
    params = sum(p.numel() for p in model.parameters())
    try:
        fl = get_flops(model, imgsz)
    except Exception:
        fl = None
    return params, fl


def lamp_prune(model: nn.Module, ratio: float = 0.2, imgsz: int = 640, ignore_head: bool = True):
    import torch_pruning as tp
    model = deepcopy(model).float().cpu().eval()
    for p in model.parameters():
        p.requires_grad_(True)
    head = model.model[-1]
    ignored = []
    if ignore_head:                        # DCNv2 / prediction convs: keep intact (output channel counts are fixed by nc/reg_max)
        ignored += [m for m in head.modules() if isinstance(m, nn.Module)]
    example = torch.randn(1, 3, imgsz, imgsz)
    imp = tp.importance.LAMPImportance(p=2)
    pruner = tp.pruner.BasePruner(
        model, example, importance=imp, global_pruning=True, pruning_ratio=ratio, ignored_layers=ignored,
        round_to=8, isomorphic=False)
    before = count(model, imgsz)
    pruner.step()
    after = count(model, imgsz)
    return model, before, after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import research.custom_modules  # noqa: F401
    from ultralytics import YOLO
    y = YOLO(a.weights)
    pruned, (p0, f0), (p1, f1) = lamp_prune(y.model, a.ratio, a.imgsz)
    with torch.no_grad():
        pruned.eval()(torch.randn(1, 3, a.imgsz, a.imgsz))   # sanity forward
    ckpt = {"model": pruned.half(), "train_args": {}, "date": None, "version": "pruned"}
    torch.save(ckpt, a.out)
    print(f"params {p0:,} -> {p1:,} ({(1 - p1 / p0) * 100:.1f}% fewer); GFLOPs {f0} -> {f1}")


if __name__ == "__main__":
    main()
