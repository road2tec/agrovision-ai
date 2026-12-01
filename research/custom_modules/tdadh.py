"""TDADH: Task Dynamically Aligned Detection Head.

Per level: 1x1 stem -> *shared* conv tower (weights shared across P3/P4/P5, GroupNorm) -> stacked tower features ->
two task-decomposition (layer-attention) branches. Classification is gated by a spatial class-probability map;
localisation uses a DCNv2 (modulated deformable conv) whose offsets+mask are predicted from the shared features,
then a learnable per-level Scale on the DFL box logits. Inherits ultralytics Detect so decoding/DFL/NMS/export work.
"""
import math

import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d
from ultralytics.nn.modules.head import Detect


def conv_gn(c1, c2, k=3, s=1):
    return nn.Sequential(nn.Conv2d(c1, c2, k, s, k // 2, bias=False),
                         nn.GroupNorm(16 if c2 % 16 == 0 else 1, c2), nn.SiLU())


class Scale(nn.Module):
    def __init__(self, v=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(v)))

    def forward(self, x):
        return x * self.scale


class DCNv2(nn.Module):
    """Modulated deformable conv v2 (torchvision.ops.deform_conv2d; runs on CPU)."""

    def __init__(self, c1, c2, k=3):
        super().__init__()
        self.k = k
        self.weight = nn.Parameter(torch.empty(c2, c1, k, k))
        self.bias = nn.Parameter(torch.zeros(c2))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.norm = nn.GroupNorm(16 if c2 % 16 == 0 else 1, c2)
        self.act = nn.SiLU()

    def forward(self, x, offset, mask):
        y = deform_conv2d(x, offset, self.weight, self.bias, padding=self.k // 2, mask=mask)
        return self.act(self.norm(y))


class TaskDecomp(nn.Module):
    """Layer attention over the stacked tower features -> task-specific features."""

    def __init__(self, c, n_layers=2, red=4, out=None):
        super().__init__()
        self.n, self.c = n_layers, c
        out = out or c
        mid = max(c // red, 8)
        self.fc = nn.Sequential(nn.Conv2d(c * n_layers, mid, 1), nn.SiLU(), nn.Conv2d(mid, n_layers, 1))
        self.reduce = conv_gn(c * n_layers, out, 1)

    def forward(self, stack):
        b = stack.shape[0]
        w = self.fc(stack.mean((2, 3), keepdim=True)).sigmoid()                # (b,n,1,1)
        stack = (stack.view(b, self.n, self.c, *stack.shape[2:]) * w.unsqueeze(2)).flatten(1, 2)
        return self.reduce(stack)


class TDADH(Detect):
    def __init__(self, nc=80, hidc=128, ch=(), reg_max=16):
        super().__init__(nc=nc, reg_max=reg_max, ch=ch)
        h = hidc
        self.stems = nn.ModuleList(conv_gn(c, h, 1) for c in ch)
        self.shared = nn.ModuleList([conv_gn(h, h, 3), conv_gn(h, h, 3)])           # shared across levels
        hd = max(h // 2, 16)   # DCNv2 runs at half width: it dominates CPU cost (cost ~ in*out channels)
        self.cls_td, self.reg_td = TaskDecomp(h), TaskDecomp(h, out=hd)
        mid = max(h // 4, 8)
        self.cls_prob = nn.Sequential(nn.Conv2d(2 * h, mid, 1), nn.SiLU(), nn.Conv2d(mid, 1, 3, padding=1))
        self.offset_mask = nn.Conv2d(2 * h, 3 * 3 * 3, 3, padding=1)                  # 18 offsets + 9 mask
        self.dcn = DCNv2(hd, hd)
        # prediction convs reuse Detect's cv2/cv3 slots (box logits / class logits)
        self.cv2 = nn.ModuleList(nn.Conv2d(hd, 4 * reg_max, 1) for _ in ch)
        self.cv3 = nn.ModuleList(nn.Conv2d(h, nc, 1) for _ in ch)
        self.scales = nn.ModuleList(Scale(1.0) for _ in ch)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)

    def forward_head(self, x, box_head=None, cls_head=None):
        bs = x[0].shape[0]
        boxes, scores = [], []
        for i in range(self.nl):
            f = self.stems[i](x[i])
            f1 = self.shared[0](f)
            f2 = self.shared[1](f1)
            stack = torch.cat([f1, f2], 1)
            cls_feat = self.cls_td(stack) * self.cls_prob(stack).sigmoid()
            om = self.offset_mask(stack)
            offset, mask = om[:, :18], om[:, 18:].sigmoid()
            reg_feat = self.dcn(self.reg_td(stack), offset, mask)
            boxes.append(self.scales[i](self.cv2[i](reg_feat)).view(bs, 4 * self.reg_max, -1))
            scores.append(self.cv3[i](cls_feat).view(bs, self.nc, -1))
        return {"boxes": torch.cat(boxes, -1), "scores": torch.cat(scores, -1), "feats": x}

    def bias_init(self):
        for i, (a, b) in enumerate(zip(self.cv2, self.cv3)):
            a.bias.data[:] = 2.0
            b.bias.data[: self.nc] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)
