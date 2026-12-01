"""ML-BiFPN: weighted bidirectional feature pyramid on P2..P5 with C2f-ML fusion blocks.

Fast-normalised fusion (EfficientDet): out = sum_i (relu(w_i)/(sum_j relu(w_j)+eps)) * x_i, with learnable w.
P2 (stride 4) is fused top-down into the P3 path and fed back via a stride-2 conv, giving the P3 detection
level the high-resolution cues needed for small weeds.
"""
import torch
import torch.nn as nn
from ultralytics.nn.modules.block import SPPF
from ultralytics.nn.modules.conv import Conv

from .mlca import C2f_ML


class BiFPNFuse(nn.Module):
    def __init__(self, c_in: list, c_out: int, n: int = 1, eps: float = 1e-4):
        super().__init__()
        self.align = nn.ModuleList(Conv(c, c_out, 1) if c != c_out else nn.Identity() for c in c_in)
        self.w = nn.Parameter(torch.ones(len(c_in)))
        self.eps = eps
        self.out = C2f_ML(c_out, c_out, n, shortcut=False)

    def forward(self, xs):
        w = torch.relu(self.w)
        w = w / (w.sum() + self.eps)
        y = sum(w[i] * a(x) for i, (a, x) in enumerate(zip(self.align, xs)))
        return self.out(y)


class MLBody(nn.Module):
    """YOLOv8 backbone (C2f-ML) + ML-BiFPN neck. Returns [P3, P4, P5] features.
    `stem` layer indices 0..9 match yolov8n.yaml backbone indices (enables COCO weight transfer)."""

    def __init__(self, ch=3, width=(16, 32, 64, 128, 256), depth=(1, 2, 2, 1), neck_depth=1):
        super().__init__()
        c1, c2, c3, c4, c5 = width
        d2, d3, d4, d5 = depth
        self.stem = nn.Sequential(
            Conv(ch, c1, 3, 2),                       # 0  P1/2
            Conv(c1, c2, 3, 2),                       # 1  P2/4
            C2f_ML(c2, c2, d2, True),                 # 2
            Conv(c2, c3, 3, 2),                       # 3  P3/8
            C2f_ML(c3, c3, d3, True),                 # 4
            Conv(c3, c4, 3, 2),                       # 5  P4/16
            C2f_ML(c4, c4, d4, True),                 # 6
            Conv(c4, c5, 3, 2),                       # 7  P5/32
            C2f_ML(c5, c5, d5, True),                 # 8
            SPPF(c5, c5, 5),                          # 9
        )
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        # top-down
        self.td4 = BiFPNFuse([c4, c5], c4, neck_depth)
        self.td3 = BiFPNFuse([c3, c4], c3, neck_depth)
        self.td2 = BiFPNFuse([c2, c3], c2, neck_depth)          # P2-P3 interaction
        # bottom-up
        self.down2 = Conv(c2, c3, 3, 2)
        self.bu3 = BiFPNFuse([c3, c3, c3], c3, neck_depth)
        self.down3 = Conv(c3, c4, 3, 2)
        self.bu4 = BiFPNFuse([c4, c4, c4], c4, neck_depth)
        self.down4 = Conv(c4, c5, 3, 2)
        self.bu5 = BiFPNFuse([c5, c5], c5, neck_depth)
        self.out_ch = (c3, c4, c5)

    def forward(self, x):
        s = self.stem
        p2 = s[2](s[1](s[0](x)))
        p3 = s[4](s[3](p2))
        p4 = s[6](s[5](p3))
        p5 = s[9](s[8](s[7](p4)))
        t4 = self.td4([p4, self.up(p5)])
        t3 = self.td3([p3, self.up(t4)])
        t2 = self.td2([p2, self.up(t3)])
        o3 = self.bu3([p3, t3, self.down2(t2)])
        o4 = self.bu4([p4, t4, self.down3(o3)])
        o5 = self.bu5([p5, self.down4(o4)])
        return [o3, o4, o5]
