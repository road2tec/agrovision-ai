"""Mixed Local Channel Attention (MLCA) and the C2f-ML block.

MLCA (Wan et al., 2023) mixes a *local* (spatially pooled to LxL) and a *global* (1x1) channel
descriptor, runs a light 1-D conv (ECA-style kernel size) over each, fuses the two sigmoid attention
maps with `local_weight`, expands the result back to the feature-map size and rescales the input.
C2f-ML = YOLOv8 C2f where every bottleneck is followed by MLCA.
"""
import math

import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.block import C2f
from ultralytics.nn.modules.conv import Conv


class MLCA(nn.Module):
    def __init__(self, channels: int, local_size: int = 5, gamma: int = 2, b: int = 1, local_weight: float = 0.5):
        super().__init__()
        self.local_size, self.local_weight = local_size, local_weight
        t = int(abs(math.log2(channels) + b) / gamma)  # ECA adaptive kernel size
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, k, padding=(k - 1) // 2, bias=False)        # global branch
        self.conv_local = nn.Conv1d(1, 1, k, padding=(k - 1) // 2, bias=False)  # local branch
        self.local_pool = nn.AdaptiveAvgPool2d(local_size)  # local average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)          # global average pooling

    def forward(self, x):
        b, c, h, w = x.shape
        ls = self.local_size
        local = self.local_pool(x)                      # (b,c,L,L)
        glob = self.global_pool(local)                  # (b,c,1,1)
        t_local = local.flatten(2).transpose(1, 2).reshape(b, 1, -1)   # (b,1,L*L*c)
        t_glob = glob.flatten(2).transpose(1, 2)                         # (b,1,c)
        y_local = self.conv_local(t_local).reshape(b, ls * ls, c).transpose(1, 2).reshape(b, c, ls, ls)
        y_glob = self.conv(t_glob).transpose(1, 2).unsqueeze(-1)         # (b,c,1,1)
        att = y_glob.sigmoid() * (1 - self.local_weight) + y_local.sigmoid() * self.local_weight  # -> (b,c,L,L)
        att = F.interpolate(att, size=(h, w), mode="nearest")           # expand back to feature size
        return x * att


class MLBottleneck(nn.Module):
    """Bottleneck (3x3,3x3) + MLCA attention, optional residual."""

    def __init__(self, c1, c2, shortcut=True, g=1):
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 1)
        self.cv2 = Conv(c2, c2, 3, 1, g=g)
        self.att = MLCA(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.att(self.cv2(self.cv1(x)))
        return x + y if self.add else y


class C2f_ML(C2f):
    """C2f with MLCA-augmented bottlenecks (same cv1/cv2 names as C2f -> COCO weights transfer)."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(MLBottleneck(self.c, self.c, shortcut, g) for _ in range(n))
