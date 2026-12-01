"""YOLOv8-MLD detection model (C2f-ML backbone + ML-BiFPN neck + TDADH head + MPDIoU loss) for Ultralytics."""
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import initialize_weights

from .bifpn import MLBody
from .mpdiou import MLDLoss
from .tdadh import TDADH

DEFAULT_CFG = Path(__file__).resolve().parents[1] / "yolov8_mld.yaml"


def _tag(m, f, i):
    m.f, m.i, m.type = f, i, type(m).__name__
    m.np = sum(p.numel() for p in m.parameters())
    return m


class MLDModel(DetectionModel):
    def __init__(self, cfg=DEFAULT_CFG, ch=3, nc=None, verbose=True):
        super(DetectionModel, self).__init__()  # BaseModel.__init__ (skip YAML-parsing DetectionModel.__init__)
        cfg = deepcopy(cfg) if isinstance(cfg, dict) else yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
        scale = cfg.get("scale") or "n"
        depth_m, width_m, max_ch = cfg["scales"][scale]
        base_w, base_d = cfg["base_width"], cfg["base_depth"]
        width = tuple(max(8, int(-(-min(w, max_ch) * width_m // 8) * 8)) for w in base_w)  # ceil to multiple of 8
        depth = tuple(max(round(d * depth_m), 1) for d in base_d)
        if nc and nc != cfg["nc"]:
            cfg["nc"] = nc
        cfg["scale"], cfg["channels"] = scale, ch
        self.yaml = cfg
        body = MLBody(ch, width, depth, neck_depth=cfg.get("neck_depth", 1))
        head = TDADH(cfg["nc"], hidc=cfg.get("head_channels", width[2]), ch=body.out_ch)
        self.model = nn.Sequential(_tag(body, -1, 0), _tag(head, -1, 1))
        self.save = []
        self.names = {i: f"{i}" for i in range(cfg["nc"])}
        self.inplace = cfg.get("inplace", True)

        s = 256
        head.inplace = self.inplace
        self.model.eval()
        head.training = True
        with torch.no_grad():
            feats = self.forward(torch.zeros(1, ch, s, s))["feats"]
        head.stride = torch.tensor([s / f.shape[-2] for f in feats])
        self.stride = head.stride
        self.model.train()
        head.bias_init()
        initialize_weights(self)
        if verbose:
            self.info()

    def init_criterion(self):
        return MLDLoss(self)

    def load(self, weights, verbose=True):
        """Transfer matching tensors. Accepts an MLD checkpoint or a COCO YOLOv8 checkpoint
        (backbone layers 0-9 map onto `model.0.stem.*`)."""
        model = (weights.get("ema") or weights["model"]) if isinstance(weights, dict) else weights
        sd = model.float().state_dict()
        mine = self.state_dict()
        moved, loaded = {}, 0
        for k, v in sd.items():
            k2 = k
            parts = k.split(".")
            if k not in mine and parts[0] == "model" and parts[1].isdigit() and int(parts[1]) < 10:
                k2 = "model.0.stem." + ".".join(parts[1:])      # COCO YOLOv8 backbone layer i -> stem[i]
            if k2 in mine and mine[k2].shape == v.shape:
                moved[k2] = v
                loaded += 1
        self.load_state_dict(moved, strict=False)
        if verbose:
            LOGGER.info(f"Transferred {loaded}/{len(mine)} items from pretrained weights")


class MLDTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = MLDModel(cfg or DEFAULT_CFG, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose)
        model = self.set_model_names_for_load(model) if hasattr(self, "set_model_names_for_load") else model
        if weights is not None:
            model.load(weights)
        return model


def build_mld(scale="n", nc=2, weights=None):
    cfg = yaml.safe_load(DEFAULT_CFG.read_text(encoding="utf-8"))
    cfg["scale"] = scale
    m = MLDModel(cfg, nc=nc, verbose=False)
    if weights:
        m.load(torch.load(weights, map_location="cpu", weights_only=False))
    return m
