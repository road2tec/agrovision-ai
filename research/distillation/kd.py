"""Knowledge distillation: unpruned teacher -> LAMP-pruned student, plus fine-tuning with ground truth.

Loss = L_det(student, ground truth)  (MPDIoU + DFL + BCE, "hard targets")
     + alpha_cls * T^2 * BCE(sigmoid(s_cls/T), sigmoid(t_cls/T))            (soft class targets, temperature T)
     + alpha_box * T^2 * KL(softmax(t_dfl/T) || softmax(s_dfl/T))           (soft box-distribution targets)
Teacher and student share strides/anchors (same input, same P3/P4/P5 head layout), so outputs are aligned 1:1.
KD terms are weighted by the teacher's max class confidence so background anchors do not dominate.

    python -m research.distillation.kd --teacher runs/mld/weights/best.pt --student runs/mld_pruned20.pt \
        --data dataset/data.yaml --epochs 10 --name mld_student
"""
import argparse
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class DistillLoss:
    def __init__(self, student, teacher, base_loss_cls, T=2.0, a_cls=1.0, a_box=0.5):
        self.base = base_loss_cls(student)
        self.teacher, self.T, self.a_cls, self.a_box = teacher.eval(), T, a_cls, a_box
        self.reg_max = student.model[-1].reg_max
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def __getattr__(self, k):                       # delegate attributes (hyp, device, ...) to the base loss
        return getattr(self.__dict__["base"], k)

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        with torch.no_grad():
            tp_ = self.teacher(batch["img"])
            tp_ = tp_["one2many"] if "one2many" in tp_ else tp_
        s, T = preds, self.T
        t_cls, s_cls = tp_["scores"], s["scores"]                       # (B,nc,N)
        w = t_cls.sigmoid().amax(1, keepdim=True)                        # teacher confidence per anchor (B,1,N)
        kd_cls = (F.binary_cross_entropy_with_logits(s_cls / T, (t_cls / T).sigmoid(), reduction="none") * w).sum() / w.sum().clamp(min=1)
        B, _, N = s["boxes"].shape
        sb = (s["boxes"] / T).view(B, 4, self.reg_max, N).permute(0, 1, 3, 2).reshape(-1, self.reg_max)
        tb = (tp_["boxes"] / T).view(B, 4, self.reg_max, N).permute(0, 1, 3, 2).reshape(-1, self.reg_max)
        kl = F.kl_div(F.log_softmax(sb, -1), F.softmax(tb, -1), reduction="none").sum(-1).view(B, 4, N)
        kd_box = (kl.mean(1, keepdim=True) * w).sum() / w.sum().clamp(min=1)
        kd = (self.a_cls * kd_cls + self.a_box * kd_box) * T * T * B       # B: loss is batch-scaled in ultralytics
        return loss + kd, torch.cat([items, kd.detach().view(1)])[: len(items)]


def make_trainer(student_ckpt: str, teacher_ckpt: str, T=2.0):
    import research.custom_modules  # noqa: F401
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint
    from research.custom_modules.mpdiou import MLDLoss

    class KDTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            m, _ = load_checkpoint(student_ckpt)
            m = deepcopy(m).float()
            m.nc, m.names = self.data["nc"], self.data["names"]
            m.args = self.args
            for p in m.parameters():
                p.requires_grad_(True)
            teacher, _ = load_checkpoint(teacher_ckpt)
            self._teacher = teacher.float().eval()
            base = MLDLoss if type(m).__name__ == "MLDModel" else None
            if base is None:
                from ultralytics.utils.loss import v8DetectionLoss as base
            m.init_criterion = lambda: DistillLoss(m, self._teacher.to(self.device), base, T=T)
            return m

        def setup_model(self):
            self.model = self.get_model()
            return None

    return KDTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--data", default=str(ROOT / "dataset" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="student")
    ap.add_argument("--T", type=float, default=2.0)
    a = ap.parse_args()
    Trainer = make_trainer(a.student, a.teacher, a.T)
    Trainer(overrides=dict(model=a.student, data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device="cpu",
                           workers=2, project=str(ROOT / "runs"), name=a.name, exist_ok=True, optimizer="SGD", lr0=0.003,
                           cache="ram", seed=0, amp=False)).train()


if __name__ == "__main__":
    main()
