"""MPDIoU loss (Ma & Xu, 2023): IoU - d1^2/(w^2+h^2) - d2^2/(w^2+h^2),
d1 = top-left corner distance, d2 = bottom-right corner distance, (w,h) = input image size."""
import torch
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.tal import bbox2dist


def mpdiou(b1, b2, img_w, img_h, eps=1e-7):
    """b1,b2: (N,4) xyxy in *pixels*. Returns MPDIoU in (-1,1]."""
    b1x1, b1y1, b1x2, b1y2 = b1.unbind(-1)
    b2x1, b2y1, b2x2, b2y2 = b2.unbind(-1)
    inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * \
            (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
    a1 = (b1x2 - b1x1).clamp(0) * (b1y2 - b1y1).clamp(0)
    a2 = (b2x2 - b2x1).clamp(0) * (b2y2 - b2y1).clamp(0)
    iou = inter / (a1 + a2 - inter + eps)
    d1 = (b1x1 - b2x1) ** 2 + (b1y1 - b2y1) ** 2
    d2 = (b1x2 - b2x2) ** 2 + (b1y2 - b2y2) ** 2
    norm = img_w ** 2 + img_h ** 2
    return iou - d1 / norm - d2 / norm


class MPDIoUBboxLoss(BboxLoss):
    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum,
                fg_mask, imgsz, stride):
        fg = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg].sum(-1, keepdim=True)
        s = stride.reshape(-1, 1)[fg[1]]  # stride is per-anchor (N,1); fg = (batch_idx, anchor_idx)
        pb, tb = pred_bboxes[fg] * s, target_bboxes[fg] * s        # grid units -> pixels
        m = mpdiou(pb, tb, float(imgsz[1]), float(imgsz[0]))
        loss_iou = ((1.0 - m).unsqueeze(-1) * weight).sum() / target_scores_sum
        target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
        loss_dfl = self.dfl_loss(pred_dist[fg].view(-1, self.dfl_loss.reg_max), target_ltrb[fg]) * weight
        return loss_iou, loss_dfl.sum() / target_scores_sum


class MLDLoss(v8DetectionLoss):
    """v8 detection loss with CIoU swapped for MPDIoU."""

    def __init__(self, model, tal_topk=10, **kw):
        super().__init__(model, tal_topk, **kw)
        self.bbox_loss = MPDIoUBboxLoss(self.reg_max).to(self.device)
