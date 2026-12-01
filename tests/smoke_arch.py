import sys, time, torch
sys.path.insert(0, ".")
from research.custom_modules import build_mld, mpdiou
from ultralytics import YOLO
m = build_mld("n", 2)
n = sum(p.numel() for p in m.parameters())
print("MLD-n params:", n, "head:", sum(p.numel() for p in m.model[1].parameters()))
base = YOLO("yolov8n.pt").model
print("YOLOv8n(COCO) params:", sum(p.numel() for p in base.parameters()))
m.load(base)  # transfer test
x = torch.randn(2, 3, 640, 640)
m.train(); t = time.time(); out = m(x); print("train out keys", list(out), out["boxes"].shape, out["scores"].shape, round(time.time()-t,2), "s")
# loss on synthetic batch
batch = {"batch_idx": torch.tensor([0., 0., 1.]), "cls": torch.tensor([[0.], [1.], [1.]]),
         "bboxes": torch.tensor([[.5, .5, .2, .3], [.2, .2, .1, .1], [.7, .6, .3, .3]])}
m.args = type("A", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5})()
crit = m.init_criterion()
loss, items = crit(m(x), batch); print("loss", loss, items)
loss.sum().backward(); print("backward ok")
m.eval()
with torch.no_grad(): y = m(x[:1]); print("eval out", y[0].shape)
print("mpdiou identical:", mpdiou(torch.tensor([[10.,10,50,50]]), torch.tensor([[10.,10,50,50]]), 640, 640))
print("mpdiou shifted:", mpdiou(torch.tensor([[10.,10,50,50]]), torch.tensor([[20.,20,60,60]]), 640, 640))
