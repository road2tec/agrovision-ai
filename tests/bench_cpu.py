import sys, time, torch
sys.path.insert(0, ".")
from ultralytics import YOLO
from research.custom_modules import build_mld
torch.set_num_threads(6)
def bench(model, name, imgsz, bs=8, n=3):
    model.train(); opt = torch.optim.SGD(model.parameters(), lr=1e-4)
    batch = {"batch_idx": torch.zeros(10), "cls": torch.zeros(10, 1), "bboxes": torch.tensor([[.5, .5, .2, .2]] * 10)}
    model.args = type("A", (), {"box": 7.5, "cls": 0.5, "dfl": 1.5})()
    crit = model.init_criterion(); x = torch.randn(bs, 3, imgsz, imgsz)
    ts = []
    for i in range(n + 1):
        t = time.time(); l, _ = crit(model(x), {**batch, "batch_idx": torch.tensor([0.,0,1,1,2,3,4,5,6,7])}); l.sum().backward(); opt.step(); opt.zero_grad(); ts.append(time.time() - t)
    print(f"{name} imgsz={imgsz} bs={bs}: {sum(ts[1:])/n:.2f}s/step -> {sum(ts[1:])/n/bs:.3f}s/img", flush=True)
for sz in (512, 640):
    bench(build_mld("n", 2), "MLD-n", sz)
    m = YOLO("yolov8n.yaml").model; m.nc = 2
    m = YOLO("yolov8n.yaml").model
    bench(m, "YOLOv8n", sz)
