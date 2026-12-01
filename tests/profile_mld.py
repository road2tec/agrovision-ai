import sys, time, torch
sys.path.insert(0, ".")
from research.custom_modules import build_mld
torch.set_num_threads(6)
m = build_mld("n", 2); m.train()
body, head = m.model[0], m.model[1]
x = torch.randn(8, 3, 512, 512)
def t(fn, n=2):
    fn(); s = time.time()
    for _ in range(n): fn()
    return (time.time() - s) / n
def fb_body():
    out = body(x); sum(o.mean() for o in out).backward()
print("body fwd+bwd", round(t(fb_body), 2))
feats = [o.detach().requires_grad_() for o in body(x)]
def fb_head():
    o = head(feats); (o["boxes"].mean() + o["scores"].mean()).backward()
print("head fwd+bwd", round(t(fb_head), 2))
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU]) as p:
    fb_body(); fb_head()
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=40))
