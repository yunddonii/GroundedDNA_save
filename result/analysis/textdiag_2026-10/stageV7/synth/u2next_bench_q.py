"""Synthetic micro-benchmark (no data, no model): cost of materialising the four orthogonally parametrised maps Q (768 x 512) as the U2 banks
do, forward + backward, with 1 or 5 materialisations per step, with and without torch.nn.utils.parametrize.cached()."""
import time, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import orthogonal
print("torch", torch.__version__, "cached available:", hasattr(parametrize, "cached"))
def run(dev, reads, cached, steps=3):
    torch.manual_seed(0)
    maps = nn.ModuleList([orthogonal(nn.Linear(512, 768, bias=False)) for _ in range(4)]).to(dev)
    E = F.normalize(torch.randn(4, 64, 512, device=dev), dim=-1); opt = torch.optim.Adam(maps.parameters(), lr=1e-3)
    def bank():
        return torch.stack([maps[m](E[m]) for m in range(4)])
    ts = []
    for i in range(steps + 1):
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.time(); opt.zero_grad()
        if cached:
            with parametrize.cached():
                loss = sum((bank() * (j + 1)).pow(2).sum() for j in range(reads))
                loss.backward()
        else:
            loss = sum((bank() * (j + 1)).pow(2).sum() for j in range(reads)); loss.backward()
        opt.step()
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(time.time() - t0)
    return sum(ts[1:]) / steps, float(loss)
print("orthogonal_map:", type(orthogonal(nn.Linear(512, 768, bias=False)).parametrizations.weight[0]).__name__, orthogonal(nn.Linear(512, 768, bias=False)).parametrizations.weight[0].orthogonal_map)
for dev in ("cuda", "cpu"):
    for reads in (1, 5):
        for cached in (False, True):
            t, l = run(dev, reads, cached); print(f"{dev:4s} reads/step {reads} cached {cached!s:5s}: {t:.3f} s/step  loss {l:.6f}")
