import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, torch
import morphing_udp as m
from core import fastview
rng = np.random.default_rng(1)
errs = []
for _ in range(200):
    mp = rng.integers(6); pos = rng.uniform(300, 2400, 2); ang = rng.uniform(-np.pi, np.pi)
    _, mv = m.udp.env.extract_local_view(torch.tensor(pos, dtype=torch.float32), ang, mp)
    fv = fastview.mode_views(mp, pos[None], [ang])[0]
    errs.append((mv.reshape(-1) - fv).abs().max().item())
print("gabimi maksimal:", max(errs), " mesatar:", np.mean(errs))