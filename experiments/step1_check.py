import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import time, torch
torch.set_num_threads(4)
from morphing_udp import udp

x = udp.example()
t0 = time.time()
score, _ = udp.pretty(x)
print("koha: %.1f s" % (time.time() - t0))