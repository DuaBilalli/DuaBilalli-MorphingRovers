"""kontroll final: gjatesia, kufijte, hiperparametrat e plote, dhe tabela e fitness"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, sys
import morphing_udp as m
x = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/best_step8.npy")
lb, ub = (np.array(v) for v in m.udp.get_bounds())
print("gjatësia:", len(x), "| brenda kufijve:", bool(np.all(x >= lb - 1e-12) and np.all(x <= ub + 1e-12)))
h = x[-7:]; print("hiperparametrat:", h.astype(int), "| te plote:", bool(np.all(h == h.astype(int))))
print("qendrat e maskave > 0:", bool(np.all(x[m.MASK_CENTRES] >= m.CENTRE_MIN)))
m.udp.pretty(x)