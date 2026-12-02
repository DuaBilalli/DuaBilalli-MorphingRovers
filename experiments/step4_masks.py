import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, torch, time
from morphing_udp import udp
from core import chromosome as ch, controller, terrain, masks
from core.evaluator import Evaluator, ALL

if __name__ == "__main__":
    t0 = time.time()
    P = terrain.collect(ALL, step=4.0)
    print("copa terreni: %d (%.1f s)" % (sum(len(p) for p in P), time.time() - t0))
    ev = Evaluator(4)
    ex = np.array(udp.example(), dtype=float)
    T, w = masks.as_tensors(P)
    Fex = torch.tensor(ch.get_masks(ex).reshape(4, -1), dtype=torch.float32)
    print("kosto kohe e maskave te shembullit: %.4f" % masks.time_cost(Fex, T, w).item())
    best = None
    for seed in range(3):
        F, J = masks.fit(P, seed=seed, verbose=False)
        x = ch.empty(); ch.set_masks(x, F); controller.pure_pursuit(x)
        f = ev.fitness(x)
        print("seed %d: kosto kohe %.4f -> fitness %.3f" % (seed, J, f))
        if best is None or f < best[0]: best = (f, x)
    np.save("results/best_step4.npy", best[1])
    print("me i miri: %.3f (ruajtur te results/best_step4.npy)" % best[0])
    ev.close()