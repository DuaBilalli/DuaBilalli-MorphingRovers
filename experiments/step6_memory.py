import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
import morphing_udp as m
from core import controller, offsets

if __name__ == "__main__":
    x = controller.pure_pursuit(np.load("results/best_step4.npy"))
    t0 = time.time()
    mine = np.mean([offsets.rollout.simulate(x, mp, sc)[0] for mp in range(6) for sc in range(5)])
    print("simulimi im %.3f | zyrtar %.3f" % (mine, m.udp.fitness(x)[0]))
    base = None
    for rnd in range(2): # kerkim i plote, 2 raunde
        base, fk, F = offsets.search_wired(x, np.arange(-45, 46, 5), base=base)
        print("raundi %d: i pritur %.3f (%.0f s)" % (rnd, fk.mean(), time.time() - t0))
    base = offsets.polish(x, base, 5.0, rounds=2)
    base = offsets.polish(x, base, 2.5, rounds=1)
    xw = controller.scenario_memory(x.copy(), offsets.scenario_codes(), base)
    print("zyrtar: %.3f (%.0f s)" % (m.udp.fitness(xw)[0], time.time() - t0))
    print("deltas (°):", np.round(np.rad2deg(base)).astype(int))
    np.save("results/best_step6.npy", xw); np.save("results/deltas_step6.npy", base)