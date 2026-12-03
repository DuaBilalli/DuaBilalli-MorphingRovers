"""Hapi 10: CMA-ES i vecante per cdo skenar mbi orarin e tij
fitness i skenarit k varet vec nga rreshti k i orarit prandaj problemi 30x8-dimensional ndahet ne 30 probleme 8-dimensionale te pavarura"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
import morphing_udp as m
from core import chromosome as ch, controller, offsets, sched_cma

if __name__ == "__main__":
    ks = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(30))
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load("results/best_step7.npy"))
    u = np.arange(1, 8) / 8
    out_D = "results/D_seg8.npy"
    D = np.load(out_D)

    t0 = time.time()
    D, fs, f0 = sched_cma.run(F, codes, D, u, ks, gens=gens)
    for k in ks: print("skenari %2d: %.3f -> %.3f" % (k, f0[k], fs[k]))
    print("fitim në mesataren e 30: %.4f  (%.0f s)" % (sum(f0[k] - fs[k] for k in ks) / 30, time.time() - t0))

    np.save(out_D, D)
    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    x = controller.progress_schedule(y, codes, D, u_thr=u)
    np.save("results/best_seg8.npy", x)
    print("totali zyrtar: %.4f" % m.udp.fitness(x)[0])