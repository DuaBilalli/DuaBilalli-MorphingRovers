"""Hapi 10: (1+1)-ES per cdo skenar mbi orarin e tij"""
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time, multiprocessing as mp
import morphing_udp as m
from core import chromosome as ch, controller, offsets, sched_cma
from core.sched_cma import LIM

def _job(a):
    """(1+1)-ES me rregullin e nje te pestes: hapi rritet pas suksesit, zvogelohet pas deshtimit"""
    k, budget, sigma_deg, seed = a
    S = sched_cma
    rng = np.random.default_rng(seed)
    x = np.clip(S._D[k].copy(), -LIM, LIM)
    f = S._fit(k, x); f0 = f
    s = np.deg2rad(sigma_deg)
    for _ in range(budget):
        c = np.clip(x + s * rng.standard_normal(len(x)), -LIM, LIM)
        v = S._fit(k, c)
        if v < f: f, x, s = v, c, s * 1.5
        else: s = s * 1.5 ** -0.25
    return k, x, f, f0

if __name__ == "__main__":
    ks = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(30))
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load("results/best_step7.npy"))
    u = np.arange(1, 8) / 8
    D = np.load("results/D_seg8.npy")# dalja e hapit 9

    t0 = time.time()
    with mp.get_context("spawn").Pool(4, initializer=sched_cma._init,
                                      initargs=(F, codes, D, u)) as pool:
        out = pool.map(_job, [(k, budget, 8.0, 1 + k) for k in ks], chunksize=1)
    for k, row, f, f0 in out:
        D[k] = row
        print("skenari %2d: %.4f -> %.4f" % (k, f0, f), flush=True)
    print("fitim ne mesataren e 30: %.4f  (%.0f s)"
          % (sum(f0 - f for _, _, f, f0 in out) / 30, time.time() - t0))

    np.save("results/D_final.npy", D)
    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    x = controller.progress_schedule(y, codes, D, u_thr=u)
    np.save("results/best_final.npy", x)
    print("totali zyrtar: %.4f" % m.udp.fitness(x)[0])