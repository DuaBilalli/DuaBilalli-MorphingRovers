"""Hapi 9: orari i drejtimit me 8 segmente ne vend te 4
nis nga orari i hapit 8 (rimostrim i sakte: pragjet e 4 segmenteve perfshihen te ato te 8-ve)
dhe ben nje kalim kerkimi lokal. Ruan pas cdo segmenti, pra mund te nderpritet pa humbur pune.
Perdor: multiphase, controller, offsets, chromosome"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
import morphing_udp as m
from core import chromosome as ch, controller, offsets, multiphase

if __name__ == "__main__":
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load("results/best_step8.npy"))# maskat vijn nga hapi 8
    u = np.arange(1, 8) / 8 # 7 pragje = 8 segmente
    D = multiphase.resample(np.load("results/mp_D_tuned.npy"), np.arange(1, 4) / 4, u)
    out_D = "results/D_seg8.npy"

    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    print("nisja: %.4f" % m.udp.fitness(controller.progress_schedule(y.copy(), codes, D, u_thr=u))[0], flush=True)

    t0 = time.time()
    D, fk = multiphase.search_schedule(F, codes, D, u_thr=u, passes=1, save_path=out_D)
    x = controller.progress_schedule(y.copy(), codes, D, u_thr=u)
    np.save(out_D, D); np.save("results/best_seg8.npy", x)
    print("\n8 segmente: %.4f  (%.0f s)" % (m.udp.fitness(x)[0], time.time() - t0))
    print("ruajtur te", out_D, "dhe", "results/best_seg8.npy")