"""Pjesa 8: orari i drejtimit. Per cdo skenar, kendi i devijimit ndryshon ne 4 segmente
   te rruges. Orari ndertohet me dore brenda rrjetit (kujtesa rekurrente) dhe optimizohet
   duke simuluar rrjetin e vertete"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
import morphing_udp as m
from core import chromosome as ch, controller, offsets, multiphase
if __name__ == "__main__":
    codes = offsets.scenario_codes(); F = ch.get_masks(np.load("results/best_step7.npy"))
    base = np.load("results/deltas_step7.npy"); t0 = time.time()

    # 1) nisja: orakull me ekspert (4 segmente), per te pasur 1 D fillestar te mire
    D, fk = multiphase.search(np.load("results/best_step7.npy"), base, 4, np.arange(-30, 31, 5), passes=2)
    print("orakull 4-segmente: %.3f (%.0f s)\n" % (fk.mean(), time.time() - t0))

    # 2) optimizimi i orarit kunder rrjetit te lidhur
    D, fk = multiphase.search_wired(F, codes, D, np.arange(-40, 41, 5), passes=2)
    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    x = controller.progress_offsets(y, codes, D)
    print("\norari me 4 segmente: %.3f (%.0f s)" % (m.udp.fitness(x)[0], time.time() - t0))
    np.save("results/best_step8.npy", x); np.save("results/mp_D_tuned.npy", D)