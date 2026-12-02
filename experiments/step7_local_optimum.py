"""tre kontrolle qe tregojne se zgjidhja e pjeses 6 eshte ne optimum lokal
   (a) maskat ripershtatur mbi trajektoret reale (Lloyd monoton) -> refuzohet
   (b) deltat e rikerkuara -> pa permiresim
   (c) gain -> 4.0 eshte optimali"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
import morphing_udp as m
from core import chromosome as ch, controller, offsets, refine
from core.evaluator import Evaluator, ALL

if __name__ == "__main__":
    ev = Evaluator(4); codes = offsets.scenario_codes()
    x = np.load("results/best_step6.npy"); deltas = np.load("results/deltas_step6.npy")
    f = ev.fitness(x); print("nisja: %.3f\n" % f)

    def wire(F, d):
        y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
        return controller.scenario_memory(y, codes, d)

    # maskat dhe deltat me radhe, vetem hapat qe permiresojne
    t0 = time.time()
    for rnd in range(3):
        x, f, a = refine.step(x, f, lambda F: wire(F, deltas), ev, ALL)
        print("raundi %d | maskat: %.3f %s" % (rnd, f, "(alfa %.2f)" % a if a else "(refuzuar)"))
        d2 = offsets.polish(x, deltas, 5.0, rounds=1, verbose=False)
        d2 = offsets.polish(x, d2, 2.5, rounds=1, verbose=False)
        x2 = wire(ch.get_masks(x), d2); f2 = ev.fitness(x2)
        if f2 < f: x, f, deltas = x2, f2, d2
        print("          | δ:    %.3f | me i miri %.3f | %.0f s" % (f2, f, time.time() - t0))
    np.save("results/best_step7.npy", x); np.save("results/deltas_step7.npy", deltas)

    # gain
    F = ch.get_masks(x); gains = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0]; xs = []
    for g in gains:
        y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y, gain=g)
        xs.append(controller.scenario_memory(y, codes, deltas, gain=g))
    for g, v in zip(gains, ev.scores(xs).mean(axis=1)): print("gain %.1f : %.3f" % (g, v))
    print("\nzgjidhja e pjesës 7: %.3f" % m.udp.fitness(x)[0]); ev.close() 