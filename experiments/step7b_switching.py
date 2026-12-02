"""kontroll:a ndihmon 1 rregull tjeter per nderrimin e formes
   krahason 'nderro gjithmone' (rrjeti) me 'nderro vetem kur shpejtesia <θ'"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
from core import switchrule
if __name__ == "__main__":
    x = np.load("results/best_step7.npy")
    thetas = [None, 0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    t0 = time.time(); F = switchrule.scan(x, thetas)
    for th, col in zip(thetas, F.T):
        print("θ = %-18s : %.3f" % ("gjithmone (rrjeti)" if th is None else "%.2f" % th, col.mean()))
    print("\nkufiri me θ te ndryshem per skenar: %.3f (%.0f s)" % (F.min(1).mean(), time.time() - t0))