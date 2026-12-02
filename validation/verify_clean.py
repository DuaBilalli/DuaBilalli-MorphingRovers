"""kontroll i pavarur: nderto nga e para vektorin nga maskat + D dhe krahaso me file te ruajtur"""
import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np
import morphing_udp as m
from core import chromosome as ch, controller, offsets
x_saved = np.load("results/best_step8.npy"); D = np.load("results/mp_D_tuned.npy")
F = ch.get_masks(np.load("results/best_step7.npy"))
y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
x = controller.progress_offsets(y, offsets.scenario_codes(), D)
print("ndryshimi maksimal nga i ruajturi:", np.abs(x - x_saved).max())
print("fitness i rindertuar: %.4f" % m.udp.fitness(x)[0])