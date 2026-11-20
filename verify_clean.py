"""kontroll i pavarur: nderto nga e para vektorin nga maskat + D dhe krahaso me file te ruajtur"""
import numpy as np, morphing_udp as m, chromosome as ch, controller, offsets
x_saved = np.load("best_step8.npy"); D = np.load("mp_D_tuned.npy")
F = ch.get_masks(np.load("best_step7.npy"))
y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
x = controller.progress_offsets(y, offsets.scenario_codes(), D)
print("ndryshimi maksimal nga i ruajturi:", np.abs(x - x_saved).max())
print("fitness i rindertuar: %.4f" % m.udp.fitness(x)[0])