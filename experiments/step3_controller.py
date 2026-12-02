import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time
from morphing_udp import udp
from core import chromosome as ch, controller
from core.evaluator import Evaluator

if __name__ == "__main__":
    ev = Evaluator(4)
    ex = np.array(udp.example(), dtype=float)
    # (a) maskat e shembullit + kontrolluesi
    x = ch.empty(); ch.set_masks(x, ch.get_masks(ex)); controller.pure_pursuit(x)
    print("maskat e shembullit + pure pursuit: %.3f" % ev.fitness(x))
    # (b) maska te sheshta (krejt 1) + kontrolluesi
    x = ch.empty(); ch.set_masks(x, np.ones(ch.N_MASK)); controller.pure_pursuit(x)
    s = ev.scores([x])[0]
    print("maska te sheshta + pure pursuit:   %.3f" % s.mean())
    print(np.round(s.reshape(6, 5), 2))
    # kontroll me kodin zyrtar
    print("udp.fitness zyrtar: %.3f" % udp.fitness(x)[0])
    ev.close()