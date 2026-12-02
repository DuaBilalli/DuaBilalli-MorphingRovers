import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import time
from morphing_udp import udp
from core.evaluator import Evaluator

if __name__ == "__main__":
    ev = Evaluator(workers=4)
    x = udp.example()
    t0 = time.time()
    f = ev.fitness(x)
    print("paralel: %.3f | koha %.1f s" % (f, time.time() - t0))
    t0 = time.time()
    f = ev.fitness(x)
    print("paralel (hera e 2te): %.3f | koha %.1f s" % (f, time.time() - t0))
    ev.close()