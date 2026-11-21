"""Vleresim paralel i roverit: 30 skenaret ndahen ne disa procese"""
import multiprocessing as mp
import numpy as np
import torch

_udp = None

def _init():
    global _udp
    torch.set_num_threads(1)
    import morphing_udp as m
    _udp = m.udp

def _run(args):
    import morphing_udp as m
    x, map_id, sc = args
    d, t = _udp.run_single_scenario(m.Rover(x), map_id, sc)
    return float((1 + d) * t)

ALL = [(m, s) for m in range(6) for s in range(5)] #per 30 skenaret

class Evaluator:
    def __init__(self, workers=4):
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init)

    def scores(self, xs, scenarios=ALL):
        """Matrica me fitness per cdo rover dhe skenar"""
        jobs = [(np.asarray(x, dtype=np.float64), m, s) for x in xs for (m, s) in scenarios]
        r = self.pool.map(_run, jobs, chunksize=1)
        return np.array(r).reshape(len(xs), len(scenarios))

    def fitness(self, x, scenarios=ALL):
        """Fitness mesatar i 1 rover"""
        return float(self.scores([x], scenarios)[0].mean())

    def close(self):
        self.pool.close(); self.pool.join()