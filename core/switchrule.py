"""Rregulla e nderrimit te formes: nderro vetem kur shpejtesia bie nen θ"""
import numpy as np, multiprocessing as mp, torch
import morphing_udp as m
from . import rollout

_x = None
def _init(x):
    global _x; _x = x; torch.set_num_threads(1)
def _job(a):
    k, theta = a
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    rule = None if theta is None else (lambda v, cd, mode, t: v < theta)
    return rollout.simulate(_x, mp_, sc, switch_rule=rule)[0]

def scan(x, thetas, workers=4):
    """Kthen matricën [30 x len(thetas)] me fitness për çdo prag."""
    jobs = [(k, th) for k in range(m.TOTAL_NUM_SCENARIOS) for th in thetas]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(x,)) as pool:
        f = np.array(pool.map(_job, jobs, chunksize=4))
    return f.reshape(m.TOTAL_NUM_SCENARIOS, len(thetas))