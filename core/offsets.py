"""kendi fiks i devijimit nga drejtimi i mostres, per cdo skenar: kerkim me vet rrjetin e lidhur"""
import numpy as np, multiprocessing as mp, torch
import morphing_udp as m
from . import rollout, controller

_x = _codes = _base = None
def _init(x, codes, base):
    global _x, _codes, _base; _x, _codes, _base = x, codes, base; torch.set_num_threads(1)
def _job(a):
    k, delta = a
    d = _base.copy(); d[k] = delta
    xx = controller.scenario_memory(_x.copy(), _codes, d)
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    return rollout.simulate(xx, mp_, sc)[0]

def scenario_codes():
    """kendi fillestar drejt mostres / pi per 30 skenare (kodi unik i cdo skenari)"""
    P = m.SCENARIO_POSITIONS.numpy().reshape(-1, 4); d = P[:, 2:] - P[:, :2]
    return np.arctan2(d[:, 1], d[:, 0]) / np.pi

def search_wired(x, deltas_deg, base=None, workers=4):
    """kthen (deltas te mira [30] ne rad, fitness per skenar, matricen)"""
    codes = scenario_codes(); deltas = np.deg2rad(deltas_deg)
    base = np.zeros(len(codes)) if base is None else np.asarray(base, float)
    jobs = [(k, d) for k in range(len(codes)) for d in deltas]
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(x, codes, base)) as pool:
        f = np.array(pool.map(_job, jobs, chunksize=4)).reshape(len(codes), len(deltas))
    best = f.argmin(1)
    return deltas[best], f[np.arange(len(codes)), best], f

def polish(x, deltas, step_deg=5.0, rounds=1, verbose=True):
    """kalim skenar pas skenari me vektorin e plote te lidhur: provo delta+-step, mbaj me te miren"""
    codes = scenario_codes(); deltas = np.asarray(deltas, float).copy(); st = np.deg2rad(step_deg)
    def fit_k(d, k):
        xx = controller.scenario_memory(x.copy(), codes, d); mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
        return rollout.simulate(xx, mp_, sc)[0]
    for r in range(rounds):
        for k in range(len(codes)):
            cands = [deltas[k] + s for s in (0, st, -st)]
            fs = []
            for c in cands:
                d = deltas.copy(); d[k] = c; fs.append(fit_k(d, k))
            deltas[k] = cands[int(np.argmin(fs))]
        if verbose: print("  polish raundi %d: mesatarja %.3f" % (r, np.mean([fit_k(deltas, k) for k in range(len(codes))])))
    return deltas