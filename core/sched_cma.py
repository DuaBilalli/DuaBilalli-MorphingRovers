"""CMA-ES per cdo skenar: fitnessi i skenarit k varet vetem nga rreshti k i orarit
pra problemi ndahet ne 30 optimizime te pavarura me n parametra"""
import numpy as np, multiprocessing as mp, torch, cma
import morphing_udp as m
from . import chromosome as ch, controller, rollout

LIM = np.deg2rad(45.0)
_F = _codes = _D = _u = None
def _init(F, codes, D, u):
    global _F, _codes, _D, _u
    _F, _codes, _D, _u = F, codes, D, u; torch.set_num_threads(1)

def _fit(k, row):
    D = _D.copy(); D[k] = np.clip(row, -LIM, LIM)
    y = ch.empty(); ch.set_masks(y, _F); controller.pure_pursuit(y)
    x = controller.progress_schedule(y, _codes, D, u_thr=_u)
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    return rollout.simulate(x, mp_, sc)[0]

def _job(a):
    k, popsize, gens, sigma_deg = a
    es = cma.CMAEvolutionStrategy(list(_D[k]), np.deg2rad(sigma_deg),
                                  {'popsize': popsize, 'bounds': [-LIM, LIM], 'verbose': -9, 'seed': 1 + k})
    f_init = _fit(k, _D[k]); best_f, best_row = f_init, _D[k].copy()
    for _ in range(gens):
        P = es.ask(); f = [_fit(k, p) for p in P]; es.tell(P, f)
        i = int(np.argmin(f))
        if f[i] < best_f: best_f, best_row = f[i], np.clip(P[i], -LIM, LIM)
    return k, best_row, best_f, f_init

def run(F, codes, D, u_thr, scenarios, popsize=8, gens=60, sigma_deg=8.0, workers=4):
    D = np.asarray(D, float).copy()
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(F, codes, D, u_thr)) as pool:
        out = pool.map(_job, [(k, popsize, gens, sigma_deg) for k in scenarios], chunksize=1)
    for k, row, f, f0 in out: D[k] = row
    return D, {k: f for k, row, f, f0 in out}, {k: f0 for k, row, f, f0 in out}