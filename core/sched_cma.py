"""CMA-ES per cdo skenar: fitnessi i skenarit k varet vetem nga rreshti k i orarit
pra problemi ndahet ne 30 optimizime te pavarura me n parametra"""
import numpy as np, multiprocessing as mp, torch, cma
import morphing_udp as m, chromosome as ch, controller, rollout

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