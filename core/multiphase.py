"""delta δ i varur nga progresi: rruga ndahet ne n segmente sipas u = 1 - d/d0, me 1 delta δ per segment"""
import numpy as np, multiprocessing as mp, torch
from math import atan2
import morphing_udp as m
from . import rollout

class MultiPhaseExpert:
    def __init__(self, goal, deltas):
        self.goal = np.asarray(goal, float); self.d = np.asarray(deltas, float); self.d0 = None
    def command(self, pos, angle):
        v = self.goal - pos; dist = np.linalg.norm(v)
        if self.d0 is None: self.d0 = dist
        u = 1.0 - dist / self.d0
        j = min(int(u * len(self.d)), len(self.d) - 1)
        want = atan2(v[1], v[0]) + self.d[max(j, 0)]
        return float(np.clip(m.minimal_angle_diff(want, angle) / m.MAX_DA, -1, 1))

_x = None
def _init(x):
    global _x; _x = x; torch.set_num_threads(1)
def _job(a):
    k, ds = a
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    goal = m.SCENARIO_POSITIONS[mp_][sc][2:4].numpy()
    return rollout.simulate(_x, mp_, sc, expert=MultiPhaseExpert(goal, ds))[0]

def search(x, base, n_seg, grid_deg, passes=2, workers=4, verbose=True):
    """D[k, j] = δ i skenarit k ne segmentin j, kerkim koordinate pas koordinate mbi segmentet"""
    g = np.deg2rad(grid_deg); K = len(base)
    D = np.repeat(np.asarray(base, float)[:, None], n_seg, axis=1)
    with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(x,)) as pool:
        for p in range(passes):
            for j in range(n_seg):
                jobs = []
                for k in range(K):
                    for v in g:
                        d = D[k].copy(); d[j] = v; jobs.append((k, d))
                f = np.array(pool.map(_job, jobs, chunksize=4)).reshape(K, len(g))
                D[:, j] = g[f.argmin(1)]
                if verbose: print("  pass %d seg %d: %.3f" % (p, j, f.min(1).mean()))
    return D, f.min(1)

# optimizim i orarit direkt
from . import chromosome as ch, controller

_F = _codes = _D = None
def _init_w(F, codes, D):
    global _F, _codes, _D; _F, _codes, _D = F, codes, D; torch.set_num_threads(1)
def _wire(D):
    y = ch.empty(); ch.set_masks(y, _F); controller.pure_pursuit(y)
    return controller.progress_offsets(y, _codes, D)
def _job_w(a):
    k, j, v = a
    D = _D.copy(); D[k, j] = v
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    return rollout.simulate(_wire(D), mp_, sc)[0]

def search_wired(F, codes, D, grid_deg, passes=2, workers=4, verbose=True):
    """optimizon D[k,j] duke simuluar rrjetin e lidhur, kthen (D, fitness per skenar)"""
    g = np.deg2rad(grid_deg); D = np.asarray(D, float).copy(); K, n = D.shape
    for p in range(passes):
        for j in range(n):
            with mp.get_context("spawn").Pool(workers, initializer=_init_w, initargs=(F, codes, D)) as pool:
                f = np.array(pool.map(_job_w, [(k, j, v) for k in range(K) for v in g], chunksize=4)).reshape(K, len(g))
            D[:, j] = g[f.argmin(1)]
            if verbose: print("  pass %d seg %d: %.3f" % (p, j, f.min(1).mean()))
    return D, f.min(1)

# ---- kerkim per lidhjen e re (progress_schedule), me pragje te zgjedhshme ----
_u = _Kg = None
def _init_s(F, codes, u, Kg):
    global _F, _codes, _u, _Kg
    _F, _codes, _u, _Kg = F, codes, u, Kg; torch.set_num_threads(1)
def _job_s(a):
    k, j, v, D = a
    D = D.copy(); D[k, j] = v
    y = ch.empty(); ch.set_masks(y, _F); controller.pure_pursuit(y)
    x = controller.progress_schedule(y, _codes, D, u_thr=_u, Kg=_Kg)
    mp_, sc = divmod(k, m.SCENARIOS_PER_MAP)
    return rollout.simulate(x, mp_, sc)[0]

def resample(D, u_old, u_new):
    """rimerr orarin D (hap-funksion me pragjet u_old) ne segmentet e percaktuara nga u_new"""
    u_old = np.asarray(u_old, float); u_new = np.asarray(u_new, float)
    edges = np.concatenate([[0.0], u_new, [1.0]])
    mid = 0.5 * (edges[:-1] + edges[1:])
    return D[:, np.searchsorted(u_old, mid)]

DEFAULT_STEPS = np.array([-10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0]) # zhvendosjet (grade) rreth vleres aktuale; 0 = mbaje

def search_schedule(F, codes, D, steps_deg=None, u_thr=None, Kg=100.0, passes=1, workers=4, verbose=True, save_path=None, segs=None):
    """optimizon D[k,j] duke simuluar rrjetin e lidhur, kerkim LOKAL: kandidatet jane vleraplus zhvendosje (steps_deg)"""
    st = np.deg2rad(DEFAULT_STEPS if steps_deg is None else steps_deg)
    D = np.asarray(D, float).copy(); K, n = D.shape; fk = None
    lim = np.deg2rad(45.0)
    with mp.get_context("spawn").Pool(workers, initializer=_init_s, initargs=(F, codes, u_thr, Kg)) as pool:
        for p in range(passes):
            for j in (range(n) if segs is None else segs):
                cand = [np.clip(D[k, j] + st, -lim, lim) for k in range(K)]
                jobs = [(k, j, v, D) for k in range(K) for v in cand[k]]
                f = np.array(pool.map(_job_s, jobs, chunksize=8)).reshape(K, len(st))
                best = f.argmin(1)
                D[:, j] = [cand[k][best[k]] for k in range(K)]; fk = f.min(1)
                if save_path: np.save(save_path, D) # ruaj pas cdo segmenti
                if verbose: print("  pass %d seg %2d: %.4f" % (p, j, fk.mean()), flush=True)
    return D, fk