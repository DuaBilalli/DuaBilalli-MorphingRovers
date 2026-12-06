"""Krahasim algoritmesh optimizimi mbi te njejtin problem me buxhet te barabarte"""

import os, sys, csv, time, pathlib, numpy as np

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in [HERE.parent, *HERE.parents] if (p / "morphing_udp.py").exists())
for sub in ("", "core", "src", "experiments", "validation"):
    p = ROOT / sub
    if p.is_dir() and str(p) not in sys.path: sys.path.insert(0, str(p))
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

import morphing_udp as m
from evaluator import Evaluator

N = 19126 # parametrat e vazhdueshem, 7 hiperparametrat mbeten fiks
LB, UB = -100.0, 100.0

class Budget:
    """vlereson popullata dhe ndalon kur mbaron buxheti, mban kurben e me te mirit"""
    def __init__(self, ev, hyper, budget):
        self.ev, self.hyper, self.budget = ev, hyper, budget
        self.used, self.best, self.curve = 0, np.inf, []

    def __call__(self, P):
        P = [self.clip(p) for p in P][: max(0, self.budget - self.used)]
        if not P: return np.array([])
        f = self.ev.scores([np.concatenate([p, self.hyper]) for p in P]).mean(axis=1)
        for v in f:
            self.used += 1
            self.best = min(self.best, float(v))
            self.curve.append((self.used, self.best))
        return f

    def clip(self, p):
        p = np.clip(p, LB, UB)
        p[m.MASK_CENTRES] = np.maximum(p[m.MASK_CENTRES], m.CENTRE_MIN)
        return p

    @property
    def left(self): return self.budget - self.used

    # ---------------- algoritmet ----------------

def random_search(x0, B, rng):
    while B.left > 0:
        B([rng.uniform(LB, UB, N) for _ in range(min(8, B.left))])

def hill_climbing(x0, B, rng, step=0.1):
    x, fx = x0.copy(), B([x0])[0]
    while B.left > 0:
        y = x + rng.normal(0, step, N)
        fy = B([y])
        if len(fy) and fy[0] < fx: x, fx = y, fy[0]

def one_plus_one_es(x0, B, rng, sigma=0.1):
    x, fx = x0.copy(), B([x0])[0]
    hits = []
    while B.left > 0:
        y = x + rng.normal(0, sigma, N)
        fy = B([y])
        if not len(fy): break
        ok = fy[0] < fx
        if ok: x, fx = y, fy[0]
        hits.append(ok)
        if len(hits) == 10:
            sigma *= 1.5 if sum(hits) > 2 else 1 / 1.5
            hits = []

def differential_evolution(x0, B, rng, pop=12, F=0.6, CR=0.9, spread=0.1):
    X = [x0 + rng.normal(0, spread, N) for _ in range(pop)]; X[0] = x0.copy()
    f = B(X)
    while B.left > 0:
        trial, idx = [], []
        for i in range(min(pop, B.left)):
            a, b, c = rng.choice([j for j in range(pop) if j != i], 3, replace=False)
            v = X[a] + F * (X[b] - X[c])
            mask = rng.random(N) < CR
            t = np.where(mask, v, X[i]); trial.append(t); idx.append(i)
        ft = B(trial)
        for k, i in enumerate(idx[: len(ft)]):
            if ft[k] < f[i]: X[i], f[i] = trial[k], ft[k]

def sep_cma_es(x0, B, rng, pop=12, sigma=0.1):
    import cma
    es = cma.CMAEvolutionStrategy(list(x0), sigma,
                                  {'popsize': pop, 'CMA_diagonal': True, 'verbose': -9, 'seed': 1})
    while B.left > 0:
        P = es.ask()[: B.left]
        f = B(P)
        if len(f) < len(P): break
        es.tell(P, list(f))

ALGOS = {"random": random_search, "hill": hill_climbing, "es": one_plus_one_es,
         "de": differential_evolution, "cma": sep_cma_es}

if __name__ == "__main__":
    budget = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    names = sys.argv[2].split(",") if len(sys.argv) > 2 else list(ALGOS)
    ex = np.array(m.udp.example(), dtype=float)
    x0, hyper = ex[:N].copy(), ex[N:].copy()
    ev = Evaluator(4)
    rows = []
    for name in names:
        t0 = time.time(); B = Budget(ev, hyper, budget)
        ALGOS[name](x0, B, np.random.default_rng(1))
        print("%-7s : %.4f  pas %d vleresimesh  (%.0f s)" % (name, B.best, B.used, time.time() - t0), flush=True)
        rows += [(name, n, f) for n, f in B.curve]
    ev.close()
    out = RES / "benchmark.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["algoritmi", "vleresime", "me_i_miri"]); w.writerows(rows)
    print("ruajtur te", out)