"""Krahasim i tre algoritmeve mbi nenproblemin e hapit 10
3 algoritmet nisen nga i njejti orar (hapi 9), me te njejtin hap fillestar dhe buxhet vleresimesh"""
import os, sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time, csv, multiprocessing as mp, cma
from core import chromosome as ch, offsets, sched_cma
from core.sched_cma import LIM

ALGS = ("hill", "es", "cma")
EMRAT = {"hill": "Hill climbing", "es": "(1+1)-ES", "cma": "CMA-ES"}
POP = 8

def _job(a):
    name, k, budget, sigma_deg, seed = a
    S = sched_cma
    rng = np.random.default_rng(seed)
    x0 = np.clip(S._D[k].copy(), -LIM, LIM)
    f0 = S._fit(k, x0)
    best_x, best_f, hist = x0.copy(), f0, []
    sigma = np.deg2rad(sigma_deg)
    if name == "cma":
        es = cma.CMAEvolutionStrategy(list(x0), sigma,
             {'popsize': POP, 'bounds': [-LIM, LIM], 'verbose': -9, 'seed': seed})
        while len(hist) < budget:
            P = es.ask(); f = []
            for p in P:
                v = S._fit(k, p); f.append(v)
                if v < best_f: best_f, best_x = v, np.clip(p, -LIM, LIM)
                hist.append(best_f)
            es.tell(P, f)
    else:
        s = sigma
        while len(hist) < budget:
            cand = np.clip(best_x + s * rng.standard_normal(len(x0)), -LIM, LIM)
            v = S._fit(k, cand)
            ok = v < best_f
            if ok: best_f, best_x = v, cand
            if name == "es": s = s * 1.5 if ok else s * 1.5 ** -0.25
            hist.append(best_f)
    return name, k, hist[:budget], f0, best_f

if __name__ == "__main__":
    ks = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0, 5, 10, 15, 20, 25]
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    budget = (budget // POP) * POP

    if not pathlib.Path("results/D_seg9.npy").exists():
        sys.exit("mungon results/D_seg9.npy - rikrijo orarin e hapit 9 se pari")
    D = np.load("results/D_seg9.npy")
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load("results/best_step7.npy"))
    u = np.arange(1, 8) / 8

    jobs = [(a, k, budget, 8.0, 1 + k) for a in ALGS for k in ks]
    print("%d pune (%d algoritme x %d skenare), %d vleresime secila"
          % (len(jobs), len(ALGS), len(ks), budget), flush=True)

    t0 = time.time(); res = []
    with mp.get_context("spawn").Pool(4, initializer=sched_cma._init,
                                      initargs=(F, codes, D, u)) as pool:
        for n, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            res.append(r); el = time.time() - t0
            print("  %2d/%d  %-4s skenari %2d: %.4f -> %.4f   [%.0f s]"
                % (n, len(jobs), r[0], r[1], r[3], r[4], el), flush=True)

    kurba = {a: np.mean([r[2] for r in res if r[0] == a], axis=0) for a in ALGS}
    fin = {a: float(np.mean([r[4] for r in res if r[0] == a])) for a in ALGS}
    f0m = float(np.mean([r[3] for r in res if r[0] == ALGS[0]]))

    with open("results/benchmark_sched.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["algoritmi", "vleresime", "me_i_miri"])
        for a in ALGS:
            for i, v in enumerate(kurba[a], 1): w.writerow([a, i, "%.12f" % v])

    print("\nnisja (hapi 9), mesatarja e %d skenareve: %.4f" % (len(ks), f0m))
    for a in sorted(ALGS, key=lambda z: fin[z]):
        print("%-16s %.4f   (fitim %.4f)" % (EMRAT[a], fin[a], f0m - fin[a]))
    print("\nruajtur: results/benchmark_sched.csv   (%.0f min)" % ((time.time() - t0) / 60))