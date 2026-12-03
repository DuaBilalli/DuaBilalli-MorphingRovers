"""Hapi 10: CMA-ES i vecante per cdo skenar mbi orarin e tij
fitness i skenarit k varet vec nga rreshti k i orarit prandaj problemi 30x8-dimensional ndahet ne 30 probleme 8-dimensionale te pavarura"""
import os, sys, pathlib, time, numpy as np

HERE = pathlib.Path(__file__).resolve()
ROOT = next(p for p in [HERE.parent, *HERE.parents] if (p / "morphing_udp.py").exists())
for sub in ("", "core", "src", "experiments", "validation"):
    p = ROOT / sub
    if p.is_dir() and str(p) not in sys.path: sys.path.insert(0, str(p))
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

def find(name):
    for sub in ("results", "", "experiments", "data", "validation", "core"):
        p = ROOT / sub / name
        if p.exists(): return p
    raise FileNotFoundError("nuk u gjet: %s" % name)

import morphing_udp as m, chromosome as ch, controller, offsets, sched_cma

if __name__ == "__main__":
    ks = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(30))
    gens = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load(find("best_step7.npy")))
    u = np.arange(1, 8) / 8
    out_D = RES / "D_seg8.npy"
    D = np.load(out_D)

    t0 = time.time()
    D, fs, f0 = sched_cma.run(F, codes, D, u, ks, gens=gens)
    for k in ks: print("skenari %2d: %.3f -> %.3f" % (k, f0[k], fs[k]))
    print("fitim në mesataren e 30: %.4f  (%.0f s)" % (sum(f0[k] - fs[k] for k in ks) / 30, time.time() - t0))

    np.save(out_D, D)
    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    x = controller.progress_schedule(y, codes, D, u_thr=u)
    np.save(RES / "best_seg8.npy", x)
    print("totali zyrtar: %.4f" % m.udp.fitness(x)[0])