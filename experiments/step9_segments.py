"""Hapi 9: orari i drejtimit me 8 segmente ne vend te 4
nis nga orari i hapit 8 (rimostrim i sakte: pragjet e 4 segmenteve perfshihen te ato te 8-ve)
dhe ben nje kalim kerkimi lokal. Ruan pas cdo segmenti, pra mund te nderpritet pa humbur pune.
Perdor: multiphase, controller, offsets, chromosome"""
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

import morphing_udp as m, chromosome as ch, controller, offsets, multiphase

if __name__ == "__main__":
    codes = offsets.scenario_codes()
    F = ch.get_masks(np.load(find("best_step8.npy")))# maskat vijn nga hapi 8
    u = np.arange(1, 8) / 8 # 7 pragje = 8 segmente
    D = multiphase.resample(np.load(find("mp_D_tuned.npy")), np.arange(1, 4) / 4, u)
    out_D = RES / "D_seg8.npy"

    y = ch.empty(); ch.set_masks(y, F); controller.pure_pursuit(y)
    print("nisja: %.4f" % m.udp.fitness(controller.progress_schedule(y.copy(), codes, D, u_thr=u))[0], flush=True)

    t0 = time.time()
    D, fk = multiphase.search_schedule(F, codes, D, u_thr=u, passes=1, save_path=out_D)
    x = controller.progress_schedule(y.copy(), codes, D, u_thr=u)
    np.save(out_D, D); np.save(RES / "best_seg8.npy", x)
    print("\n8 segmente: %.4f  (%.0f s)" % (m.udp.fitness(x)[0], time.time() - t0))
    print("ruajtur te", out_D, "dhe", RES / "best_seg8.npy")