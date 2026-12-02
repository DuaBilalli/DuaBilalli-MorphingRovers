import os, sys, pathlib  # lejon nisjen edhe direkt (butoni Run), jo vetem me python -m
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import numpy as np, time, pickle
from core import chromosome as ch, planner
from core.evaluator import ALL

if __name__ == "__main__":
    x = np.load("results/best_step4.npy"); F = ch.get_masks(x)
    t0 = time.time()
    routes = planner.plan_all(F, ALL)
    ts = np.array([r['t_straight']/r['tmin'] for r in routes.values()])
    tp = np.array([r['t_plan']/r['tmin'] for r in routes.values()])
    print("mesatarja: vije e drejte %.3f | Dijkstra %.3f | koha %.0f s" % (ts.mean(), tp.mean(), time.time()-t0))
    pickle.dump(routes, open("results/routes_step5.pkl", "wb"))