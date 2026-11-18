import numpy as np, time, pickle
import chromosome as ch, planner
from evaluator import ALL

if __name__ == "__main__":
    x = np.load("best_step4.npy"); F = ch.get_masks(x)
    t0 = time.time()
    routes = planner.plan_all(F, ALL)
    ts = np.array([r['t_straight']/r['tmin'] for r in routes.values()])
    tp = np.array([r['t_plan']/r['tmin'] for r in routes.values()])
    print("mesatarja: vije e drejte %.3f | Dijkstra %.3f | koha %.0f s" % (ts.mean(), tp.mean(), time.time()-t0))
    pickle.dump(routes, open("routes_step5.pkl", "wb"))