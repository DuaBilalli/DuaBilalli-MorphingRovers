"""Mbledh copat e terrenit (11x11) që roveri do te kaloje ne cdo skenar"""
import numpy as np, torch
import morphing_udp as m

def straight_route(map_id, sc, step=4.0):
    """pikat gjate vijes se drejte nga ulja te mostra, çdo `step` pixela dhe kendi drejtimit"""
    p = m.SCENARIO_POSITIONS[map_id][sc]
    start, goal = p[0:2].numpy(), p[2:4].numpy()
    d = goal - start; L = np.linalg.norm(d)
    n = int(L // step) + 1
    pts = start + np.outer(np.linspace(0, 1, n), d)
    return pts, float(np.arctan2(d[1], d[0]))

def patches_along(map_id, pts, angle):
    """Copa 11x11 e terrenit nen rover (e rrotulluar sipas drejtimit) per cdo pike"""
    out = []
    for q in pts:
        _, mv = m.udp.env.extract_local_view(torch.tensor(q, dtype=torch.float32), angle, map_id)
        out.append(mv.numpy().reshape(-1))
    return np.array(out)

def collect(scenarios, step=4.0):
    """Kthen listen e copave per cdo skenar (secila: matrice [n_pika x 121])"""
    return [patches_along(mp, *straight_route(mp, sc, step)) for (mp, sc) in scenarios]