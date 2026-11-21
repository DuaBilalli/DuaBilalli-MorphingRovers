"""Lloyd me simulatorin ne cikel: simulatori ben assign gradienti ben update dhe hapi pranohet vec nese fitnessi zyrtar permiresohet"""
import numpy as np
import morphing_udp as m
from . import chromosome as ch, rollout, fastview, masks as mk

def observe(x, scenarios):
    """kthen patches_by_mode: per cdo forme copat e terrenit ku ajo forme u perdor"""
    by_mode = [[] for _ in range(m.NUMBER_OF_MODES)]
    for (mp, sc) in scenarios:
        tr = []; rollout.simulate(x, mp, sc, trace=tr); tr = np.array(tr)
        T = fastview.mode_views(mp, tr[:, :2], tr[:, 2]).numpy()
        mode = tr[:, 3].astype(int)
        for i in range(m.NUMBER_OF_MODES):
            sel = T[mode == i]
            if len(sel): by_mode[i].append(sel)
    return by_mode

def step(x, f_cur, rewire, evaluator, scenarios, alphas=(1.0, 0.5, 0.25), iters=200, lr=0.02):
    """1 hap Lloyd me kerkim vije: kthen (x i ri, fitness, alfa e pranuar ose None)"""
    F_cur = ch.get_masks(x)
    F_fit = mk.fit_assigned(observe(x, scenarios), F_cur, iters=iters, lr=lr)
    cands = [rewire(F_cur + a * (F_fit - F_cur)) for a in alphas]
    fs = evaluator.scores(cands).mean(axis=1)
    j = int(np.argmin(fs))
    if fs[j] < f_cur:
        return cands[j], float(fs[j]), alphas[j]
    return x, f_cur, None