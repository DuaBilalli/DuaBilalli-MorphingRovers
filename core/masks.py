"""Gjen 4 maska qe e bejne roverin sa me te shpejt mbi copat e terrenit"""
import numpy as np, torch
import morphing_udp as m

EPS = m.EPS_C

def velocity(F, T):
    """funksioni zyrtar i shpejtesise per shume maska dhe copa F:[k,121] T:[n,121] -> [k,n"""
    fn = F.norm(dim=1, keepdim=True); tn = T.norm(dim=1, keepdim=True) # [k,1], [n,1]
    lum = (2 * fn * tn.T + EPS) / (fn**2 + tn.T**2 + EPS) # [k,n]
    diff = (F / fn)[:, None, :] - (T / tn)[None, :, :] # [k,n,121]
    dist = (2 - diff.norm(dim=2)) * 0.5
    metric = (1 - dist * lum.sqrt()) * 2
    return 1 / (1 + metric**3)

def time_cost(F, T, w):
    """koha relative e udhetimit: mesatarja e peshuar e 1/v me formen me te mire per cdo cope"""
    v = velocity(F, T).max(dim=0).values
    return (w / v).sum() / w.sum()

def seed_kmeanspp(T, w, k=4, rng=None):
    """nisje k-means++: çdo maske e re zgjidhet aty ku roveri humb me shume kohe"""
    rng = rng or np.random.default_rng(0)
    idx = [rng.integers(len(T))]
    for _ in range(1, k):
        F = T[idx]
        loss = (1 / velocity(F, T).max(dim=0).values - 1).numpy() * w.numpy()
        idx.append(rng.choice(len(T), p=loss / loss.sum()))
    return T[idx].clone()

def as_tensors(patches_per_scenario):
    """bashkon copat e te gjithe skenareve, pesha e çdo cope = 1/n_i qe cdo skenar te peshoj njejte"""
    T = torch.tensor(np.concatenate(patches_per_scenario), dtype=torch.float32)
    w = torch.tensor(np.concatenate([np.full(len(p), 1.0 / len(p)) for p in patches_per_scenario]), dtype=torch.float32)
    return T, w

def fit(patches_per_scenario, k=4, iters=300, lr=0.02, seed=0, verbose=True, init=None):
    """patches_per_scenario: liste matricash [n_i x 121], kthen maskat [k,11,11] dhe koston e kohes"""
    T, w = as_tensors(patches_per_scenario)
    F = (torch.tensor(np.asarray(init).reshape(k, -1), dtype=torch.float32) if init is not None
         else seed_kmeanspp(T, w, k, np.random.default_rng(seed))).requires_grad_(True)
    opt = torch.optim.Adam([F], lr=lr)
    best, best_F = float('inf'), None
    for it in range(iters):
        opt.zero_grad(); J = time_cost(F, T, w); J.backward(); opt.step()
        if J.item() < best: best, best_F = J.item(), F.detach().clone()
        if verbose and it % 50 == 0: print("  iter %3d  kosto kohe %.4f" % (it, J.item()))
    F = best_F.numpy().reshape(k, m.MASK_SIZE, m.MASK_SIZE)
    return F, best

def fit_assigned(patches_by_mode, init, iters=200, lr=0.02, verbose=False):
    """update i Lloyd: cdo maske ripershtatet vec te copat ku ajo forme u perdor vertet
    patches_by_mode[i] = liste matricash [n x 121] (1 per skenar), kthen maskat [k,11,11]"""
    k = len(init)
    F = torch.tensor(np.asarray(init).reshape(k, -1), dtype=torch.float32).requires_grad_(True)
    data = []
    for i in range(k):
        ps = [p for p in patches_by_mode[i] if len(p)]
        data.append(as_tensors(ps) if ps else None)
    opt = torch.optim.Adam([F], lr=lr)
    best, bF = float('inf'), F.detach().clone()
    for it in range(iters):
        J = 0.0
        for i in range(k):
            if data[i] is None: continue
            T, w = data[i]
            v = velocity(F[i:i+1], T)[0]
            J = J + (w / v).sum() / w.sum()
        opt.zero_grad(); J.backward(); opt.step()
        if J.item() < best: best, bF = J.item(), F.detach().clone()
        if verbose and it % 50 == 0: print("   iter %3d kosto %.4f" % (it, J.item()))
    out = bF.numpy().reshape(k, m.MASK_SIZE, m.MASK_SIZE)
    out = np.clip(out, m.FLOAT_MIN, m.FLOAT_MAX)
    c = m.MASK_SIZE // 2
    out[:, c, c] = np.maximum(out[:, c, c], m.CENTRE_MIN) # qendra duhet >0
    return out