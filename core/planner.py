"""Rruga me e shpejte ne kohe: harte shpejtesie (8 drejtime) + Dijkstra mbi rrjete"""
import heapq, numpy as np, torch
import morphing_udp as m
from . import fastview, masks as mk

STEP = 8 # rrjeta: nje nyje çdo 8 piksela
DIRS = np.array([(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)]) # 8 fqinje (dx,dy)
HEAD = np.arctan2(DIRS[:,1], DIRS[:,0]) # kendi i cdo drejtimi
DLEN = np.linalg.norm(DIRS, axis=1) * STEP # gjatesia e brinjes ne piksela

class SpeedMap:
    """v[d, iy, ix] = shpejtesia me e mire (nga 4 maskat) ne nyjen (ix,iy) duke ecur ne drejtim d"""
    def __init__(self, map_id, F):
        rows, cols = m.udp.env.heightmap_sizes[map_id]
        b = m.MIN_BORDER_DISTANCE
        self.xs = np.arange(b, cols - b + 1, STEP); self.ys = np.arange(b, rows - b + 1, STEP)
        X, Y = np.meshgrid(self.xs, self.ys)
        pos = np.stack([X.ravel(), Y.ravel()], 1)
        Ft = torch.tensor(F.reshape(4, -1), dtype=torch.float32)
        self.v = np.empty((8, len(self.ys), len(self.xs)), dtype=np.float32)
        for d in range(8):
            T = fastview.mode_views(map_id, pos, np.full(len(pos), HEAD[d]))
            self.v[d] = mk.velocity(Ft, T).max(0).values.numpy().reshape(len(self.ys), len(self.xs))
        self.map_id = map_id

    def node(self, p):
        return (int(round((p[0] - self.xs[0]) / STEP)), int(round((p[1] - self.ys[0]) / STEP)))

    def point(self, n):
        return np.array([self.xs[n[0]], self.ys[n[1]]], dtype=float)

    def dijkstra(self, start, goal):
        """kthen (rruga si liste pikash, koha e planifikuar ne hapa)"""
        s, g = self.node(start), self.node(goal)
        nx, ny = len(self.xs), len(self.ys)
        dist = np.full((ny, nx), np.inf); dist[s[1], s[0]] = 0
        prev = {}
        pq = [(0.0, s)]
        while pq:
            t, (x, y) = heapq.heappop(pq)
            if (x, y) == g: break
            if t > dist[y, x]: continue
            for d in range(8):
                dx, dy = DIRS[d]; x2, y2 = x + dx, y + dy
                if not (0 <= x2 < nx and 0 <= y2 < ny): continue
                v = 0.5 * (self.v[d, y, x] + self.v[d, y2, x2])
                t2 = t + DLEN[d] / (m.MAX_VELOCITY * v)
                if t2 < dist[y2, x2]:
                    dist[y2, x2] = t2; prev[(x2, y2)] = (x, y); heapq.heappush(pq, (t2, (x2, y2)))
        path, n = [g], g
        while n != s: n = prev[n]; path.append(n)
        return [self.point(n) for n in path[::-1]], float(dist[g[1], g[0]])


def plan_all(F, scenarios, verbose=True):
    """per cdo skenar: rruga Dijkstra dhe koha e saj krahasuar me vijen e drejte, kthen dict"""
    out, maps = {}, {}
    for (mp, sc) in scenarios:
        if mp not in maps: maps[mp] = SpeedMap(mp, F)
        sm = maps[mp]
        p = m.SCENARIO_POSITIONS[mp][sc].numpy(); start, goal = p[0:2], p[2:4]
        path, t_plan = sm.dijkstra(start, goal)
        L = np.linalg.norm(goal - start); tmin = L / m.MAX_VELOCITY
        # koha e vijes se drejte me te njejten harte shpejtesie (nyjet me te aferta)
        n = int(L // STEP) + 1; pts = start + np.outer(np.linspace(0, 1, n), goal - start)
        h = np.arctan2(*(goal - start)[::-1]); d = int(np.argmin(np.abs(np.angle(np.exp(1j * (HEAD - h))))))
        vs = np.array([sm.v[d, sm.node(q)[1], sm.node(q)[0]] for q in pts])
        t_str = (L / (n - 1)) * np.sum(1 / (m.MAX_VELOCITY * 0.5 * (vs[1:] + vs[:-1])))
        out[(mp, sc)] = dict(path=np.array(path), t_plan=t_plan, t_straight=t_str, tmin=tmin)
        if verbose: print("harta %d sk %d | vije e drejte %.2f | Dijkstra %.2f (x Tmin)" % (mp+1, sc+1, t_str/tmin, t_plan/tmin))
    return out