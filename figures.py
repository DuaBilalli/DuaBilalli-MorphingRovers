import os, sys, pickle, pathlib, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = pathlib.Path(__file__).resolve().parent
for sub in ("", "core", "src", "experiments", "validation"):
    p = ROOT / sub
    if p.is_dir() and str(p) not in sys.path: sys.path.insert(0, str(p))

def find(name):
    for sub in ("results", "", "experiments", "data", "validation", "core"):
        p = ROOT / sub / name
        if p.exists(): return p
    raise FileNotFoundError("nuk u gjet: %s" % name)

OUT = ROOT / "figures"
os.makedirs(OUT, exist_ok=True)

import morphing_udp as m, chromosome as ch

BLUE, ORANGE, GREEN = "#2563EB", "#EA7317", "#0E9F6E"   # palete e kontrolluar per daltonizem
INK, MUTED = "#1F2328", "#6B7280"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.linewidth": 0.6, "figure.dpi": 150})

def _save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("ruajtur:", OUT / name, flush=True)

def _traj(x):
    """Trajektoret [harta][skenari] -> (x, y) per nje kromozom."""
    _, det = m.udp.pretty(x, verbose=False)
    return [[(np.array(det[i][j]['x']), np.array(det[i][j]['y'])) for j in range(5)] for i in range(6)]

# ---------- 1. trajektoret: shembulli i ESA-s kundrejt zgjidhjes sime ----------
def fig1(ours_path):
    ours, ex = np.load(ours_path), np.array(m.udp.example(), dtype=float)
    A, B = _traj(ex), _traj(ours)
    fig, ax = plt.subplots(6, 5, figsize=(13, 15.5))
    for i in range(6):
        H = m.udp.env.heightmaps[i].flip(0).numpy()
        for j in range(5):
            a = ax[i][j]; a.imshow(H, origin="lower", cmap="Greys", alpha=0.55)
            p = m.SCENARIO_POSITIONS[i][j].numpy()
            a.plot(*A[i][j], color=ORANGE, lw=1.4, solid_capstyle="round")
            a.plot(*B[i][j], color=BLUE, lw=1.6, solid_capstyle="round")
            a.plot(p[0], p[1], "o", ms=5, color=INK, mec="white", mew=1.0)
            a.plot(p[2], p[3], "D", ms=6, color=GREEN, mec="white", mew=1.0)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title("Skenari %d" % (j + 1), fontsize=9)
            if j == 0: a.set_ylabel("Harta %d" % (i + 1), fontsize=9)
    h = [plt.Line2D([], [], color=ORANGE, lw=2), plt.Line2D([], [], color=BLUE, lw=2),
         plt.Line2D([], [], marker="o", color=INK, ls="", ms=5),
         plt.Line2D([], [], marker="D", color=GREEN, ls="", ms=6)]
    fig.legend(h, ["Shembulli i ESA-s", "Zgjidhja ime", "Pika e uljes", "Mostra"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Trajektoret e rover-it ne 30 skenaret", y=1.012, fontsize=12)
    _save(fig, "fig1_trajektoret.png")

# ---------- 2. harta e shpejtesise, Dijkstra kundrejt vijes se drejte ----------
def fig2(ours_path, n_show=3):
    from core import planner, rollout
    routes = pickle.load(open(find("routes_step5.pkl"), "rb"))
    ours = np.load(ours_path); F = ch.get_masks(ours)
    gain = sorted(routes, key=lambda s: -(routes[s]['t_straight'] / routes[s]['t_plan']))[:n_show]
    fig, ax = plt.subplots(1, n_show, figsize=(4.4 * n_show, 4.6))
    for col, (mp, sc) in enumerate(gain):
        a = ax[col] if n_show > 1 else ax
        sm = planner.SpeedMap(mp, F)
        V = sm.v.max(0)
        im = a.imshow(V, origin="lower", cmap="Blues", vmin=np.percentile(V, 2),
                      vmax=np.percentile(V, 98),
                      extent=[sm.xs[0], sm.xs[-1], sm.ys[0], sm.ys[-1]], aspect="equal")
        p = m.SCENARIO_POSITIONS[mp][sc].numpy()
        a.plot([p[0], p[2]], [p[1], p[3]], color=ORANGE, lw=2, ls="--",
               label="Vija e drejte (%.2f)" % (routes[(mp, sc)]['t_straight'] / routes[(mp, sc)]['tmin']))
        path = routes[(mp, sc)]['path']
        a.plot(path[:, 0], path[:, 1], color=GREEN, lw=2.4,
               label="Dijkstra (%.2f)" % (routes[(mp, sc)]['t_plan'] / routes[(mp, sc)]['tmin']))
        tr = []; f = rollout.simulate(ours, mp, sc, trace=tr)[0]; tr = np.array(tr)
        a.plot(tr[:, 0], tr[:, 1], color=BLUE, lw=2.4, label="Rover-i im (%.2f)" % f)
        a.plot(p[0], p[1], "o", ms=6, color=INK, mec="white", mew=1.0)
        a.plot(p[2], p[3], "D", ms=7, color="#B91C1C", mec="white", mew=1.0)
        a.set_title("Harta %d, skenari %d" % (mp + 1, sc + 1))
        a.set_xticks([]); a.set_yticks([])
        a.legend(loc="best", fontsize=8, framealpha=0.9, edgecolor="none")
        if col == n_show - 1:
            cb = fig.colorbar(im, ax=a, fraction=0.04); cb.set_label("shpejtesia me e mire", fontsize=8)
    fig.suptitle("Harta e shpejtesise: vija e drejte, rruga e Dijkstra-s, trajektorja reale (heresa te Tmin)",
                 fontsize=11)
    _save(fig, "fig2_dijkstra.png")

# ---------- 3. kurba e progresit ----------
def fig3(steps):
    from matplotlib.ticker import NullFormatter, NullLocator
    fig, a = plt.subplots(figsize=(8, 4.2))
    y = [v for _, v in steps]; lab = [k for k, _ in steps]
    a.plot(range(len(y)), y, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.2)
    for i, v in enumerate(y):
        a.annotate("%.3f" % v, (i, v), textcoords="offset points", xytext=(0, 9),
                   ha="center", fontsize=8.5, color=INK)
    a.set_xticks(range(len(y))); a.set_xticklabels(lab, rotation=30, ha="right")
    a.set_ylabel("fitness (me i vogel = me mire)"); a.set_yscale("log")
    a.yaxis.set_minor_locator(NullLocator()); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_yticks([1.7, 2, 3, 5, 8]); a.set_yticklabels(["1.7", "2", "3", "5", "8"])
    a.grid(axis="y", color="#E5E7EB", lw=0.6); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.set_title("Fitness pas çdo hapi te zgjidhjes")
    _save(fig, "fig3_progresi.png")

# ---------- 4. nxehtesia e fitnessit per skenar, para dhe pas ----------
def _scores(x):
    """Matrica 6x5 e fitness-it, nga kodi zyrtar."""
    _, det = m.udp.pretty(x, verbose=False)
    return np.array([[det[i][j]['fitness'][0] for j in range(5)] for i in range(6)])

def fig4(after_path):
    A = _scores(np.array(m.udp.example(), dtype=float))
    B = _scores(np.load(after_path))
    vmax = max(A.max(), B.max())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, M, t in ((ax[0], A, "Shembulli i ESA-s (%.3f)" % A.mean()),
                    (ax[1], B, "Zgjidhja ime (%.3f)" % B.mean())):
        im = a.imshow(M, cmap="Blues", vmin=1, vmax=vmax)
        for i in range(6):
            for j in range(5):
                a.text(j, i, "%.2f" % M[i, j], ha="center", va="center", fontsize=8,
                       color="white" if M[i, j] > 0.6 * vmax else INK)
        a.set_xticks(range(5)); a.set_xticklabels(["Sk %d" % (j + 1) for j in range(5)])
        a.set_yticks(range(6)); a.set_yticklabels(["Harta %d" % (i + 1) for i in range(6)])
        a.set_title(t)
        for s in a.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.025).set_label("fitness", fontsize=8)
    fig.suptitle("Fitness per skenar, para dhe pas", fontsize=12)
    _save(fig, "fig4_nxehtesia.png")

# ---------- 5. orari i drejtimit ----------
def fig5(D_path):
    D = np.rad2deg(np.load(D_path)); n = D.shape[1]
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#E5E7EB", ORANGE])
    lim = np.abs(D).max()
    fig, a = plt.subplots(figsize=(2.6 + 0.85 * n, 7.6))
    im = a.imshow(D, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(30):
        for j in range(n):
            a.text(j, i, "%d" % round(D[i, j]), ha="center", va="center", fontsize=6.5, color=INK)
    a.set_xticks(range(n)); a.set_xticklabels(["s%d" % (j + 1) for j in range(n)])
    a.set_yticks(range(30))
    a.set_yticklabels(["H%d-%d" % (k // 5 + 1, k % 5 + 1) for k in range(30)], fontsize=7)
    a.set_xlabel("segmenti i rruges (nga ulja te mostra)")
    for s in a.spines.values(): s.set_visible(False)
    fig.colorbar(im, ax=a, fraction=0.04).set_label("kend devijimi (grade)", fontsize=8)
    a.set_title("Orari i drejtimit: devijimi nga drejtimi i mostres")
    _save(fig, "fig5_orari.png")

# ---------- 6. krahasimi me algoritme te pergjithshme ----------
def fig6(mine=1.7769):
    import csv
    from matplotlib.ticker import NullFormatter, NullLocator
    EMRAT = {"random": "Random search", "hill": "Hill climbing", "es": "(1+1)-ES",
             "de": "Differential evolution", "cma": "sep-CMA-ES"}
    NGJYRAT = {"random": MUTED, "hill": ORANGE, "es": GREEN,
               "de": "#B91C1C", "cma": "#7C3AED"}
    hist = {}
    with open(find("benchmark.csv"), newline="") as f:
        rd = csv.reader(f); next(rd, None)
        for r in rd:
            if len(r) < 3: continue
            k = r[0].strip()
            hist.setdefault(k, ([], []))
            hist[k][0].append(int(r[1])); hist[k][1].append(float(r[2]))
    if not hist: raise ValueError("benchmark.csv pa te dhena")
    fig, a = plt.subplots(figsize=(8.4, 4.8))
    for k in ("random", "hill", "es", "de", "cma"):
        if k not in hist: continue
        xs, ys = hist[k]
        a.plot(xs, ys, color=NGJYRAT[k], lw=1.9, drawstyle="steps-post",
               label="%s (%.4f)" % (EMRAT[k], ys[-1]))
        a.annotate("%.3f" % ys[-1], (xs[-1], ys[-1]), textcoords="offset points",
                   xytext=(5, 0), va="center", fontsize=8, color=NGJYRAT[k])
    a.axhline(mine, color=BLUE, lw=1.6, ls="--")
    a.annotate("Dekompozimi, zgjidhja ime (%.4f)" % mine, (3, mine),
               textcoords="offset points", xytext=(0, 5), fontsize=8.5, color=BLUE)
    a.set_yscale("log")
    a.yaxis.set_minor_locator(NullLocator()); a.yaxis.set_minor_formatter(NullFormatter())
    a.set_yticks([1.7, 2, 3, 5, 8, 10]); a.set_yticklabels(["1.7", "2", "3", "5", "8", "10"])
    a.set_xlim(1, 168)
    a.set_xlabel("numri i vleresimeve te funksionit")
    a.set_ylabel("fitness me i mire deri atehere (me i vogel = me mire)")
    a.grid(axis="y", color="#E5E7EB", lw=0.6); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.legend(loc="lower right", fontsize=8.5, frameon=False)
    a.set_title("Konvergjenca e algoritmeve te pergjithshme, buxhet 150 vleresime")
    _save(fig, "fig6_krahasimi.png")

if __name__ == "__main__":
    BEST = find("best_seg8.npy")
    STEPS = [("shembulli", 7.932), ("3 kontrolluesi", 2.361), ("4 maskat", 2.202),
             ("6 kujtesa", 1.983), ("8 orari", 1.8565),
             ("9 tete segmente", 1.8082), ("10 CMA-ES", 1.7769)]
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    todo = [(fig1, (BEST,)), (fig2, (BEST,)), (fig3, (STEPS,)),
            (fig4, (BEST,)), (fig5, (find("D_seg8.npy"),)), (fig6, ())]
    for k, (fn, args) in enumerate(todo, 1):
        if str(k) not in which: continue
        try: fn(*args)
        except Exception as e: print("u kapercye %s: %s" % (fn.__name__, e), flush=True)