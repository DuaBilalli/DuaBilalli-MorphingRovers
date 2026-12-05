"""Kontrolluesi i ndertuar: roveri kthehet drejt mostres dhe nderron formen sa here lejohet"""
import numpy as np
from . import chromosome as ch

IDENTITY = 3 # Hardtanh: y = x per x ne [-1, 1] pra nuk e ndryshon sinjalin
def pure_pursuit(x, gain=4.0):
    """shkruan ne x rrjetin: dalja e ktheses = gain * (kendi drejt mostres / pi), dalja e formes = +1
    hyrja s[2] = kend/pi eshte ne [-1,1] me gain=4 kthesa behet clamp(kend, -pi/4, pi/4)"""
    ch.set_hyper(x, [0, 0, 0, IDENTITY, 0, IDENTITY, IDENTITY]) # a2,a4,a5 = identitet
    ch.weight(x, 'inp')[0, 2] = 1.0 # s[2] -> neuroni 0 i h1
    ch.weight(x, 'lin3')[0, 0] = 1.0 # h1[0] -> h2[0]
    ch.weight(x, 'lin4')[0, 0] = 1.0 # h2[0] -> h3[0]
    ch.weight(x, 'out')[1, 0] = gain # h3[0] -> dalja e ktheses
    ch.bias(x, 'out')[0] = 1.0 # dalja e formes gjithmone > 0: nderro kur mundesh
    return x

def scenario_memory(x, codes, deltas, gain=4.0, K=100.0):
    """lidh ne rrjet identifikimin e skenarit dhe nje kend devijimi delta_k per secilin
    codes[k] = kendi fillestar drejt mostres / pi (unik), deltas[k] = devijimi (rad)
    Perdor neuronet 1,2 te h1, 1,2 te h2 dhe 1.. te h3, neuroni 0 i cdo shtrese mbetet pure pursuit"""
    codes, deltas = np.asarray(codes, float), np.asarray(deltas, float)
    order = np.argsort(codes); c, d = codes[order], deltas[order]
    W_inp, W_lin3, W_lin4, W_rec, W_out = (ch.weight(x, n) for n in ('inp', 'lin3', 'lin4', 'recurr', 'out'))
    b_inp, b_lin3, b_lin4, b_out = (ch.bias(x, n) for n in ('inp', 'lin3', 'lin4', 'out'))
    # h1[1] = A = hardtanh(1 - 20 v): 1 vetem ne hapin e pare (v = 0), -1 pastaj
    W_inp[1, 0] = -20.0; b_inp[1] = 1.0
    # h2[1] = hardtanh(s2 + A - 1), h2[2] = hardtanh(A - 1),  h2[1]-h2[2] = s2 ne t=0, 0 pastaj
    W_lin3[1, 0] = 1.0; W_lin3[1, 1] = 1.0; b_lin3[1] = -1.0
    W_lin3[2, 1] = 1.0; b_lin3[2] = -1.0
    # h3[1] = M: kujtesa, M(t+1) = hardtanh(M(t) + h2[1] - h2[2]) -> mban kodin e skenarit (|kod| < 1)
    W_lin4[1, 1] = 1.0; W_lin4[1, 2] = -1.0; W_rec[1, 1] = 1.0
    # shkallet: per cdo kufi mes dy kodeve fqinje me delta te ndryshme, neuron g = hardtanh(K*(M - prag))
    # delta_k = sum(c_i * sign(M_k - prag_i)) + bias
    # c_i = (d_(i+1) - d_i) / 2
    scale = gain / np.pi # dalja = gain*(s2 + delta/pi)
    n = 2
    for i in range(len(c) - 1):
        if abs(d[i + 1] - d[i]) < 1e-9: continue
        thr = 0.5 * (c[i] + c[i + 1]); gap = c[i + 1] - c[i]
        ci = 0.5 * (d[i + 1] - d[i]) * scale
        assert n < ch.H3, "nuk mjaftojne neuronet e h3"
        W_rec[n, 1] = K; b_lin4[n] = -K * thr
        if K * gap / 2 >= 1.0:
            W_out[1, n] = ci; n += 1
        else:
            W_rec[n + 1, n] = K; W_out[1, n + 1] = ci; n += 2
    b_out[1] = 0.5 * (d[0] + d[-1]) * scale
    return x

def progress_offsets(x, codes, D, gain=4.0, Kc=100.0, Kp=100.0, Kg=100.0):
    """lidh ne rrjet 1 orar drejtimi: per skenarin k dhe segmentin j te rruges, kendi D[k,j]
    segmenti vjen nga progresi u = 1 - d/d0 (n segmente te barabarta)
    kodi i skenarit (kendi fillestar/pi) lexohet ne hapin e 1 dhe ruhet ne shtresen rekurrente
    kerkon qe pure_pursuit(x, gain) te jete zbatuar paraprakisht"""
    codes = np.asarray(codes, float); D = np.asarray(D, float)
    K, n = D.shape
    S = np.pi / 2 
    W_inp, W_lin3, W_lin4, W_rec, W_out = (ch.weight(x, s) for s in ('inp','lin3','lin4','recurr','out'))
    b_inp, b_lin3, b_lin4, b_out = (ch.bias(x, s) for s in ('inp','lin3','lin4','out'))

    # h1: detektori i hapit te 1, shkallet e kodit, pragjet e progresit
    iA = 1
    W_inp[iA, 0] = -20.0; b_inp[iA] = 1.0  # A = +1 vetem kur v = 0 (hapi i 1), -1 pastaj
    order = np.argsort(codes); cs = codes[order]
    thr = 0.5 * (cs[:-1] + cs[1:]); J = len(thr)
    iC = 2
    for i, t in enumerate(thr):
        W_inp[iC + i, 2] = Kc; b_inp[iC + i] = -Kc * t # a_i = hardtanh(Kc*(s2 - t_i))
    iP = iC + J
    u_thr = np.arange(1, n) / n
    for j, ut in enumerate(u_thr):
        W_inp[iP + j, 3] = -Kp; b_inp[iP + j] = Kp * (1.0 - ut) # P_j = hardtanh(Kp*(u - u_j))
    assert iP + n - 1 <= ch.H1, "nuk mjaftojne neuronet e h1"

    # peshat qe riprodhojne saktesisht vlerat e deshiruara te 30 kodet (sistem linear 30x30)
    B = np.column_stack([np.clip(Kc * (codes - t), -1, 1) for t in thr] + [np.ones(K)])
    Wg = np.linalg.solve(B, D / S) # [J+1, n]: kolona j = peshat e segmentit j

    # h2: cifti i mbylljes per cdo segment + percjellesi i pragut
    p0 = 1
    for j in range(n):
        p, q = p0 + 2 * j, p0 + 2 * j + 1
        W_lin3[p, iA] = 1.0; b_lin3[p] = -1.0 + Wg[J, j]
        W_lin3[p, iC:iC + J] = Wg[:J, j] # h2[p] = hardtanh(G_j + A - 1)
        W_lin3[q, iA] = 1.0; b_lin3[q] = -1.0 # h2[q] = hardtanh(A - 1)
    r0 = p0 + 2 * n
    for j in range(n - 1):
        W_lin3[r0 + j, iP + j] = 1.0 # percjell P_j te h3
    assert r0 + n - 1 <= ch.H2, "nuk mjaftojne neuronet e h2"

    # h3: kujtesat M_j dhe portat e segmenteve
    C = gain * S / np.pi # shkalla e daljes
    M0 = 1
    for j in range(n):
        Mj = M0 + j
        W_lin4[Mj, p0 + 2 * j] = 1.0; W_lin4[Mj, p0 + 2 * j + 1] = -1.0
        W_rec[Mj, Mj] = 1.0 # M_j(t+1) = M_j(t) + G_j*[hapi i 1]
    g0 = M0 + n
    for j in range(1, n):
        G, R = g0 + 2 * (j - 1), g0 + 2 * (j - 1) + 1
        W_rec[G, M0 + j] = 1.0; W_rec[G, M0 + j - 1] = -1.0
        W_lin4[G, r0 + j - 1] = Kg; b_lin4[G] = -Kg  # porta: kalon (M_j - M_{j-1}) vetem kur u >= u_j
        W_lin4[R, r0 + j - 1] = Kg; b_lin4[R] = -Kg
        W_out[1, G] = C; W_out[1, R] = -C
    assert g0 + 2 * (n - 1) <= ch.H3, "nuk mjaftojne neuronet e h3"
    W_out[1, M0] = C # segmenti i 1 lexohet direkt
    return x

def progress_schedule(x, codes, D, u_thr=None, gain=4.0, Kc=100.0, Kp=100.0, Kg=100.0, Ka=50.0):
    """si progress_offsets por me ma shume segmente tmundshme (deri 13) dhe pragje tzgjedhshme
    2 kursime neuronesh: pragjet e progresit llogariten nshtresen e dyte (shtresa e 1 con vec distancen relative) dhe neuroni 
    i references i mbylljes se kujteses eshte i njejti per te gjitha segmentet 
    u_thr: pragjet e progresit u = 1 - d/d0 (n-1 vlera rritse); None = te njetrajtshme"""
    codes = np.asarray(codes, float); D = np.asarray(D, float)
    K, n = D.shape
    u_thr = np.arange(1, n) / n if u_thr is None else np.asarray(u_thr, float)
    assert len(u_thr) == n - 1, "duhen n-1 pragje"
    S = np.pi / 2
    W_inp, W_lin3, W_lin4, W_rec, W_out = (ch.weight(x, s) for s in ('inp','lin3','lin4','recurr','out'))
    b_inp, b_lin3, b_lin4, b_out = (ch.bias(x, s) for s in ('inp','lin3','lin4','out'))

    # ---- shtresa 1: detektori i hapit te 1, shkallet e kodit, percjellesi i distances ----
    iA = 1
    W_inp[iA, 0] = -20.0; b_inp[iA] = 1.0
    order = np.argsort(codes); cs = codes[order]
    thr = 0.5 * (cs[:-1] + cs[1:]); J = len(thr)
    iC = 2
    for i, t in enumerate(thr):
        W_inp[iC + i, 2] = Kc; b_inp[iC + i] = -Kc * t
    iS3 = iC + J
    W_inp[iS3, 3] = 1.0 # con d/d0 perpara 
    assert iS3 < ch.H1, "nuk mjaftojne neuronet e shtreses 1"
    B = np.column_stack([np.clip(Kc * (codes - t), -1, 1) for t in thr] + [np.ones(K)])
    Wg = np.linalg.solve(B, D / S)

    # ---- shtresa 2: referenca e perbashket, vlerat e segmenteve, pragjet e progresit ----
    iRef = 1
    W_lin3[iRef, iA] = Ka; b_lin3[iRef] = -Ka # hardtanh(Ka*(A-1)): 0 ne hapin e 1, -1 pastaj
    iV = 2
    for j in range(n):
        W_lin3[iV + j, iA] = Ka; b_lin3[iV + j] = -Ka + Wg[J, j]
        W_lin3[iV + j, iC:iC + J] = Wg[:J, j] # hardtanh(G_j + A - 1)
    iP = iV + n
    for j, ut in enumerate(u_thr):
        W_lin3[iP + j, iS3] = -Kp; b_lin3[iP + j] = Kp * (1.0 - ut) # hardtanh(Kp*(u - u_j))
    assert iP + n - 1 <= ch.H2, "nuk mjaftojne neuronet e shtreses 2"

    # ---- shtresa 3: kujtesat dhe portat ----
    C = gain * S / np.pi
    iM = 1
    for j in range(n):
        W_lin4[iM + j, iV + j] = 1.0; W_lin4[iM + j, iRef] = -1.0
        W_rec[iM + j, iM + j] = 1.0
    iG = iM + n
    for j in range(1, n):
        G, R = iG + 2 * (j - 1), iG + 2 * (j - 1) + 1
        W_rec[G, iM + j] = 1.0; W_rec[G, iM + j - 1] = -1.0
        W_lin4[G, iP + j - 1] = Kg; b_lin4[G] = -Kg
        W_lin4[R, iP + j - 1] = Kg; b_lin4[R] = -Kg
        W_out[1, G] = C; W_out[1, R] = -C
    assert iG + 2 * (n - 1) <= ch.H3, "nuk mjaftojne neuronet e shtreses 3 (n <= 13)"
    W_out[1, iM] = C
    return x