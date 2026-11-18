"""Kontrolluesi i ndertuar: roveri kthehet drejt mostres dhe nderron formen sa here lejohet"""
import numpy as np
import chromosome as ch

IDENTITY = 3 # Hardtanh: y = x per x ne [-1, 1] pra nuk e ndryshon sinjalin
def pure_pursuit(x, gain=4.0):
    """shkruan ne x rrjetin: dalja e kthesës = gain * (kendi drejt mostres / pi), dalja e formës = +1
    hyrja s[2] = kend/pi eshte ne [-1,1]
    me gain=4 kthesa behet clamp(kend, -pi/4, pi/4)"""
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
        assert n < ch.H3, "nuk mjaftojnë neuronet e h3"
        W_rec[n, 1] = K; b_lin4[n] = -K * thr
        if K * gap / 2 >= 1.0:
            W_out[1, n] = ci; n += 1
        else:
            W_rec[n + 1, n] = K; W_out[1, n + 1] = ci; n += 2
    b_out[1] = 0.5 * (d[0] + d[-1]) * scale
    return x