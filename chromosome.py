"""Pozicionet e pjeseve te vektorit te vendimit (19133 elemente) nga kodi i ESA"""
import numpy as np
import morphing_udp as m

N_MASK = m.NUM_MODE_PARAMETERS # 484
N_BIAS = m.NUM_BIASES # 146
N_W = m.NUM_WEIGHTS # 18496
N_NN = m.NUM_NN_PARAMS # 18642
N_HYPER = 7
N_TOTAL = N_MASK + N_NN + N_HYPER # 19133

S = m.NETWORK_SETUP
H1, H2, H3 = S['state_neurons'], S['hidden_neurons'][0], S['hidden_neurons'][1]
N_STATE = m.NUMBER_OF_MODES + 5 # 9 hyrje tgjendjes
CONV = m.CONV_SIZE # 256

# rendi i biaseve dhe peshave = rendi i shtresave ne Controller (rrjeti i ESA)
BIAS_LAYOUT = [('inp', H1), ('conv', S['filters']), ('conv2', S['filters1']),
               ('lin3', H2), ('lin4', H3), ('out', 2)]
W_LAYOUT = [('inp', (H1, N_STATE)), ('conv', (S['filters'], 1, S['kernel_size'], S['kernel_size'])),
            ('conv2', (S['filters1'], S['filters'], S['kernel_size1'], S['kernel_size1'])),
            ('lin2', (H2, CONV)), ('lin3', (H2, H1)), ('lin4', (H3, H2)),
            ('recurr', (H3, H3)), ('out', (2, H3))]

def _offsets(layout, start):
    out, pos = {}, start
    for name, shape in layout:
        n = int(np.prod(shape))
        out[name] = (pos, pos + n, shape)
        pos += n
    return out, pos

BIAS, _end = _offsets(BIAS_LAYOUT, N_MASK)
assert _end == N_MASK + N_BIAS
W, _end = _offsets(W_LAYOUT, N_MASK + N_BIAS)
assert _end == N_MASK + N_NN
HYPER = (N_MASK + N_NN, N_TOTAL)

def empty():
    """Vektor bosh: maska 0 (qendra 1e-16), rrjet 0, hiperparametra 0"""
    x = np.zeros(N_TOTAL)
    for c in m.MASK_CENTRES: x[c] = m.CENTRE_MIN
    return x

def set_masks(x, masks):      x[:N_MASK] = np.asarray(masks).reshape(-1)
def get_masks(x):             return x[:N_MASK].reshape(m.NUMBER_OF_MODES, m.MASK_SIZE, m.MASK_SIZE)
def bias(x, name):            a, b, s = BIAS[name]; return x[a:b]
def weight(x, name):          a, b, s = W[name]; return x[a:b].reshape(s)
def set_hyper(x, h):          x[HYPER[0]:HYPER[1]] = h