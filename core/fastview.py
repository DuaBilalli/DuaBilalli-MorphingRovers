"""Nxjerrje e shpejte (vektorizuar) e copes 11x11 nen rover identike me udp.env.extract_local_view"""
import numpy as np, torch, torch.nn.functional as Fn
import morphing_udp as m

R = m.MODE_VIEW_LEFT # 5
_off = torch.arange(-R, R + 1, dtype=torch.float32)
OFF_V, OFF_U = torch.meshgrid(_off, _off, indexing='ij') # rreshta (poshte), kolona (djathtas)

def mode_views(map_id, positions, headings):
    """positions: [n,2] (x,y) si ne simulator headings: [n] rad kthen [n,121] (qendra = 1)"""
    H = m.udp.env.heightmaps[map_id]
    rows, cols = H.shape
    pos = torch.as_tensor(np.asarray(positions), dtype=torch.float32)
    col = torch.round(pos[:, 0]); row = rows - torch.round(pos[:, 1])
    ang = torch.as_tensor(np.asarray(headings), dtype=torch.float32)
    a = np.pi / 2 - ang
    ca, sa = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
    u = ca * OFF_U - sa * OFF_V; v = sa * OFF_U + ca * OFF_V # rrotullimi i offsets
    xs = col[:, None, None] + u; ys = row[:, None, None] + v # pozicionet burim ne harte
    grid = torch.stack([(2 * xs + 1) / cols - 1, (2 * ys + 1) / rows - 1], dim=-1) # [n,11,11,2]
    out = Fn.grid_sample(H[None, None], grid.reshape(1, -1, 11, 2),
                         mode='bilinear', padding_mode='zeros', align_corners=False)
    mv = out.reshape(len(pos), 11, 11)
    mv = mv - mv[:, R, R][:, None, None] + 1
    return mv.reshape(len(pos), -1)