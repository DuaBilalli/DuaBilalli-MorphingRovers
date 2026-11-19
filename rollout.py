"""simulim i 1 skenari i ngjajshem me run_single_scenario te ESA-s por:
   - mund te zevendesoj kthesen e rrjetit me 1 'ekspert' (ndjekja e rruges)
   - mund te regjistroj hyrjet e rrjetit dhe kthesen e ekspertit (per imitim)"""
import numpy as np, torch
from math import atan2
import morphing_udp as m

class PathFollower:
    """eksperti: kthehu drejt nje pike pak me perpara ne rrugen e planifikuar"""
    def __init__(self, path, lookahead=20.0):
        self.path = np.asarray(path, dtype=float); self.look = lookahead; self.i = 0
        seg = np.linalg.norm(np.diff(self.path, axis=0), axis=1)
        self.cum = np.concatenate([[0], np.cumsum(seg)]) # distanca gjate rruges

    def command(self, pos, angle):
        """kthen vleren e daljes se ktheses ne [-1,1] (shumezohet me pi/4 nga simulatori)"""
        d = np.linalg.norm(self.path[self.i:self.i + 12] - pos, axis=1) # kerko vetem perpara
        self.i += int(np.argmin(d))
        target_s = self.cum[self.i] + self.look
        j = min(int(np.searchsorted(self.cum, target_s)), len(self.path) - 1)
        tgt = self.path[j] if j > self.i else self.path[-1]
        want = atan2(tgt[1] - pos[1], tgt[0] - pos[0])
        diff = m.minimal_angle_diff(want, angle)
        return float(np.clip(diff / m.MAX_DA, -1, 1))

def simulate(x, map_id, sc, expert=None, record=False, drive=True, trace=None, switch_rule=None):
    """kthen (fitness i skenarit, lista e mostrave), moster = (pamja 89x89, gjendja, h_prev, kthesa e ekspertit)"""
    rover = m.Rover(x); env = m.udp.env
    p = m.SCENARIO_POSITIONS[map_id][sc]
    pos = p[0:2].clone(); goal = p[2:4]
    b = m.MIN_BORDER_DISTANCE; rows, cols = env.heightmap_sizes[map_id]
    rover.reset(pos)
    dvec = goal - rover.position; d0 = dvec.norm(); tmin = d0 / m.MAX_VELOCITY
    samples = []
    for t in range(m.SIM_TIME_STEPS):
        if trace is not None: trace.append((rover.position[0].item(), rover.position[1].item(), rover.angle, rover.current_mode))
        rover_view, mode_view = env.extract_local_view(rover.position, rover.angle, map_id)
        angle_to = atan2(dvec[1], dvec[0])
        state = torch.Tensor([rover.mode_efficiency, rover.cooldown / m.MODE_COOLDOWN,
                              m.minimal_angle_diff(angle_to, rover.angle) / np.pi,
                              float(dvec.norm() / d0), rover.angle / np.pi / 2] + rover.onehot_representation_of_mode)
        h_prev = rover.latent_state
        switch, turn, rover.latent_state = rover.Control(rover_view, state, h_prev)
        turn = float(turn.detach().numpy()[0])
        if expert is not None:
            e = expert.command(rover.position.numpy(), rover.angle)
            if record: samples.append((rover_view.numpy().astype(np.float16), state.numpy(), h_prev.numpy().reshape(-1), e))
            if drive: turn = e          # drive=False: eksperti vetëm etiketon, rrjeti drejton
        vf = rover.velocity_calculation(mode_view); rover.mode_efficiency = vf
        if switch_rule is not None: switch = 1.0 if switch_rule(vf, rover.cooldown, rover.current_mode, t) else -1.0
        if rover.cooldown == 0 and switch > 0:
            new = rover.get_best_mode(mode_view)
            if new != rover.current_mode: rover.cooldown = m.MODE_COOLDOWN + 1
            rover.current_mode = new
        if rover.cooldown > 0: rover.cooldown -= 1
        rover.position.data = rover.position + m.MAX_DV * vf * rover.direction
        rover.angle = rover.angle + m.MAX_DA * turn
        dvec = goal - rover.position
        dist = dvec.norm()
        if not (b <= rover.position[0] <= cols - b and b <= rover.position[1] <= rows - b):
            return float((1 + dist / d0) * m.MAX_TIME / tmin), samples
        if dist <= m.SAMPLE_RADIUS:
            return float(t / tmin), samples
    return float((1 + dist / d0) * m.MAX_TIME / tmin), samples