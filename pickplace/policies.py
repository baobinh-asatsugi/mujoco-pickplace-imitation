"""Policies. All map a Fetch observation dict to a 4-d action in [-1, 1]:
(dx, dy, dz) end-effector displacement command (x0.05 m in the env) and gripper (+1 open, -1 close)."""
import numpy as np

from .env import FINGERS, GRIP_POS, OBJ_POS


class RandomPolicy:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        return self.rng.uniform(-1, 1, size=4).astype(np.float32)


class ScriptedExpert:
    """Stateless, deterministic waypoint controller.

    It is a pure function of the current observation (no internal phase variable). That matters
    for imitation learning: a memoryless MLP can in principle represent it, and it can relabel any
    state the learner visits (needed for DAgger-style correction).

    Phases (inferred from the observation every step):
      approach  - open gripper, move above the object (rise first if low and far)
      descend   - open gripper, go down to the object
      grasp     - object between the fingers: stop and close
      transport - object held (fingers closed on it): move so the *object* reaches the goal
    """

    name = "expert"

    def __init__(self, gain=10.0, hover=0.06, xy_tol=0.01, grasp_tol=0.02,
                 hold_z=(-0.035, 0.01), closed_width=0.054):
        self.gain = gain
        self.hover = hover
        self.xy_tol = xy_tol
        self.grasp_tol = grasp_tol
        self.hold_z = hold_z  # the block hangs ~2 cm below the grip point when held
        self.closed_width = closed_width

    def reset(self, seed=None):
        pass

    def phase(self, obs):
        o = obs["observation"]
        rel = o[OBJ_POS] - o[GRIP_POS]
        width = float(o[FINGERS].sum())
        xy_err = float(np.linalg.norm(rel[:2]))
        holding = (xy_err < self.grasp_tol and self.hold_z[0] < rel[2] < self.hold_z[1]
                   and width < self.closed_width)
        if holding:
            return "transport"
        if xy_err < self.grasp_tol and abs(rel[2]) < self.grasp_tol:
            return "grasp"
        if xy_err > self.xy_tol:
            return "approach"
        return "descend"

    def __call__(self, obs):
        o = obs["observation"]
        grip, obj, goal = o[GRIP_POS], o[OBJ_POS], obs["desired_goal"]
        ph = self.phase(obs)
        if ph == "approach":
            target = obj + np.array([0.0, 0.0, self.hover])
            if grip[2] < obj[2] + self.hover * 0.5:
                target[:2] = grip[:2] + 0.3 * (obj[:2] - grip[:2])
            g = 1.0
        elif ph == "descend":
            target, g = obj.copy(), 1.0
        elif ph == "grasp":
            target, g = grip.copy(), -1.0
        else:  # transport: place the object (not the gripper) on the goal
            target, g = grip + (goal - obj), -1.0
        dpos = np.clip(self.gain * (target - grip), -1.0, 1.0)
        return np.append(dpos, g).astype(np.float32)
