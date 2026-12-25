"""Sensor faults, a noise-filtered expert, and the paired episode runner."""
import numpy as np

from .env import FINGERS, GRIP_POS, MAX_STEPS, OBJ_POS, goal_distance
from .policies import ScriptedExpert
from .robust import GRASP_STEPS, both_fingers_touch, corrupt

# noise: iid std (m) on gripper/block/finger positions, as in V2. bias: constant error of the block position.
# drift: block-position error growing linearly from 0 to this size at the last step. delay: whole 25-d state, steps.
CONDS = {
    "nominal": {},
    "noise_5mm": dict(noise=.005), "noise_10mm": dict(noise=.010),
    "bias_5mm": dict(bias=.005), "bias_10mm": dict(bias=.010),
    "drift_10mm": dict(drift=.010), "drift_20mm": dict(drift=.020),
    "delay_1": dict(delay=1), "delay_2": dict(delay=2),
    "combined_low": dict(bias=.005, drift=.010, delay=1),
    "combined_low_noise": dict(bias=.005, drift=.010, delay=1, noise=.005),
    "combined_high": dict(bias=.010, drift=.020, delay=2),
}


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


class Sensor:
    """Turns true states into what the policy sees. All randomness depends on the episode seed only."""

    def __init__(self, seed, noise=0.0, bias=0.0, drift=0.0, delay=0):
        self.noise, self.delay = noise, delay
        self.eps = np.random.default_rng(seed + 7919).normal(size=(MAX_STEPS, 11))
        rng = np.random.default_rng(seed + 70_000_000)
        self.bias, self.drift = bias * unit(rng), drift * unit(rng)
        self.buf = []

    def __call__(self, obs, t):
        e = self.noise * self.eps[t]
        e[OBJ_POS] += self.bias + self.drift * t / (MAX_STEPS - 1)
        self.buf.append(corrupt(obs["observation"], e))
        return dict(obs, observation=self.buf[max(0, t - self.delay)])


class FilteredExpert(ScriptedExpert):
    """The scripted expert fed by a predict-correct filter.

    Predict with the measured velocities (already in metres per step in this environment), then correct
    towards the measured position with weight alpha. alpha=1 is the plain expert."""
    name = "expert_filtered"

    def __init__(self, alpha=1.0, **kw):
        super().__init__(**kw)
        self.alpha, self.x = alpha, None

    def reset(self, seed=None):
        self.x = None

    def __call__(self, obs):
        o = obs["observation"]
        z = np.concatenate([o[GRIP_POS], o[OBJ_POS], o[FINGERS]])
        v = np.concatenate([o[20:23], o[14:17] + o[20:23], o[23:25]])  # block velocity is stored relative
        self.x = z.copy() if self.x is None else (1 - self.alpha) * (self.x + v) + self.alpha * z
        o = o.copy()
        o[GRIP_POS], o[OBJ_POS], o[FINGERS] = self.x[:3], self.x[3:6], self.x[6:]
        o[6:9] = o[OBJ_POS] - o[GRIP_POS]
        return super().__call__(dict(obs, observation=o))


def run_episode_v3(env, policy, seed, frames=None, **fault):
    """Same outcome definitions as V2's runner, plus sensor faults. Set gripper/physics on env beforehand."""
    obs, _ = env.reset(seed=seed)
    u, sensor = env.unwrapped, Sensor(seed, **fault)
    policy.reset(seed)
    z0, init = float(obs["observation"][5]), goal_distance(obs)
    run = best = 0
    first = None
    for t in range(MAX_STEPS):
        seen = sensor(obs, t)
        if frames is not None:
            frames.append(env.render())
        obs, _, _, _, info = env.step(policy(seen))
        touch = both_fingers_touch(u.model, u.data)
        run = run + 1 if touch else 0
        best = max(best, run)
        if info["is_success"] and first is None:
            first = t + 1
    if frames is not None:
        frames.append(env.render())
    ok, trivial, grasped = bool(info["is_success"]), init < 0.05, best >= GRASP_STEPS
    mode = (("trivial_success" if ok else "trivial_lost") if trivial else
            ("grasp_transport_success" if grasped else "success_without_grasp") if ok else
            "never_grasped" if not grasped else "held_not_at_goal" if touch else "dropped")
    return {"seed": int(seed), "goal_in_air": bool(obs["desired_goal"][2] > z0 + 0.02),
            "initially_at_goal": trivial, "success": ok, "grasped": grasped,
            "grasp_transport_success": mode == "grasp_transport_success", "outcome": mode,
            "first_success_step": first, "final_goal_dist": goal_distance(obs)}
