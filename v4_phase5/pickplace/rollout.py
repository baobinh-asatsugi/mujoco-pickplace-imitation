"""Episode rollout with per-step logging, metrics and failure-mode classification."""
import time

import numpy as np

from .env import FINGERS, GRIP_POS, MAX_STEPS, OBJ_POS, goal_distance

LIFT_EPS = 0.01  # object counts as lifted if raised >1 cm above its start height
MOVE_EPS = 0.02  # object counts as displaced if moved >2 cm in the plane


def _holding(o, closed_width=0.054):
    rel = o[OBJ_POS] - o[GRIP_POS]
    return (np.linalg.norm(rel[:2]) < 0.02 and -0.035 < rel[2] < 0.01
            and o[FINGERS].sum() < closed_width)


def perturb_object(env, rng, shift):
    """Move the block by a random planar offset of magnitude `shift` after reset."""
    u = env.unwrapped
    qpos = u._utils.get_joint_qpos(u.model, u.data, "object0:joint").copy()
    ang = rng.uniform(0, 2 * np.pi)
    qpos[:2] += shift * np.array([np.cos(ang), np.sin(ang)])
    u._utils.set_joint_qpos(u.model, u.data, "object0:joint", qpos)
    u._mujoco.mj_forward(u.model, u.data)
    return u._get_obs()


def run_episode(env, policy, seed, obs_noise=0.0, obj_shift=0.0, record=None, frames=None,
                max_steps=MAX_STEPS):
    """Roll out one episode.

    obs_noise: std (m) of Gaussian noise added to the position-like entries the policy sees.
    obj_shift: planar displacement (m) applied to the block right after reset.
    record: optional list; (obs, expert-free) observation dicts are appended for relabelling.
    frames: optional list; rendered RGB frames are appended.
    """
    rng = np.random.default_rng(seed + 7919)
    obs, _ = env.reset(seed=seed)
    if obj_shift > 0:
        obs = perturb_object(env, rng, obj_shift)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    o0 = obs["observation"].copy()
    lifted = held = False
    first_success = None
    latencies = []
    info = {"is_success": 0.0}
    for t in range(max_steps):
        seen = obs
        if obs_noise > 0:
            seen = {k: v.copy() for k, v in obs.items()}
            seen["observation"][:11] += rng.normal(0, obs_noise, 11)
            seen["observation"][6:9] = seen["observation"][3:6] - seen["observation"][0:3]
        if record is not None:
            record.append({k: v.copy() for k, v in seen.items()})
        if frames is not None:
            frames.append(env.render())
        t0 = time.perf_counter()
        a = policy(seen)
        latencies.append(time.perf_counter() - t0)
        obs, _, _, _, info = env.step(a)
        o = obs["observation"]
        lifted |= bool(o[5] > o0[5] + LIFT_EPS)
        held |= bool(_holding(o))
        if info["is_success"] and first_success is None:
            first_success = t + 1
    if frames is not None:
        frames.append(env.render())
    o = obs["observation"]
    success = bool(info["is_success"])
    moved = float(np.linalg.norm(o[3:5] - o0[3:5]))
    if success:
        mode = "success"
    elif _holding(o) and lifted:
        mode = "held_not_at_goal"
    elif lifted or held:
        mode = "dropped_or_released"
    elif moved > MOVE_EPS:
        mode = "pushed_no_grasp"
    else:
        mode = "missed_object"
    return {
        "seed": int(seed),
        "success": success,
        "first_success_step": first_success,
        "steps": first_success if first_success is not None else max_steps,
        "final_goal_dist": goal_distance(obs),
        "latency_ms_mean": 1e3 * float(np.mean(latencies)),
        "failure_mode": mode,
    }
