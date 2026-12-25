"""Environment construction, observation layout and seed splits."""
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import gymnasium as gym  # noqa: E402
import gymnasium_robotics  # noqa: E402
import numpy as np  # noqa: E402

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchPickAndPlace-v4"
MAX_STEPS = 50  # standard Fetch episode budget (2 s of simulated time at dt=0.04)

# Disjoint seed ranges. Test seeds are never used for data collection, training or tuning.
SEEDS = {
    "train": range(0, 10_000),
    "val": range(100_000, 101_000),
    "test": range(200_000, 201_000),
}

# Layout of the 25-d 'observation' vector (gymnasium_robotics fetch_env._get_obs)
GRIP_POS = slice(0, 3)
OBJ_POS = slice(3, 6)
OBJ_REL = slice(6, 9)  # object_pos - grip_pos
FINGERS = slice(9, 11)  # finger joint positions; sum ~= opening width


def seeds(split, n):
    r = SEEDS[split]
    assert n <= len(r), f"split {split} only has {len(r)} seeds"
    return list(r[:n])


def make_env(render=False, max_steps=MAX_STEPS):
    return gym.make(ENV_ID, render_mode="rgb_array" if render else None, max_episode_steps=max_steps)


def flat_obs(obs):
    """Policy input: robot/object state + desired goal (28-d)."""
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


def goal_distance(obs):
    return float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
