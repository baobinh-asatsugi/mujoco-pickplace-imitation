"""Phase 0: verify dependencies, env reset/step and headless rendering."""
import time

import mujoco
import numpy as np
import torch

from pickplace.env import ENV_ID, make_env

env = make_env(render=True)
obs, _ = env.reset(seed=0)
assert obs["observation"].shape == (25,) and obs["desired_goal"].shape == (3,)
t = time.perf_counter()
for _ in range(50):
    obs, r, term, trunc, info = env.step(env.action_space.sample())
dt = time.perf_counter() - t
frame = env.render()
env.close()
assert frame.shape == (480, 480, 3) and frame.std() > 0
print(f"OK {ENV_ID} | mujoco {mujoco.__version__} | torch {torch.__version__} | "
      f"50 steps in {dt * 1e3:.0f} ms | frame {frame.shape} | truncated={trunc}")
np.testing.assert_equal(trunc, True)
