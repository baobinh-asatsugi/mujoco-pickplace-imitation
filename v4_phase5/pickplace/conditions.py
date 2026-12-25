"""Frozen physics ranges and test conditions."""
import numpy as np

TRAIN_MASS, TRAIN_FRICTION = (0.5, 2.0), (0.5, 1.5)
STRESS_MASS, STRESS_FRICTION = (2.0, 4.0), (0.02, 0.1)
TEST = range(400_000, 400_300)
#            noise (m), physics, episodes
CONDS = {"nominal": (0.0, None, 300), "noise": (0.010, None, 300), "physics": (0.0, "train", 300),
         "combined": (0.010, "train", 300), "stress_physics": (0.0, "stress", 200),
         "stress_combined": (0.010, "stress", 200)}


def draw(seed, kind):
    """(mass scale, friction scale) for an episode; depends on the seed only, so it is paired."""
    if kind is None:
        return 1.0, 1.0
    a, b = np.random.default_rng(seed + 90_000_000).random(2)
    if kind == "train":
        lo, hi = TRAIN_MASS
        fl, fh = TRAIN_FRICTION
        return float(lo + a * (hi - lo)), float(fl + b * (fh - fl))
    lo, hi = STRESS_MASS
    fl, fh = np.log(STRESS_FRICTION)
    return float(lo + a * (hi - lo)), float(np.exp(fl + b * (fh - fl)))
