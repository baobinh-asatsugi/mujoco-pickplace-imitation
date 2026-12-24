"""DAgger-style corrective data (bounded): start from BC on a few demos, roll out the learner on
fresh *train* seeds, relabel every visited state with the stateless expert, aggregate, retrain.
Selection and reporting during this loop use validation seeds only."""
import argparse
import json

import numpy as np
import torch

from pickplace.bc import BCPolicy, train
from pickplace.env import flat_obs, make_env, seeds
from pickplace.policies import ScriptedExpert
from pickplace.rollout import run_episode

p = argparse.ArgumentParser()
p.add_argument("--init-demos", type=int, default=25)
p.add_argument("--iters", type=int, default=3)
p.add_argument("--rollouts", type=int, default=25)
p.add_argument("--val-rollouts", type=int, default=100)
p.add_argument("--out", default="checkpoints/bc_dagger.pt")
a = p.parse_args()
torch.set_num_threads(4)

tr, va = np.load("data/demos_train.npz"), np.load("data/demos_val.npz")
keep = np.isin(tr["seed"], np.unique(tr["seed"])[:a.init_demos])
X, Y = tr["X"][keep], tr["Y"][keep]
env, expert = make_env(), ScriptedExpert()
# DAgger rollouts use train seeds never used for demonstrations (5000+).
next_seed = seeds("train", 10_000)[5000]


def val_success(m):
    rs = [run_episode(env, BCPolicy(m), s) for s in seeds("val", a.val_rollouts)]
    return float(np.mean([r["success"] for r in rs]))


log = []
m, arch, _ = train(X, Y, va["X"], va["Y"], seed=0)
vs = val_success(m)
log.append({"iter": 0, "labelled_episodes": a.init_demos, "transitions": len(X), "val_success": vs})
print(log[-1], flush=True)
for it in range(1, a.iters + 1):
    newX, newY, rs = [], [], []
    for s in range(next_seed, next_seed + a.rollouts):
        rec = []
        rs.append(run_episode(env, BCPolicy(m), s, record=rec))
        newX += [flat_obs(o) for o in rec]
        newY += [expert(o) for o in rec]
    next_seed += a.rollouts
    X, Y = np.concatenate([X, newX]), np.concatenate([Y, newY])
    m, arch, hist = train(X, Y, va["X"], va["Y"], seed=0)
    vs = val_success(m)
    log.append({"iter": it, "labelled_episodes": a.init_demos + it * a.rollouts, "transitions": len(X),
                "learner_rollout_success": float(np.mean([r["success"] for r in rs])),
                "val_success": vs, "val_mse": hist[-1]["val_mse"]})
    print(log[-1], flush=True)
torch.save({"state_dict": m.state_dict(), "arch": arch}, a.out)
json.dump(log, open(a.out.replace(".pt", "_log.json"), "w"), indent=2)
