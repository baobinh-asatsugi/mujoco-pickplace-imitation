"""Train the behaviour-cloning MLP on expert demos; select nothing on test seeds."""
import argparse
import json

import numpy as np
import torch

from pickplace.bc import BCPolicy, train
from pickplace.env import make_env, seeds
from pickplace.rollout import run_episode


def val_rollouts(model, n, name):
    env, pol = make_env(), BCPolicy(model, name)
    res = [run_episode(env, pol, s) for s in seeds("val", n)]
    env.close()
    return float(np.mean([r["success"] for r in res]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/demos_train.npz")
    p.add_argument("--val", default="data/demos_val.npz")
    p.add_argument("--steps", type=int, default=2400, help="gradient steps")
    p.add_argument("--n-demos", type=int, default=None, help="use only the first N train episodes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/bc.pt")
    p.add_argument("--name", default="bc")
    p.add_argument("--val-rollouts", type=int, default=100)
    a = p.parse_args()
    torch.set_num_threads(4)
    tr, va = np.load(a.train), np.load(a.val)
    X, Y = tr["X"], tr["Y"]
    if a.n_demos:
        keep = np.isin(tr["seed"], np.unique(tr["seed"])[:a.n_demos])
        X, Y = X[keep], Y[keep]
    model, arch, hist = train(X, Y, va["X"], va["Y"], steps=a.steps, seed=a.seed, log=print)
    vs = val_rollouts(model, a.val_rollouts, a.name)
    print(f"validation-seed rollout success ({a.val_rollouts} eps): {vs:.3f}")
    torch.save({"state_dict": model.state_dict(), "arch": arch}, a.out)
    json.dump({"name": a.name, "train_transitions": int(len(X)), "n_demos": a.n_demos or int(len(np.unique(tr["seed"]))), "history": hist,
               "val_rollout_success": vs, "val_rollouts": a.val_rollouts},
              open(a.out.replace(".pt", "_log.json"), "w"), indent=2)
