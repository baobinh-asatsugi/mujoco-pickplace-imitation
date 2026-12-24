"""Data-efficiency sweep: BC success on validation seeds vs number of expert demos (3 training seeds each)."""
import json

import numpy as np
import torch

from pickplace.bc import BCPolicy, train
from pickplace.env import make_env, seeds
from pickplace.rollout import run_episode

torch.set_num_threads(4)
tr, va = np.load("data/demos_train.npz"), np.load("data/demos_val.npz")
ep = np.unique(tr["seed"])
env = make_env()
rows = []
for n in [5, 10, 25, 50, 100, 200]:
    keep = np.isin(tr["seed"], ep[:n])
    for s in range(3):
        m, _, hist = train(tr["X"][keep], tr["Y"][keep], va["X"], va["Y"], seed=s)
        res = [run_episode(env, BCPolicy(m), sd) for sd in seeds("val", 100)]
        row = {"n_demos": n, "train_seed": s, "val_mse": hist[-1]["val_mse"],
               "val_success": float(np.mean([r["success"] for r in res]))}
        rows.append(row)
        print(row, flush=True)
json.dump(rows, open("results/data_efficiency_val.json", "w"), indent=2)
