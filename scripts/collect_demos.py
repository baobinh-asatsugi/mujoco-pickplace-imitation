"""Collect scripted-expert demonstrations on train and validation seeds."""
import argparse
import json

import numpy as np

from pickplace.env import flat_obs, make_env, seeds
from pickplace.policies import ScriptedExpert
from pickplace.rollout import run_episode


def collect(split, n, out, start=0):
    env, expert = make_env(), ScriptedExpert()
    X, Y, ep_ids, results = [], [], [], []
    for s in seeds(split, start + n)[start:]:
        rec = []
        r = run_episode(env, expert, s, record=rec)
        results.append(r)
        for o in rec:
            X.append(flat_obs(o))
            Y.append(expert(o))
            ep_ids.append(s)
    env.close()
    np.savez_compressed(out, X=np.array(X), Y=np.array(Y), seed=np.array(ep_ids))
    sr = np.mean([r["success"] for r in results])
    print(f"{split}: {n} episodes, {len(X)} transitions, expert success {sr:.3f} -> {out}")
    return {"split": split, "episodes": n, "transitions": len(X), "expert_success": float(sr)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train-episodes", type=int, default=200)
    p.add_argument("--val-episodes", type=int, default=50)
    a = p.parse_args()
    meta = [collect("train", a.train_episodes, "data/demos_train.npz"),
            collect("val", a.val_episodes, "data/demos_val.npz")]
    json.dump(meta, open("data/demos_meta.json", "w"), indent=2)
