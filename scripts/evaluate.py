"""Final evaluation on unseen test seeds (identical seeds and step budget for every policy)."""
import argparse
import csv
import json
import platform
from collections import Counter

import numpy as np
import torch

from pickplace.bc import BCPolicy
from pickplace.env import ENV_ID, MAX_STEPS, make_env, seeds
from pickplace.policies import RandomPolicy, ScriptedExpert
from pickplace.rollout import run_episode

CONDITIONS = {
    "nominal": {},
    "obs_noise_5mm": {"obs_noise": 0.005},
    "obs_noise_10mm": {"obs_noise": 0.010},
    "object_shift_5cm": {"obj_shift": 0.05},
}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def summarise(rs):
    k = sum(r["success"] for r in rs)
    succ_steps = [r["first_success_step"] for r in rs if r["success"]]
    return {
        "episodes": len(rs),
        "success_rate": k / len(rs),
        "success_ci95": wilson(k, len(rs)),
        "mean_steps_to_success": float(np.mean(succ_steps)) if succ_steps else None,
        "mean_final_goal_dist_m": float(np.mean([r["final_goal_dist"] for r in rs])),
        "median_final_goal_dist_m": float(np.median([r["final_goal_dist"] for r in rs])),
        "latency_ms_per_action": float(np.mean([r["latency_ms_mean"] for r in rs])),
        "failure_modes": dict(Counter(r["failure_mode"] for r in rs)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-nominal", type=int, default=200)
    p.add_argument("--n-robust", type=int, default=100)
    a = p.parse_args()
    torch.set_num_threads(1)  # single-thread CPU latency, batch size 1
    policies = [RandomPolicy(), ScriptedExpert(), BCPolicy.load("checkpoints/bc.pt", "bc"),
                BCPolicy.load("checkpoints/bc_dagger.pt", "bc_dagger")]
    env = make_env()
    rows, summary = [], {}
    for cond, kw in CONDITIONS.items():
        n = a.n_nominal if cond == "nominal" else a.n_robust
        for pol in policies:
            rs = [run_episode(env, pol, s, **kw) for s in seeds("test", n)]
            for r in rs:
                rows.append({"condition": cond, "policy": pol.name, **r})
            summary.setdefault(cond, {})[pol.name] = summarise(rs)
            s = summary[cond][pol.name]
            print(f"{cond:17s} {pol.name:10s} success {s['success_rate']:.3f} "
                  f"CI{np.round(s['success_ci95'], 3)} dist {s['mean_final_goal_dist_m']:.3f} "
                  f"steps {s['mean_steps_to_success']} lat {s['latency_ms_per_action']:.3f}ms "
                  f"{s['failure_modes']}", flush=True)
    env.close()
    with open("results/per_episode.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "policy", "episodes", "success_rate", "ci95_low", "ci95_high",
                    "mean_steps_to_success", "mean_final_goal_dist_m", "latency_ms_per_action"])
        for c, d in summary.items():
            for pn, s in d.items():
                w.writerow([c, pn, s["episodes"], round(s["success_rate"], 4), round(s["success_ci95"][0], 4),
                            round(s["success_ci95"][1], 4),
                            None if s["mean_steps_to_success"] is None else round(s["mean_steps_to_success"], 2),
                            round(s["mean_final_goal_dist_m"], 4), round(s["latency_ms_per_action"], 4)])
    meta = {"env": ENV_ID, "max_steps": MAX_STEPS, "test_seeds": f"{seeds('test', 1)[0]}..",
            "success": "info['is_success'] at the final step (block within 5 cm of goal)",
            "latency": "policy call only, batch 1, torch 1 thread, CPU",
            "machine": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                        "torch": torch.__version__}}
    json.dump({"meta": meta, "results": summary}, open("results/metrics.json", "w"), indent=2)
