"""Aggregation shared by V2 and V2.1 (copied unchanged from V2 scripts/evaluate.py)."""
import csv
from collections import Counter

import numpy as np

from .stats import mean_ci, paired_delta


def matrix(rows, arm, cond, key):
    r = [x for x in rows if x["policy"] == arm and x["condition"] == cond and not x["initially_at_goal"]]
    ks = sorted({x["train_seed"] for x in r})
    return np.array([[x[key] for x in sorted((y for y in r if y["train_seed"] == k), key=lambda y: y["seed"])] for k in ks], float)


def summarise(rows, conds, arms, pairs, key="grasp_transport_success"):
    out = {"policies": {}, "paired": {}}
    for c in conds:
        for a in arms:
            al = [x for x in rows if x["policy"] == a and x["condition"] == c]
            nt = [x for x in al if not x["initially_at_goal"]]
            M = matrix(rows, a, c, key)
            st = [x["first_success_step"] for x in nt if x[key]]
            out["policies"].setdefault(c, {})[a] = {
                "episodes": len(al), "nontrivial_episodes": len(nt), "initially_at_goal": len(al) - len(nt),
                "raw_success_all": float(np.mean([x["success"] for x in al])),
                "grasp_transport_success": float(M.mean()), "ci95": mean_ci(M, n_boot=4000)[1],
                "per_train_seed": M.mean(1).tolist(),
                "grasp_rate": float(np.mean([x["grasped"] for x in nt])),
                "success_goal_in_air": float(np.mean([x[key] for x in nt if x["goal_in_air"]])),
                "success_goal_on_table": float(np.mean([x[key] for x in nt if not x["goal_in_air"]])),
                "mean_final_goal_dist_m": float(np.mean([x["final_goal_dist"] for x in nt])),
                "mean_steps_to_success": float(np.mean(st)) if st else None,
                "outcomes": dict(Counter(x["outcome"] for x in al))}
        for a, b in pairs:
            A, B = matrix(rows, a, c, key), matrix(rows, b, c, key)
            if len(A) != len(B):  # deterministic expert has one run: repeat it against each training seed
                B = np.repeat(B, len(A), 0)
            d, ci = paired_delta(A, B, n_boot=4000)
            out["paired"].setdefault(c, {})[f"{a} - {b}"] = {
                "delta": d, "ci95": ci, "per_train_seed": (A - B).mean(1).tolist()}
    return out


def show(S):
    for c, d in S["policies"].items():
        for a, v in d.items():
            print(f"CELL {c:12s}{a:15s} GT {v['grasp_transport_success']:.3f} {np.round(v['ci95'], 3)} seeds {np.round(v['per_train_seed'], 3)} raw {v['raw_success_all']:.3f} air {v['success_goal_in_air']:.2f} tab {v['success_goal_on_table']:.2f} {v['outcomes']}")
        for a, v in S["paired"][c].items():
            print(f"CELL    delta {a}: {v['delta']:+.3f} {np.round(v['ci95'], 3)} seeds {np.round(v['per_train_seed'], 3)}")


def write_csv(rows, p):
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
