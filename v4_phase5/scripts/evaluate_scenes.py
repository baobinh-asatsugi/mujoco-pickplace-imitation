"""Phase 5B test: one pass over new seeds."""
import json
from multiprocessing import get_context
import numpy as np
from common import policy
from feasibility import SCENES
from pickplace.env import make_env
from pickplace.report import matrix, show, summarise, write_csv
from pickplace.scene import Scene, run_episode_v5

TEST = range(700_000, 700_150)
GRIPS = {"original": None, "245N": 245}
CONDS = {f"{s}|{g}": (s, F) for g, F in GRIPS.items() for s in SCENES}
JOBS = [(a, k) for a in ("clean", "v2") for k in range(3)] + [("expert_filtered", 0), ("expert_size_aware", 0)]
ARMS = ["expert_filtered", "expert_size_aware", "clean", "v2"]
PAIRS = [("v2", "clean"), ("v2", "expert_filtered"), ("v2", "expert_size_aware")]


def job(a):
    (arm, k), cond = a
    s, F = CONDS[cond]
    env = make_env()
    sc, pol = Scene(env, force=F, **SCENES[s]), policy(arm, k, SCENES[s].get("edge", .05))
    return [dict(policy=arm, train_seed=k, condition=cond, **run_episode_v5(env, sc, pol, i)) for i in TEST]


def macro(rows, a, b, grip, n_boot=4000):
    """Equal-weight mean over changed scenes of the paired difference; the same resampled seeds in every scene."""
    D = np.full((len(SCENES) - 1, 3, len(TEST)), np.nan)
    R = {(r["policy"], r["train_seed"], r["condition"], r["seed"]): r for r in rows}
    for i, s in enumerate([s for s in SCENES if s != "reference"]):
        for k in range(3):
            for j, e in enumerate(TEST):
                x, y = R[a, k, f"{s}|{grip}", e], R[b, k if b == "clean" else 0, f"{s}|{grip}", e]
                if not x["initially_at_goal"]:
                    D[i, k, j] = x["grasp_transport_success"] - float(y["grasp_transport_success"])
    f = lambda d: float(np.nanmean(d, axis=(1, 2)).mean())
    r = np.random.default_rng(0)
    B = [f(D[:, r.integers(0, 3, 3)][:, :, r.integers(0, len(TEST), len(TEST))]) for _ in range(n_boot)]
    return {"delta": f(D), "ci95": [float(v) for v in np.percentile(B, [2.5, 97.5])], "per_train_seed": [f(D[:, [k]]) for k in range(3)]}


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as p:
        rows = [r for rs in p.imap(job, [(j, c) for c in CONDS for j in JOBS]) for r in rs]
    write_csv(rows, "results/scenes_per_episode.csv")
    S = summarise(rows, CONDS, ARMS, PAIRS)
    S["macro_changed_scenes"] = {g: {f"{a} - {b}": macro(rows, a, b, g) for a, b in PAIRS} for g in GRIPS}
    S["test_seeds"] = [TEST.start, TEST.stop - 1]
    json.dump(S, open("results/scenes_metrics.json", "w"), indent=2)
    show(S)
    for g, d in S["macro_changed_scenes"].items():
        for k, v in d.items():
            print("CELL MACRO", g, k, {a: np.round(b, 3).tolist() for a, b in v.items()})
