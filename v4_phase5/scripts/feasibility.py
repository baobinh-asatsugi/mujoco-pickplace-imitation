"""Phase 5B feasibility, validation seeds 100600-100659. Rule set before running: a scene is tested only if the better
of the two filtered experts reaches >= 80% there with the original grip."""
import json
from collections import Counter
from multiprocessing import get_context
import numpy as np
from common import policy
from pickplace.env import make_env
from pickplace.scene import Scene, run_episode_v5

SCENES = {"reference": {}, "edge_30mm": dict(edge=.03), "edge_40mm": dict(edge=.04), "edge_60mm": dict(edge=.06), "edge_70mm": dict(edge=.07),
          "edge_80mm": dict(edge=.08), "mass_0.2kg": dict(mass=.2), "mass_8kg": dict(mass=8.), "goal_wide": dict(goal="wide"), "goal_high": dict(goal="high")}
ARMS = ("expert_filtered", "expert_size_aware", "clean", "v2")


def job(a):
    name, arm, F = a
    env, kw = make_env(), SCENES[name]
    sc, pol = Scene(env, force=F, **kw), policy(arm, 0, kw.get("edge", .05))
    r = [x for x in (run_episode_v5(env, sc, pol, s) for s in range(100_600, 100_660)) if not x["initially_at_goal"]]
    return dict(scene=name, policy=arm, force=F, n=len(r), success=float(np.mean([x["grasp_transport_success"] for x in r])), outcomes=dict(Counter(x["outcome"] for x in r)))


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as p:
        rows = p.map(job, [(s, a, F) for s in SCENES for a in ARMS for F in (None, 245)], chunksize=1)
    ok = [s for s in SCENES if max(r["success"] for r in rows if r["scene"] == s and r["force"] is None and r["policy"].startswith("expert")) >= .8]
    json.dump({"rows": rows, "feasible": ok}, open("results/feasibility_validation.json", "w"), indent=2)
    for s in SCENES:
        for F in (None, 245):
            print("CELL", s, F, {r["policy"]: (round(r["success"], 2), {k[:12]: v for k, v in r["outcomes"].items() if k[:5] != "grasp"}) for r in rows if (r["scene"], r["force"]) == (s, F)})
    print("CELL feasible", ok)
