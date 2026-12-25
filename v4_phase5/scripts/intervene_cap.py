"""Phase 5A causal check. Clean BC, 245 N cap, true sensors, NEW validation seeds 100700-100799. One change at a time:
delay all state / only finger readings / everything except fingers by one step; or freeze the arm from the first
near-block close command until both fingers touch (at most 4 steps; privileged, diagnostic only)."""
import json
from collections import Counter
from multiprocessing import get_context
import numpy as np
from common import policy
from pickplace.env import make_env
from pickplace.scene import Scene, run_episode_v5

FING = np.r_[9:11, 23:25]
REST = np.setdiff1d(np.arange(25), FING)
VARS = ("none", "delay_all", "delay_fingers_only", "delay_all_but_fingers", "wait_for_contact")


class Intervened:
    def __init__(self, base, how, touching):
        self.b, self.how, self.touching = base, how, touching

    def reset(self, seed=None):
        self.prev, self.wait, self.done = None, 0, False
        self.b.reset(seed)

    def __call__(self, obs):
        o = obs["observation"].copy()
        p = o if self.prev is None else self.prev
        self.prev = obs["observation"].copy()
        idx = {"delay_all": np.arange(25), "delay_fingers_only": FING, "delay_all_but_fingers": REST}.get(self.how)
        if idx is not None:
            o[idx] = p[idx]
        a = self.b(dict(obs, observation=o)).copy()
        if self.how == "wait_for_contact" and not self.done:
            near = np.linalg.norm(o[6:8]) < .02 and abs(o[8]) < .03
            if self.wait or (a[3] < 0 and near):
                if self.touching() or self.wait >= 4:
                    self.done = True
                else:
                    self.wait += 1
                    a[:3], a[3] = 0, -1
        return a


def job(a):
    how, F, k = a
    from pickplace.robust import both_fingers_touch
    env = make_env()
    sc, u = Scene(env, force=F), env.unwrapped
    pol = Intervened(policy("clean", k), how, lambda: both_fingers_touch(u.model, u.data))
    r = [x for x in (run_episode_v5(env, sc, pol, s) for s in range(100_700, 100_800)) if not x["initially_at_goal"]]
    return dict(intervention=how, force=F, train_seed=k, success=float(np.mean([x["grasp_transport_success"] for x in r])), outcomes=dict(Counter(x["outcome"] for x in r)))


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as p:
        rows = p.map(job, [(h, F, k) for F in (245, None) for h in VARS for k in range(3)], chunksize=1)
    json.dump(rows, open("results/interventions_validation.json", "w"), indent=2)
    for F in (245, None):
        for h in VARS:
            r = [x for x in rows if (x["intervention"], x["force"]) == (h, F)]
            print(f"CELL {F} {h:24s}{np.mean([x['success'] for x in r]):.3f}", [round(x["success"], 2) for x in r], sum((Counter(x["outcomes"]) for x in r), Counter()))
