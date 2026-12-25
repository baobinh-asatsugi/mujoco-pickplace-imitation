"""Phase 5A: why is clean BC better WITH low sensor faults under a capped grip? Validation seeds 100500-100599."""
import json
from multiprocessing import get_context
import numpy as np
from common import policy
from pickplace.env import make_env
from pickplace.faults import CONDS
from pickplace.scene import Scene, run_episode_v5

GRIPS = ("original", "245N cap + light fingers", "245N cap only", "light fingers only")
SENS = ("nominal", "bias_5mm", "drift_10mm", "delay_1", "combined_low")


def job(a):
    grip, sens, k = a
    env = make_env()
    sc = Scene(env, force=None if grip == "original" else 245)
    m = env.unwrapped.model
    act = [m.actuator(f"robot0:{s}_gripper_finger_joint").id for s in "lr"]
    if grip == "light fingers only":
        m.actuator_forcelimited[act] = 0
    if grip == "245N cap only":
        d = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in act]
        m.dof_armature[d], m.dof_damping[d] = 100, 1000
    pol, R, T = policy("clean", k), [], []
    for s in range(100_500, 100_600):
        tr = []
        r = run_episode_v5(env, sc, pol, s, trace=tr, **CONDS[sens])
        if r["initially_at_goal"]:
            continue
        R.append(r)
        i = next((j for j, (a, o, _) in enumerate(tr) if a[3] < 0 and np.linalg.norm(o[6:8]) < .03), None)
        c = next((j for j, x in enumerate(tr) if x[2]), None)
        if i is not None:
            up = next((j for j in range(i, 50) if tr[j][0][2] > .3), None)
            T.append((1e3 * tr[i][1][8], (c - i) if c is not None else np.nan, (up - i) if up is not None else np.nan,
                      1e3 * tr[min(i + 2, 49)][1][9:11].sum(), r["grasp_transport_success"]))
    T = np.array(T, float)
    out = {}
    for x in R:
        out[x["outcome"]] = out.get(x["outcome"], 0) + 1
    return dict(grip=grip, sensors=sens, train_seed=k, success=float(np.mean([x["grasp_transport_success"] for x in R])), outcomes=out,
                block_z_vs_grip_at_close_mm=float(np.median(T[:, 0])), steps_close_to_contact=float(np.nanmedian(T[:, 1])),
                steps_close_to_lift=float(np.nanmedian(T[:, 2])), width_2_steps_after_close_mm=float(np.median(T[:, 3])))


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as p:
        rows = p.map(job, [(g, s, k) for g in GRIPS for s in SENS for k in range(3)], chunksize=1)
    json.dump(rows, open("results/diagnosis_validation.json", "w"), indent=2)
    for g in GRIPS:
        for s in SENS:
            r = [x for x in rows if (x["grip"], x["sensors"]) == (g, s)]
            o = {}
            for x in r:
                for a, b in x["outcomes"].items():
                    o[a] = o.get(a, 0) + b
            print(f"CELL {g:26s}{s:13s}{np.mean([x['success'] for x in r]):.3f}", [round(x["success"], 2) for x in r],
                  *[round(float(np.mean([x[c] for x in r])), 1) for c in ("block_z_vs_grip_at_close_mm", "steps_close_to_contact", "steps_close_to_lift", "width_2_steps_after_close_mm")], o)
