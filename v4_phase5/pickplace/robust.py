"""V2 additions: noise-augmented training and an episode runner with contact-based outcomes."""
import mujoco
import numpy as np
import torch

from .bc import MLP
from .env import GRIP_POS, MAX_STEPS, OBJ_POS, OBJ_REL, goal_distance

GRASP_STEPS = 3


def corrupt(X, noise):
    """Add noise (N, 11) to gripper/block/finger positions of (N, >=25) states; recompute rel. position."""
    X = X.clone() if torch.is_tensor(X) else X.copy()
    X[..., :11] += noise
    X[..., OBJ_REL] = X[..., OBJ_POS] - X[..., GRIP_POS]
    return X


def train_robust(X, Y, Xv, Yv, sigma_max=0.0, steps=2400, lr=1e-3, batch=256, seed=0):
    """V1's `bc.train` plus optional input noise. With sigma_max=0 it reproduces V1 exactly.
    Noise has its own generator, so minibatch order and initialisation are paired across arms."""
    epochs = max(1, -(-steps // -(-len(X) // batch)))
    torch.manual_seed(seed)
    arch = dict(in_dim=X.shape[1], out_dim=Y.shape[1], hidden=256, depth=3)
    m = MLP(**arch)
    m.set_norm(X)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt, Xvt, Yvt = map(torch.as_tensor, (X, Y, Xv, Yv))
    g = torch.Generator().manual_seed(seed)
    gn = torch.Generator().manual_seed(10_000 + seed)
    hist, n_steps = [], 0
    for ep in range(epochs):
        m.train()
        perm, tot = torch.randperm(len(Xt), generator=g), 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            xb = Xt[idx]
            if sigma_max > 0:
                sig = torch.rand(len(idx), 1, generator=gn) * sigma_max
                xb = corrupt(xb, sig * torch.randn(len(idx), 11, generator=gn))
            loss = ((m(xb) - Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            n_steps += 1
            tot += loss.item() * len(idx)
        sched.step()
        m.eval()
        with torch.no_grad():
            vl = ((m(Xvt) - Yvt) ** 2).mean().item()
        hist.append({"epoch": ep + 1, "train_mse": tot / len(Xt), "val_mse_clean": vl})
    return m.eval(), arch, hist, n_steps


def both_fingers_touch(model, data):
    """True if the block is in contact with the left AND the right finger (ground truth, not observations)."""
    sides = set()
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or "" for g in (c.geom1, c.geom2))
        if "object0" in (a, b):
            other = b if a == "object0" else a
            for s in ("l_gripper_finger", "r_gripper_finger"):
                if s in other:
                    sides.add(s)
    return len(sides) == 2


def run_episode_v2(env, policy, seed, obs_noise=0.0, record=None, frames=None):
    """One episode. The noise stream depends only on `seed`, so it is identical for every policy."""
    noise = np.random.default_rng(seed + 7919).normal(size=(MAX_STEPS, 11))
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    policy.reset(seed)
    z0 = float(obs["observation"][5])
    init_dist = goal_distance(obs)
    run = best = 0
    lifted, first, touch = False, None, False
    for t in range(MAX_STEPS):
        seen = obs
        if obs_noise > 0:
            seen = dict(obs, observation=corrupt(obs["observation"], obs_noise * noise[t]))
        if record is not None:
            record.append({k: v.copy() for k, v in seen.items()})
        if frames is not None:
            frames.append(env.render())
        obs, _, _, _, info = env.step(policy(seen))
        touch = both_fingers_touch(u.model, u.data)
        run = run + 1 if touch else 0
        best = max(best, run)
        lifted |= bool(obs["observation"][5] > z0 + 0.01)
        if info["is_success"] and first is None:
            first = t + 1
    if frames is not None:
        frames.append(env.render())
    ok, trivial, grasped = bool(info["is_success"]), init_dist < 0.05, best >= GRASP_STEPS
    if trivial:
        mode = "trivial_success" if ok else "trivial_lost"
    elif ok:
        mode = "grasp_transport_success" if grasped else "success_without_grasp"
    elif not grasped:
        mode = "never_grasped"
    else:
        mode = "held_not_at_goal" if touch else "dropped"
    return {"seed": int(seed), "goal_in_air": bool(obs["desired_goal"][2] > z0 + 0.02),
            "initially_at_goal": trivial, "success": ok, "grasped": grasped, "lifted": lifted,
            "grasp_transport_success": mode == "grasp_transport_success", "outcome": mode,
            "first_success_step": first, "final_goal_dist": goal_distance(obs)}
