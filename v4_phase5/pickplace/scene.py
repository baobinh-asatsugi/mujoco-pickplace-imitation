"""Block size, block mass, grip force and goal placement, plus the Phase 5 episode runner."""
import numpy as np

from .env import MAX_STEPS, goal_distance
from .faults import FilteredExpert, Sensor
from .gripper import Gripper
from .physics import Physics
from .robust import GRASP_STEPS, both_fingers_touch

HALF, TABLE_Z = 0.025, 0.4


class Scene:
    """edge: block edge (m), at unchanged mass unless `mass` is given. mass: kg. force: N per finger, None = original.
    goal: None | 'wide' (xy offset outside the +-15 cm training square, up to 25 cm) | 'high' (45-60 cm above the
    start height; training goals reach 45 cm). Goals depend on the episode seed only."""

    def __init__(self, env, edge=0.05, mass=2.0, force=None, goal=None):
        self.u, self.goal = env.unwrapped, goal
        # Physics and Gripper read the nominal values from the model, so a second Scene would stack changes.
        if getattr(self.u, "_scene_applied", False):
            raise RuntimeError("Scene needs a fresh environment")
        self.u._scene_applied = True
        m = self.u.model
        self.h = edge / 2
        Physics(env).set(mass=mass / 2.0)
        Gripper(env).set(force)
        g, b = m.geom("object0").id, m.body("object0").id
        k = (self.h / HALF) ** 2
        m.geom_size[g] = self.h
        m.geom_rbound[g] = self.h * np.sqrt(3)
        m.geom_aabb[g, 3:] = self.h
        m.body_inertia[b] *= k
        m.body_invweight0[b, 1] /= k
        j = m.body_dofadr[b]
        m.dof_invweight0[j + 3:j + 6] /= k

    def after_reset(self, obs, seed):
        u = self.u
        if self.h != HALF:  # rest the block on the table instead of in or above it
            q = u._utils.get_joint_qpos(u.model, u.data, "object0:joint").copy()
            q[2] = TABLE_Z + self.h
            u._utils.set_joint_qpos(u.model, u.data, "object0:joint", q)
            u._mujoco.mj_forward(u.model, u.data)
        if self.goal:
            r = np.random.default_rng(seed + 110_000_000)
            c = u.initial_gripper_xpos
            if self.goal == "wide":
                xy = r.uniform(-.25, .25, 2)
                while np.abs(xy).max() < .15:
                    xy = r.uniform(-.25, .25, 2)
                z = u.height_offset + (r.uniform(0, .45) if r.random() < .5 else 0)
            else:
                xy, z = r.uniform(-.15, .15, 2), u.height_offset + r.uniform(.45, .60)
            u.goal = np.array([c[0] + xy[0], c[1] + xy[1], z])
        return u._get_obs() if self.goal or self.h != HALF else obs


class SizeAwareExpert(FilteredExpert):
    """Filtered expert that is TOLD the block edge, so its 'fingers closed on block' threshold fits. Stronger control."""

    def __init__(self, alpha, edge):
        super().__init__(alpha, closed_width=edge + 0.004)


def run_episode_v5(env, scene, policy, seed, trace=None, **fault):
    obs, _ = env.reset(seed=seed)
    obs = scene.after_reset(obs, seed)
    u, sensor = env.unwrapped, Sensor(seed, **fault)
    policy.reset(seed)
    z0, init = float(obs["observation"][5]), goal_distance(obs)
    run = best = 0
    first = None
    for t in range(MAX_STEPS):
        a = policy(sensor(obs, t))
        before = obs["observation"]
        obs, _, _, _, info = env.step(a)
        touch = both_fingers_touch(u.model, u.data)
        if trace is not None:
            trace.append((a.copy(), before.copy(), touch))
        run = run + 1 if touch else 0
        best = max(best, run)
        if info["is_success"] and first is None:
            first = t + 1
    ok, trivial, grasped = bool(info["is_success"]), init < 0.05, best >= GRASP_STEPS
    mode = (("trivial_success" if ok else "trivial_lost") if trivial else
            ("grasp_transport_success" if grasped else "success_without_grasp") if ok else
            "never_grasped" if not grasped else "held_not_at_goal" if touch else "dropped")
    return {"seed": int(seed), "goal_in_air": bool(obs["desired_goal"][2] > z0 + 0.02),
            "initially_at_goal": trivial, "success": ok, "grasped": grasped,
            "grasp_transport_success": mode == "grasp_transport_success", "outcome": mode,
            "first_success_step": first, "final_goal_dist": goal_distance(obs)}
