"""Physically interpretable gripper force limit for the Fetch model.

Default model: each finger is a position servo (gain 30,000 N/m, no force limit) with 100 kg armature and
1,000 N s/m damping. Gripping a 5 cm block leaves a ~2.5 cm position error, i.e. ~730 N per finger."""
import mujoco
import numpy as np

ACT = ("robot0:l_gripper_finger_joint", "robot0:r_gripper_finger_joint")
DEFAULT_FORCE = 730.0


class Gripper:
    def __init__(self, env):
        self.m = m = env.unwrapped.model
        self.a = [m.actuator(n).id for n in ACT]
        self.d = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) for i in self.a]
        self.nom = [x.copy() for x in (m.actuator_forcelimited, m.actuator_forcerange, m.dof_armature, m.dof_damping)]

    def set(self, force=None, rescale=True):
        """force: max newtons per finger (None = original model). rescale: shrink the artificial finger inertia
        and damping in proportion, so that the fingers still close at about the original speed."""
        m = self.m
        for dst, src in zip((m.actuator_forcelimited, m.actuator_forcerange, m.dof_armature, m.dof_damping), self.nom):
            dst[:] = src
        if force is None:
            return
        m.actuator_forcelimited[self.a] = 1
        m.actuator_forcerange[self.a] = (-force, force)
        if rescale:
            k = min(1.0, force / DEFAULT_FORCE)
            m.dof_armature[self.d] *= k
            m.dof_damping[self.d] *= k


def grip_forces(model, data):
    """Normal contact force (N) on the block from the (left, right) finger."""
    f, w = np.zeros(2), np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        n = [model.geom(int(g)).name for g in (c.geom1, c.geom2)]
        if "object0" in n:
            for j, s in enumerate(("l_gripper_finger", "r_gripper_finger")):
                if any(s in x for x in n):
                    mujoco.mj_contactForce(model, data, i, w)
                    f[j] += w[0]
    return f
