"""Block-mass and contact-friction perturbation of the Fetch model.

MuJoCo combines the friction of two touching geoms with an element-wise MAX, and fingers, block and
table are all 1.0. Scaling only the block down would therefore do nothing, so the scale is applied to
block, both fingers and table together."""
import mujoco
import numpy as np


class Physics:
    def __init__(self, env):
        self.m = env.unwrapped.model
        m = self.m
        self.body = m.body("object0").id
        def owner(g):
            return m.body(m.geom_bodyid[g]).name
        self.geoms = [g for g in range(m.ngeom) if owner(g) in
                      ("object0", "table0", "robot0:l_gripper_finger_link", "robot0:r_gripper_finger_link")]
        assert len(self.geoms) >= 4
        self.nominal = [np.array(x) for x in (m.body_mass, m.body_inertia, m.geom_friction,
                                              m.body_invweight0, m.dof_invweight0, m.body_subtreemass)]

    def set(self, mass=1.0, friction=1.0):
        """Scale factors relative to nominal (2 kg block, sliding friction 1.0). Call before env.reset."""
        m = self.m
        for dst, src in zip((m.body_mass, m.body_inertia, m.geom_friction, m.body_invweight0,
                             m.dof_invweight0, m.body_subtreemass), self.nominal):
            dst[:] = src
        if mass != 1.0:
            m.body_mass[self.body] *= mass
            m.body_inertia[self.body] *= mass
            # inverse weights scale contact softness; the free block's scale exactly as 1/mass
            m.body_invweight0[self.body] /= mass
            j = m.body_dofadr[self.body]
            m.dof_invweight0[j:j + 6] /= mass
        m.geom_friction[self.geoms] *= friction
