"""Live contact, spring and peak loads for the registered wheels."""

import mujoco as mj
import numpy as np


class WheelLoads:
    def __init__(self, model, chassis, wheels):
        self.root = model.body_rootid[chassis]
        self.rows = []
        for side in ("left", "right"):
            ordered = sorted((wheel for wheel in wheels if wheel[1] == side), key=lambda w: -w[2])
            for index, (geom, _, _x) in enumerate(ordered):
                if len(ordered) == 2:
                    label = ("F" if index == 0 else "R") + side[0].upper()
                else:
                    label = side[0].upper() + str(index+1)
                joint_dof = None
                body = model.geom_bodyid[geom]
                while body != chassis and body != 0 and joint_dof is None:
                    start = model.body_jntadr[body]
                    for j in range(start, start + model.body_jntnum[body]):
                        if model.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE and model.jnt_stiffness[j] > 0:
                            joint_dof = model.jnt_dofadr[j]
                            break
                    body = model.body_parentid[body]
                self.rows.append((label, geom, joint_dof))
        order = {"FL": 0, "FR": 1, "RL": 2, "RR": 3}
        self.rows.sort(key=lambda item: order.get(item[0], 4))
        self.index = {geom: i for i, (_, geom, _) in enumerate(self.rows)}
        self.bar_scale = float(model.body_subtreemass[chassis] * abs(model.opt.gravity[2]))
        self.blend = -np.expm1(-model.opt.timestep / .10)
        self.normal = np.zeros(len(wheels))
        self.shear = np.zeros(len(wheels))
        self.peak = np.zeros(len(wheels))
        self.spring = np.zeros(len(wheels))
        self._support = np.zeros(len(wheels))
        self._tangent = np.zeros((len(wheels), 3))
        self._contact = np.zeros(6)

    def reset(self):
        self.normal.fill(0.)
        self.shear.fill(0.)
        self.peak.fill(0.)
        self.spring.fill(0.)

    def sample(self, model, data, soil_loads):
        self._support.fill(0.)
        self._tangent.fill(0.)
        for geom, (vertical, tangent) in soil_loads.items():
            row = self.index[geom]
            self._support[row] = vertical
            self._tangent[row] = tangent
        for contact_id, contact in enumerate(data.contact):
            for sign, (geom, other) in ((-1., contact.geom), (1., contact.geom[::-1])):
                row = self.index.get(geom)
                if row is not None and other >= 0 and model.body_rootid[model.geom_bodyid[other]] != self.root:
                    mj.mj_contactForce(model, data, contact_id, self._contact)
                    frame = contact.frame.reshape(3, 3)
                    force = sign * self._contact[:3]
                    self._support[row] += force @ frame[:, 2]
                    self._tangent[row] += force[1:] @ frame[1:]
        self.normal += self.blend * (np.maximum(0., self._support) - self.normal)
        self.shear += self.blend * (np.linalg.norm(self._tangent, axis=1) - self.shear)
        np.maximum(self.peak, self.normal, out=self.peak)
        for i, (_, _, dof) in enumerate(self.rows):
            if dof is not None:
                self.spring[i] += self.blend * (-data.qfrc_spring[dof] - self.spring[i])
