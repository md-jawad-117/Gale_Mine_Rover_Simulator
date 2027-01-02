"""Headless checks for the optional airborne controller. Run python -m unittest test_cold_gas."""
import math
import unittest

import mujoco as mj
import numpy as np

from cold_gas import UP, landing_normal
from drive import Drive


class JumpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = Drive("mine", preset="survey", cold_gas=True)

    def pose(self, roll=0., pitch=0., height=2.4, x=-26., speed=0.):
        d = self.drive
        d.reset()
        d.stability.set_enabled(d.data, False)
        q = d.free_q
        d.data.qpos[q:q+3] = [x, 0., d.ground_height(x, 0.)+height]
        axis = np.array([roll, pitch, 0.])
        angle = np.linalg.norm(axis)
        if angle:
            mj.mju_axisAngle2Quat(d.data.qpos[q+3:q+7], axis/angle, angle)
        d.data.qvel[d.chassis_dof] = speed
        mj.mj_forward(d.model, d.data)
        return d.cold_gas

    def test_pairs_and_diagonal(self):
        for roll, pitch, expected in [(0, .3, [0, 1]), (0, -.3, [2, 3]),
                                      (-.3, 0, [0, 2]), (.3, 0, [1, 3])]:
            gas = self.pose(roll, pitch)
            gas.update(self.drive)
            self.assertEqual(list(np.flatnonzero(gas.thrust > .01)), expected)
        gas = self.pose(-.25, .3)
        gas.update(self.drive)
        self.assertEqual(gas.thrust.argmax(), 0)
        self.assertLessEqual(gas.thrust.sum(), gas.total_limit+1e-8)
        self.assertLessEqual(max(gas.thrust), gas.jet_limit+1e-8)

    def test_clearance_and_contact(self):
        d = self.drive
        gas = self.pose(pitch=.1, height=.65)
        self.assertFalse(gas.update(d).any())
        gas = self.pose(pitch=.1)
        self.assertTrue(gas.update(d).any())
        d.soil_support[next(iter(d.stability.wheels))] = (0., 0., 0.)
        self.assertFalse(gas.update(d).any())
        self.assertIsNone(gas.target)

    def test_live_toggle(self):
        gas = self.pose(pitch=.3)
        d = self.drive
        gas.update(d)
        self.assertTrue(gas.firing)
        gas.set_enabled(False)
        self.assertFalse(gas.firing)
        self.assertFalse(gas.plumes)
        self.assertIsNone(gas.target)
        self.assertFalse(gas.update(d).any())
        d.reset()
        self.assertFalse(gas.enabled)
        gas.set_enabled(True)
        self.assertTrue(self.pose(pitch=.3).update(d).any())

    def test_rear_axle_on_crest(self):
        # Center is on the lower flat. Rear tires are 20 cm higher.
        footprint = np.array([[.8, .6], [.8, -.6], [-.8, .6], [-.8, -.6]])
        def ground(x, y):
            return min(.2, max(0., (-x-.4)*.5))
        normal = landing_normal(ground, [0., 0., 2.], [0., 0., 0.], 3.71, 1., footprint)
        self.assertAlmostEqual(normal[0]/normal[2], .2/1.6)
        self.assertAlmostEqual(normal[1], 0.)

    def test_rate_braking(self):
        d = self.drive
        gas = self.pose(pitch=.1)
        d.data.qvel[d.chassis_dof+4] = -1.
        mj.mj_forward(d.model, d.data)
        gas.update(d)
        self.assertGreater(min(gas.thrust[2:]), 0.)
        self.assertLess(max(gas.thrust[:2]), .01)

    def test_flat_and_ramp_touchdown(self):
        d = self.drive
        for x, speed, roll, pitch, slope in [(-26., 0., -.25, .35, 0.),
                                             (-14., 3., 0., 0., 12.3391)]:
            gas = self.pose(roll, pitch, x=x, speed=speed)
            for _ in range(1000):
                d.step(0., 0.)
                if d.stability.contacts(d.model, d.data, d.soil_support)[0]:
                    break
            else:
                self.fail("no touchdown")
            angle = math.radians(slope)
            normal = [math.sin(angle), 0., math.cos(angle)]
            self.assertGreater(d.orientation[:, 2] @ normal, math.cos(math.radians(2.)))
            d.step(0., 0.)
            self.assertFalse(gas.firing)

    def test_lookahead_and_ledge_rejection(self):
        # Flat under the launch point, sloped where the ballistic path ends.
        args = ([0., 0., 2.], [4., 0., 0.], 3.71, 1.)
        normal = landing_normal(lambda x, y: -.2*max(x-2., 0.)+.1*y, *args)
        expected = np.array([.2, -.1, 1.])
        np.testing.assert_allclose(normal, expected/np.linalg.norm(expected), atol=1e-8)
        np.testing.assert_array_equal(landing_normal(lambda x, y: None, *args), UP)
        np.testing.assert_array_equal(landing_normal(lambda x, y: 0. if x < 4.4 else -3., *args), UP)


if __name__ == "__main__":
    unittest.main()
