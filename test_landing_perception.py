"""Run with python -m unittest test_landing_perception test_cold_gas."""
import math
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from drive import Drive
from landing_perception import GroundCloud, forecast


WHEELS = np.array([[.6, .7, -.1], [.6, -.7, -.1], [-.6, .7, -.1], [-.6, -.7, -.1]])


def predict(surface, gyro=(0., 0., 0.)):
    x, y = np.mgrid[-4:4:.1, -4:4:.1].reshape(2, -1)
    cloud = GroundCloud(np.column_stack((x, y, surface(x, y))))
    return forecast(cloud, np.array([0., 0., 2.3]), np.zeros(3), np.eye(3),
                    np.array(gyro), WHEELS, np.full(4, .2), 4.)


class ProjectionTests(unittest.TestCase):
    def test_four_crossings_and_normal(self):
        eta, normal = predict(lambda x, y: -.25*x + .1*y)
        z = -.25*WHEELS[:, 0] + .1*WHEELS[:, 1]
        np.testing.assert_allclose(eta, np.sqrt((2.-z)/2.), atol=.001)
        np.testing.assert_allclose(normal/normal[2], [.25, -.1, 1.], atol=.002)
        self.assertEqual(np.argmin(eta), 2)  # rear left

    def test_pitch_rate_changes_first_axle(self):
        for rate in (-.3, .3):
            eta, normal = predict(lambda x, y: x*0., (0., rate, 0.))
            self.assertGreater(rate*(eta[2]-eta[0]), 0.)
            np.testing.assert_allclose(normal, [0., 0., 1.])

    def test_blind_patch(self):
        cloud = GroundCloud(np.empty((0, 3)))
        eta, normal = forecast(cloud, np.zeros(3), np.zeros(3), np.eye(3),
                               np.zeros(3), WHEELS, np.full(4, .2), 3.71)
        self.assertTrue(np.isnan(eta).all())
        self.assertIsNone(normal)


class OnboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = Drive("mine", preset="survey", cold_gas=True, perception=True)

    def setUp(self):
        self.d = self.drive
        self.gas = self.d.cold_gas
        self.gas.set_perception(True)
        self.d.reset()

    def test_moving_ramp_jump_without_map_or_recording(self):
        d = self.d
        q = d.free_q
        d.data.qpos[q:q+3] = [-14., 0., d.ground_height(-14., 0.)+.55]
        d.data.qvel[d.chassis_dof:d.chassis_dof+6] = [3., 0., 2.5, -.15, .2, 0.]
        mj.mj_forward(d.model, d.data)
        d.stability.set_enabled(d.data, False)
        tracked = False
        with patch.object(d, "ground_height", side_effect=AssertionError("map accessed")):
            for i in range(1300):
                d.step(0., 0.)
                nav = self.gas.navigator
                if np.isfinite(nav.eta).all() and nav.state == "PATCH":
                    tracked = True
                if d.stability.contacts(d.model, d.data, d.soil_support)[0]:
                    break
            else:
                self.fail("no contact")
            self.assertTrue(tracked)
            self.assertIsNone(d.survey)
            slope = math.radians(12.3391)
            self.assertGreater(d.orientation[:, 2] @ [math.sin(slope), 0., math.cos(slope)],
                               math.cos(math.radians(3.)))
            d.step(0., 0.)
            self.assertIsNone(self.gas.target)
            self.assertFalse(self.gas.firing)

    def test_switch_and_reset(self):
        d = self.d
        d.data.qpos[d.free_q+2] += .5
        mj.mj_forward(d.model, d.data)
        self.gas.set_perception(False)
        with patch.object(d, "ground_height", wraps=d.ground_height) as truth:
            d.step(0., 0.)
            self.assertTrue(truth.called)
            self.assertIsNotNone(self.gas.target)
            truth.reset_mock()
            self.gas.set_perception(True)
            d.step(0., 0.)
            truth.assert_not_called()
        self.assertIsNotNone(self.gas.navigator.cloud)
        self.assertIsNotNone(self.gas.target)
        d.reset()
        self.assertTrue(self.gas.perception)
        self.assertIsNone(self.gas.navigator.cloud)
        self.assertTrue(np.isnan(self.gas.navigator.eta).all())
        self.assertIsNone(self.gas.target)


if __name__ == "__main__":
    unittest.main()
