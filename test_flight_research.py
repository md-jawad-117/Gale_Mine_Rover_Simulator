"""Checks for the controller, sensor interface and numerical model."""
import unittest
import numpy as np
from flight_research import (BEAMS, INVERSE, FlightOptions, Valves, InertialFilter,
                             allocate, choose_command)
from cold_gas import CORNERS
from landing_perception import flight_paths
from drive import Drive


class SensorTests(unittest.TestCase):
    def test_los_inversion_and_dropout(self):
        v = np.array([5., 2., -.7])
        np.testing.assert_allclose(INVERSE @ (BEAMS @ v), v, atol=1.e-10)
        f = InertialFilter(3.71)
        for i in range(200):
            f.step(np.zeros(3), np.array([0., 0., 3.71]), v if i < 100 else None, .002)
        np.testing.assert_allclose(f.velocity, v, atol=1.e-8)
        self.assertGreater(f.age, .16)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(), 0.)

    def test_impulse_is_not_tilt(self):
        f = InertialFilter(3.71)
        for speed in ([0., 0., 0.], [12., 0., 2.6]):
            f.step(np.zeros(3), np.array([0., 0., 3.71]), np.array(speed), .002)
        self.assertGreater(f.velocity[0], 11.9)
        np.testing.assert_allclose(f.rotation, np.eye(3), atol=.001)

    def test_scan_delay_and_reproducibility(self):
        d = Drive("mine", preset="survey", cold_gas=True, perception=True)
        nav = d.cold_gas.navigator
        packets = []
        for _ in range(2):
            d.reset()
            d.step(0., 0.)
            self.assertEqual(len(nav.cloud.points), 0)
            for _ in range(22):
                d.step(0., 0.)
            self.assertGreater(len(nav.cloud.points), 30)
            packets.append(nav.cloud.points.copy())
        np.testing.assert_array_equal(*packets)


class FlightTests(unittest.TestCase):
    def test_forecast_includes_lift_rotation_and_travel(self):
        times = np.arange(0., .51, .01)
        travel = np.array([.06, .06, 0., 0.])
        spring = travel, np.zeros(4), np.full(4, 100.), np.full(4, 20.), np.tile([-.1, .1], (4, 1))
        paths, com, attitude = flight_paths(times, np.zeros(3), np.zeros(3), np.eye(3),
                                             np.zeros(3), 4., np.zeros((4, 3)), np.zeros(4),
                                             1., np.array([0., 1., 0.]), spring)
        self.assertGreater(com[-1, 2], -.5)
        self.assertGreater(com[-1, 0], 0.)
        self.assertGreater(attitude[-1, 0, 2], .01)
        self.assertAlmostEqual(paths[0, 0, 2], .06)
        self.assertLess(paths[-1, 0, 2]-paths[-1, 3, 2], .005)

    def test_valve_delay_hold_decay_cutoff(self):
        v = Valves(FlightOptions(delayed=True))
        output = [v.step(np.ones(4) if i == 0 else np.zeros(4), i*.002, .002)[0]
                  for i in range(35)]
        self.assertEqual(sum(output[:6]), 0.)
        self.assertGreater(output[10], output[6])
        self.assertLess(output[-1], output[10])
        v.clear()
        self.assertFalse(v.output.any())
        self.assertFalse(v.pipeline)
        np.testing.assert_equal(Valves(FlightOptions()).step(np.ones(4), 0., .002), np.ones(4))

    def test_unlimited_torque_and_constrained_feasibility(self):
        torques = np.array([[100., -130.], [-250., 400.], [0., 0.]])
        com = np.array([.04, -.03, 0.])
        span = np.array([.43, .46])
        capped, free = (allocate(torques, com, span, CORNERS, 150., 90., u)
                        for u in (False, True))
        self.assertLessEqual(capped.max(), 90.+1.e-8)
        self.assertLessEqual(capped.sum(1).max(), 150.+1.e-8)
        self.assertGreater(free.max(), 90.)
        arms = span*CORNERS-com[:2]
        np.testing.assert_allclose(free @ np.column_stack((arms[:, 1], -arms[:, 0])), torques)
        self.assertTrue((free >= 0.).all())

    def test_predictive_brakes(self):
        d = Drive("mine", preset="survey", cold_gas=True, perception=True,
                  flight_options=FlightOptions(delayed=True, unlimited=True))
        gas = d.cold_gas
        gas.navigator.eta[:] = .22
        cmd = choose_command(gas, np.array([0., -.04]), np.array([0., -1.]), gas.navigator.com, CORNERS)
        self.assertGreater(cmd[2:].sum(), cmd[:2].sum())
        gas.valves.step(cmd, 0., .002)
        gas.set_enabled(False)
        self.assertFalse(gas.valves.pipeline)


if __name__ == "__main__":
    unittest.main()
