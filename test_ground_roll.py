"""Grounded roll-assist tests. Run python -m unittest test_ground_roll."""
import math
import unittest

import numpy as np

from drive import Drive
from flight_research import FlightOptions


class GroundRollTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = Drive("mine", preset="survey", cold_gas=True, perception=True,
                          flight_options=FlightOptions(unlimited=False))

    def setUp(self):
        self.d = self.drive
        self.gas = self.d.cold_gas
        self.d.reset()
        self.gas.set_enabled(True)
        self.gas.set_ground(True)

    def simulate(self, moment, enabled):
        d, gas = self.d, self.gas
        d.reset()
        gas.set_ground(enabled)
        peak = pulses = 0
        for i in range(1050):
            # Reproducible external disturbance, only in this test harness.
            d.data.xfrc_applied[d.chassis, 3] = moment if 230 <= i < 570 else 0.
            d.step(0., 0.)
            roll = math.degrees(math.atan2(d.orientation[2, 1], d.orientation[2, 2]))
            peak = max(peak, abs(roll))
            if gas.ground_side:
                if not gas.options.unlimited:
                    self.assertLessEqual(gas.thrust.max(), gas.jet_limit+1e-8)
                    self.assertLessEqual(gas.thrust.sum(), gas.total_limit+1e-8)
                pulses += 1
                self.assertIsNone(gas.target)
                self.assertEqual(gas.ground_side, np.sign(roll))
                pair = [0, 2] if roll > 0. else [1, 3]
                self.assertEqual(list(np.flatnonzero(gas.thrust)), pair)
                self.assertLess(gas.wrench[:3] @ d.orientation[:, 2], 0.)
                self.assertLess(roll*(gas.wrench[3:] @ d.orientation[:, 0]), 0.)
        self.assertFalse(gas.ground_side)
        return peak, pulses

    def test_both_directions_and_disabled_control(self):
        # Retain the original uncapped recovery benchmark.
        self.d = Drive("mine", preset="survey", cold_gas=True, perception=True,
                       flight_options=FlightOptions(unlimited=True))
        self.gas = self.d.cold_gas
        peak, count = self.simulate(520., False)
        self.assertGreater(peak, 90.)
        self.assertEqual(count, 0)
        for moment in (-520., 520.):
            with self.subTest(moment=moment):
                peak, count = self.simulate(moment, True)
                self.assertLess(peak, 50.)
                self.assertGreater(count, 0)
                self.assertGreater(self.d.orientation[2, 2], .98)

    def test_capped_recovery(self):
        for moment in (-520., 520.):
            with self.subTest(moment=moment):
                peak, count = self.simulate(moment, True)
                self.assertGreater(count, 0)
                self.assertLess(peak, 50.)
                # Check the capped response at 2.1 s and after settling at 2.4 s.
                self.assertGreater(self.d.orientation[2, 2], math.cos(math.radians(16.)))
                for _ in range(150):
                    self.d.step(0., 0.)
                self.assertGreater(self.d.orientation[2, 2], math.cos(math.radians(2.)))

    def test_no_fire_when_level_or_recovering(self):
        d, g = self.d, self.gas
        d.wheel_loads.normal[:] = [0., 140., 0., 140.]
        g.navigator.filter.gyro[0] = 1.
        for _ in range(30):
            self.assertFalse(g.ground_update(d).any())
        g.navigator.rotation[2] = [0., .4, .9165]
        for _ in range(5):
            self.assertFalse(g.ground_update(d).any())
        g.navigator.filter.gyro[0] = -.3
        for _ in range(30):
            self.assertFalse(g.ground_update(d).any())

    def test_no_queued_ground_thrust_after_toggle_or_liftoff(self):
        d, g = self.d, self.gas
        g.navigator.rotation[2] = [0., .4, .9165]
        g.navigator.filter.gyro[0] = 1.
        d.wheel_loads.normal[:] = [0., 140., 0., 140.]
        for _ in range(18):
            g.ground_update(d)
        self.assertTrue(g.firing)
        g.set_ground(False)
        self.assertFalse(g.firing)
        self.assertFalse(g.valves.output.any())
        self.assertTrue(g.enabled)
        g.set_ground(True)
        for _ in range(18):
            g.ground_update(d)
        self.assertTrue(g.firing)
        g.update(d)  # fresh mine spawn is airborne below the height threshold
        self.assertFalse(g.firing)
        self.assertFalse(g.ground_side)
        self.assertFalse(g.valves.output.any())

    def test_normal_turns(self):
        d = Drive("gale", preset="survey", cold_gas=True, perception=True,
                  flight_options=FlightOptions(unlimited=False))
        for turn in (0., 1., -1.):
            for _ in range(950):
                d.step(1., turn, boost=True)
                self.assertFalse(d.cold_gas.ground_side)


if __name__ == "__main__":
    unittest.main()
