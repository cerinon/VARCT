import math
import unittest
import numpy as np
from burn import Engine, G0, propagate, orbital_elements


class BurnTests(unittest.TestCase):
    def test_rocket_equation(self):
        e = Engine(10000, 300, 100)
        y = [1000, 0, 0, 0, 20, 0, 1000]
        r = propagate(y, 50, 0, e, [0, 1, 0])
        m = 1000-e.mdot*50
        self.assertAlmostEqual(r.y[-1, 6], m, places=9)
        self.assertAlmostEqual(r.y[-1, 4], 20+300*G0*math.log(1000/m), places=6)

    def test_depletion(self):
        e = Engine(10000, 300, 900)
        r = propagate([1000, 0, 0, 0, 20, 0, 1000], 100, 0, e, [0, 1, 0])
        self.assertAlmostEqual(r.powered_time, 100/e.mdot)
        self.assertEqual(r.y[-1, 6], 900)
        self.assertTrue(np.all(r.y[:, 6] >= 900))
        self.assertAlmostEqual(r.y[-1, 4], 20+300*G0*math.log(1000/900), places=6)
        self.assertEqual(r.t[-1], 100)

    def test_coast_circle(self):
        mu, radius = 3.5316e12, 680000
        speed = math.sqrt(mu/radius)
        r = propagate([radius, 0, 0, 0, speed, 0, 1000],
                      2*math.pi*radius/speed, mu, Engine(0, 300, 100))
        self.assertLess(np.linalg.norm(r.y[-1, :3]-[radius, 0, 0]), .02)
        self.assertEqual(r.y[-1, 6], 1000)

    def test_orbital_burns(self):
        mu, radius = 3.5316e12, 680000
        y = [radius, 0, 0, 0, math.sqrt(mu/radius), 0, 6000]
        initial = orbital_elements(y, mu)['energy_j_kg']
        e = Engine(60000, 320, 3000)
        for direction, sign in [('prograde', 1), ('retrograde', -1)]:
            r = propagate(y, 20, mu, e, direction, min_radius=670000)
            self.assertGreater(sign*(orbital_elements(r.y[-1], mu)['energy_j_kg']-initial), 0)

    def test_boundary(self):
        r = propagate([1000, 0, 0, -20, 0, 0, 1000], 30, 0,
                      Engine(0, 300, 100), min_radius=800)
        self.assertEqual(r.status, 'radius_limit')
        self.assertAlmostEqual(r.t[-1], 10)
        self.assertAlmostEqual(np.linalg.norm(r.y[-1, :3]), 800)

    def test_inputs(self):
        with self.assertRaises(ValueError):
            Engine(-1, 300, 100)
        with self.assertRaises(ValueError):
            propagate([1000, 0, 0, 0, 20, 0, 50], 10, 0, Engine(1, 300, 100))
        with self.assertRaises(ValueError):
            propagate([1000, 0, 0, 0, 20, 0, 1000], 10, 0, Engine(1, 300, 100), [0, 0, 0])

    def test_zero_duration(self):
        y = [1000, 0, 0, 0, 20, 0, 1000]
        r = propagate(y, 0, 0, Engine(10000, 300, 100))
        np.testing.assert_array_equal(r.y, [y])
        self.assertEqual(r.powered_time, 0)


if __name__ == '__main__':
    unittest.main()
