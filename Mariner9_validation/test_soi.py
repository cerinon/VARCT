import unittest
import numpy as np
from scipy.integrate import solve_ivp
from soi import first_entry, check_bracket


class SOITests(unittest.TestCase):
    def crossing(self, offset):
        y = np.zeros(18)
        y[:3] = [-2., offset, 0.]
        def rhs(t, y):
            dy = np.zeros(18)
            dy[0] = 1.
            return dy
        def event(t, y):
            return np.linalg.norm(y[:3])-1.
        event.direction = -1
        event.terminal = True
        return solve_ivp(rhs, (0, 4), y, first_step=4, max_step=4,
                         dense_output=True, events=event)

    def test_hidden_entry(self):
        sol = self.crossing(.999)
        self.assertEqual(len(sol.t_events[0]), 0)
        self.assertAlmostEqual(first_entry(sol, 1), 2-np.sqrt(1-.999**2), places=9)

    def test_miss(self):
        with self.assertRaises(RuntimeError):
            first_entry(self.crossing(1.001), 1)

    def test_bracket(self):
        check_bracket(2, [1, 3], 'test')
        for t in (0, 4):
            with self.assertRaises(RuntimeError):
                check_bracket(t, [1, 3], 'test')


if __name__ == '__main__':
    unittest.main()
