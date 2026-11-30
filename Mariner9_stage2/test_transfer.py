import math
import unittest
from transfer import plan, fuel_budget, G0


class TransferTests(unittest.TestCase):
    def test_reference(self):
        p = plan()
        self.assertAlmostEqual(p['target_phase_deg'], 44.36, delta=0.1)
        self.assertAlmostEqual(p['transfer_days_6h'], 301.4, delta=2)
        self.assertAlmostEqual(p['departure_dv_m_s'], 1060, delta=20)
        self.assertAlmostEqual(p['capture_dv_m_s'], 600, delta=100)
        self.assertAlmostEqual(p['total_dv_m_s'], p['departure_dv_m_s']+p['capture_dv_m_s'])

    def test_window(self):
        p = plan()
        phase = p['target_phase_deg']
        self.assertEqual(plan(phase_deg=phase)['wait_s'], 0)
        self.assertAlmostEqual(plan(phase_deg=phase+180)['wait_s'], p['synodic_period_s']/2)

    def test_fuel(self):
        p = fuel_budget(1000, 100, 300, 10000, [500, 300])
        m = 1000*math.exp(-800/(300*G0))
        self.assertTrue(p['all_feasible'])
        self.assertAlmostEqual(p['burns'][-1]['final_mass_kg'], m)
        self.assertAlmostEqual(sum(b['burn_time_s'] for b in p['burns']), (1000-m)*300*G0/10000)
        self.assertFalse(fuel_budget(1000, 900, 300, 10000, [10000])['all_feasible'])

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            plan(h1=1000)
        with self.assertRaises(ValueError):
            fuel_budget(100, 200, 300, 10000, [100])


if __name__ == '__main__':
    unittest.main()
