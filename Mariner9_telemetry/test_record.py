import unittest
from record import thrust_vector, event_flags, FIELDS, vector


class RecorderTests(unittest.TestCase):
    def test_single_nozzle(self):
        self.assertEqual(thrust_vector([dict(thrust_N=10, directions=[[0, 1, 0]])], 10),
                         ([0., 10., 0.], 'single_nozzle_per_engine'))

    def test_multi_nozzle(self):
        self.assertEqual(thrust_vector([dict(thrust_N=10, directions=[[1, 0, 0], [0, 1, 0]])], 10),
                         ([5., 5., 0.], 'equal_nozzle_share_estimate'))

    def test_missing_and_zero(self):
        self.assertEqual(thrust_vector([], 10)[1], 'missing_or_inconsistent')
        self.assertEqual(thrust_vector([], 0), ((0., 0., 0.), 'zero'))
        self.assertEqual(thrust_vector([dict(thrust_N=10, directions=[])], 10)[1], 'missing_or_inconsistent')

    def test_events(self):
        prev = dict(body_end='Kerbin', stage_end=2, thrust_N=0, UT_s=10)
        row = dict(body='Sun', body_end='Sun', stage=1, stage_end=1, thrust_N=5, UT_s=11)
        self.assertEqual(event_flags(prev, row), 'SOI_CHANGE|STAGE_CHANGE|BURN_START')
        row.update(body_end='Duna', UT_s=9)
        self.assertIn('TRANSITION_DURING_SAMPLE', event_flags(prev, row))
        self.assertIn('UT_REVERSED', event_flags(prev, row))

    def test_schema(self):
        row = {}
        vector(row, 'r_local_m', [1, 2, 3])
        self.assertTrue(set(row) <= set(FIELDS))
        self.assertEqual(len(FIELDS), len(set(FIELDS)))


if __name__ == '__main__':
    unittest.main()
