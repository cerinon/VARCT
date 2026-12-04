import unittest
import numpy as np
from recover import intervals, propagate


class RecoveryTests(unittest.TestCase):
    def test_switch_from_mass(self):
        parts=list(intervals(np.array([0.,1.]),np.array([100.,98.]),np.array([0.,10.]),np.array([[0.,0.,0.],[1.,0.,0.]]),'edges'))
        self.assertAlmostEqual(parts[0][1],.8)
        self.assertAlmostEqual(parts[1][0],.8)
        self.assertEqual(parts[1][2:4],(10.,10.))

    def test_mass_interval(self):
        parts=list(intervals(np.array([0.,2.]),np.array([100.,94.]),np.array([5.,5.]),np.array([[1.,0.,0.],[1.,0.,0.]]),'mass'))
        self.assertEqual(parts[0][2:4],(3.,3.))

    def test_impossible_switch(self):
        with self.assertRaises(ValueError):
            list(intervals(np.array([0.,1.]),np.array([100.,80.]),np.array([0.,10.]),np.array([[0.,0.,0.],[1.,0.,0.]]),'edges'))

    def test_impulse_and_velocity(self):
        y=np.r_[1e6,0.,0.,0.,0.,0.,100.,np.zeros(6)]
        u=np.array([1.,0.,0.])
        z=propagate(y,0.,2.,0.,3.,3.,u,u,3000.)
        self.assertAlmostEqual(z[6],94.)
        self.assertAlmostEqual(z[7],18000.,places=6)
        self.assertAlmostEqual(z[10],3000.*np.log(100./94.),places=6)
        self.assertAlmostEqual(z[3],z[10],places=8)


if __name__=='__main__':
    unittest.main()
