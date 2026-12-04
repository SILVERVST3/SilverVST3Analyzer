import unittest
import numpy as np
from compression import fit, knee_curve

class TestCompression(unittest.TestCase):
    def setUp(self):
        self.x=np.arange(-60,1,dtype=float)
    def test_hard_knee(self):
        x=self.x
        r=fit(x,3-.75*np.maximum(x+24,0))
        self.assertEqual(r["status"],"compressor_like_curve")
        self.assertEqual(r["threshold_peak_dbfs"],-24)
        self.assertAlmostEqual(r["ratio"],4,places=8)
        self.assertEqual(r["knee_width_db"],0)
        self.assertAlmostEqual(r["baseline_gain_db"],3,places=8)
    def test_soft_knee(self):
        x=self.x
        r=fit(x,2-.5*knee_curve(x,-20,8))
        self.assertEqual(r["threshold_peak_dbfs"],-20)
        self.assertEqual(r["knee_width_db"],8)
        self.assertAlmostEqual(r["ratio"],2,places=8)
    def test_limiter(self):
        r=fit(self.x,-np.maximum(self.x+12,0))
        self.assertTrue(r["limiter_like"])
        self.assertIsNone(r["ratio"])
    def test_linear(self):
        self.assertEqual(fit(self.x,np.ones(61))["status"],"approximately_linear")
    def test_expander(self):
        self.assertEqual(fit(self.x,np.minimum(self.x+24,0))["status"],"no_reliable_compressor_fit")
    def test_invalid(self):
        with self.assertRaises(ValueError): fit(self.x,np.full(61,np.nan))

if __name__=="__main__":
    unittest.main()
