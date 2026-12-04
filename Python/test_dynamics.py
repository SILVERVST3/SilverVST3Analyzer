import unittest
import numpy as np
from dynamics import analyze

class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.t=(np.arange(800)+.5)/100
    def test_known_attack_release(self):
        t=self.t
        g=np.zeros_like(t)
        attack=(t>=2)&(t<4)
        release=t>=4
        g[attack]=-12*(1-np.exp(-(t[attack]-2)/.1))
        g[release]=-12*np.exp(-(t[release]-4)/.3)
        r=analyze(t,g)
        self.assertAlmostEqual(r["attack_63_percent_db"]["time_ms"],100,delta=2)
        self.assertAlmostEqual(r["release_63_percent_db"]["time_ms"],300,delta=2)
    def test_linear_gain_has_no_dynamics(self):
        r=analyze(self.t,np.full(800,3.0))
        self.assertIsNone(r["attack_63_percent_db"])
        self.assertIsNone(r["release_63_percent_db"])
    def test_instantaneous_transition(self):
        g=np.where((self.t>=2)&(self.t<4),-12.,0.)
        r=analyze(self.t,g)
        self.assertEqual(r["attack_63_percent_db"]["status"],"below_10_ms_resolution")
    def test_nonfinite(self):
        g=np.zeros(800); g[10]=np.nan
        with self.assertRaises(ValueError): analyze(self.t,g)

if __name__=="__main__":
    unittest.main()
