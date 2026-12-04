import unittest
import numpy as np
from analyze import analyze
class TestAnalysis(unittest.TestCase):
    def test_impulse(self):
        x=np.zeros(4096); x[0]=.25
        y=np.roll(x,12)*.5
        r=analyze(x,y,48000,"impulse")
        self.assertEqual(r["peak_delay_samples"],12)
        self.assertAlmostEqual(r["gain_db"],-6.0205999,places=5)
        self.assertTrue(all(abs(p["db"]+6.0205999)<1e-5 for p in r["response"]))
    def test_harmonics(self):
        t=np.arange(48000)/48000
        x=.25*np.sin(2*np.pi*1000*t)
        y=x+.025*np.sin(2*np.pi*2000*t)
        r=analyze(x,y,48000,"sine")
        self.assertAlmostEqual(r["thd_percent_h2_h15"],10,places=6)
        self.assertAlmostEqual(r["thdn_percent_unweighted"],10,places=6)
if __name__=="__main__": unittest.main()
