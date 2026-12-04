import unittest
import numpy as np
from dynamic_probe import analyze, T

def fixture():
    low=10**(-36/20)/np.sqrt(2)
    high=10**(-6/20)/np.sqrt(2)
    quiet=np.full(600,low)
    loud=np.where((T>=1)&(T<3),high,low)
    cont=np.where((T>=1)&(T<5),10**(-18/20),low)
    burst=cont.copy()
    mask=(T>=1)&(T<5)
    burst[mask]=np.where(np.arange(600)[mask]%2==0,cont[mask]*np.sqrt(2),0)
    return {n:np.column_stack([a,a,a*np.sqrt(2),a*np.sqrt(2)]) for n,a in
            zip(("quiet_history","loud_history","continuous","burst"),(quiet,loud,cont,burst))}

class TestProbe(unittest.TestCase):
    def test_linear(self):
        r=analyze(fixture())
        self.assertEqual(r["pre_step_difference_window_ms"],0)
        self.assertAlmostEqual(r["memory_after_loud_history"]["max_abs_db_first_500ms"],0)
        c=r["crest_comparison"]
        self.assertAlmostEqual(c["burst_input_crest_db"]-c["continuous_input_crest_db"],3.0102999566)
        self.assertAlmostEqual(c["burst_minus_continuous_gain_db"],0)
    def test_known_differences(self):
        d=fixture()
        d["loud_history"][97:100,1]*=10**(-2/20)
        d["loud_history"][300:310,1]*=10**(-6/20)
        d["burst"][:,1]*=.5
        r=analyze(d)
        self.assertEqual(r["pre_step_difference_window_ms"],30)
        self.assertAlmostEqual(r["memory_after_loud_history"]["median_db_first_100ms"],-6)
        self.assertAlmostEqual(r["crest_comparison"]["burst_minus_continuous_gain_db"],-6.020599913)
    def test_unmatched_input(self):
        d=fixture()
        d["loud_history"][310,0]*=2
        with self.assertRaises(ValueError): analyze(d)
    def test_unstable_baseline(self):
        d=fixture()
        d["loud_history"][:50,1]*=.5
        self.assertIsNone(analyze(d)["pre_step_difference_window_ms"])

if __name__=="__main__": unittest.main()
