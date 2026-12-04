import unittest
import itertools
from interaction import analyze

def fixture(gain=lambda a,b,r: 2*a+3*b, thdn=lambda a,b,r: 0):
    return {"schema_version":1,"plugin_identifier":"synthetic","plugin_version":"1",
            "sample_rate":48000,"output_channels":1,"parameter_a_index":0,"parameter_b_index":1,
            "rows":[{"output_channel":0,"frequency_hz":f,"input_peak_dbfs":l,
                     "a":a,"b":b,"repeat":r,"latency_samples":0,
                     "fundamental_gain_db":gain(a,b,r),"thdn_percent":thdn(a,b,r)}
                    for f,l,a,b,r in itertools.product((100,1000,10000),(-36,-12),(0,1),(0,1),(0,1))]}
class TestInteraction(unittest.TestCase):
    def result(self,d): return analyze(d)["groups"][0]
    def test_additive(self):
        r=self.result(fixture())["fundamental_gain_db"]
        self.assertEqual(r["status"],"not_detected")
        self.assertEqual(r["interaction_contrast"],0)
    def test_coupled(self):
        r=self.result(fixture(lambda a,b,r:2*a+3*b+4*a*b))["fundamental_gain_db"]
        self.assertEqual(r["status"],"interaction_detected")
        self.assertEqual(r["interaction_contrast"],4)
    def test_order_sensitive(self):
        r=self.result(fixture(lambda a,b,r:2*a+3*b+4*a*b+r))["fundamental_gain_db"]
        self.assertEqual(r["status"],"repeat_or_order_sensitive")
    def test_distortion(self):
        r=self.result(fixture(thdn=lambda a,b,r:2*a*b))["thdn_percent"]
        self.assertEqual(r["status"],"interaction_detected")
        self.assertEqual(r["interaction_contrast"],2)
    def test_missing_fundamental(self):
        r=self.result(fixture(lambda a,b,r:None if a==0 else 3))["fundamental_gain_db"]
        self.assertEqual(r["status"],"missing_fundamental")
    def test_incomplete(self):
        d=fixture(); d["rows"].pop()
        with self.assertRaises(ValueError): analyze(d)
    def test_duplicate(self):
        d=fixture(); d["rows"].append(d["rows"][0])
        with self.assertRaises(ValueError): analyze(d)
if __name__=="__main__": unittest.main()
