import unittest
from parameter_map import analyze

def fixture(gain=lambda v,f,l: 0, thdn=lambda v: 0, latency=lambda v: 0):
    return {"schema_version":1,"rows":[
        {"requested_normalized":v,"observed_normalized":v,"output_channel":0,
         "frequency_hz":f,"input_peak_dbfs":l,"fundamental_gain_db":gain(v,f,l),
         "thdn_percent":thdn(v),"latency_samples":latency(v)}
        for v in (0,.25,.5,.75,1) for f in (100,1000,10000) for l in (-36,-12)]}

class TestMap(unittest.TestCase):
    def flags(self,d): return analyze(d)["channels"]["0"]["indicators"]
    def test_gain(self):
        self.assertEqual(self.flags(fixture(lambda v,f,l:12*v)),["gain_change"])
    def test_eq(self):
        self.assertIn("frequency_dependent",self.flags(fixture(lambda v,f,l:8*v if f==100 else 0)))
    def test_level(self):
        self.assertIn("level_dependent",self.flags(fixture(lambda v,f,l:-8*v if l==-12 else 0)))
    def test_latency_and_distortion(self):
        self.assertEqual(self.flags(fixture(thdn=lambda v:v,latency=lambda v:64*v)),
                         ["latency_change","residual_distortion_or_noise_change"])
    def test_missing_fundamental(self):
        self.assertIn("fundamental_missing",self.flags(fixture(lambda v,f,l:None if v==0 else 0)))
    def test_unchanged(self):
        self.assertEqual(self.flags(fixture()),["no_change_detected_in_test_grid"])
    def test_incomplete(self):
        d=fixture(); d["rows"].pop()
        with self.assertRaises(ValueError): analyze(d)
    def test_duplicate(self):
        d=fixture(); d["rows"].append(d["rows"][0])
        with self.assertRaises(ValueError): analyze(d)

if __name__=="__main__": unittest.main()
