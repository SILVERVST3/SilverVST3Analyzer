import unittest
import numpy as np
from fidelity import compare
from fidelity_dataset import evaluate
from neural_engine import train_dataset
from test_dataset import TestDataset

class TestFidelity(unittest.TestCase):
    def setUp(self):
        self.sr=48000
        self.x=np.random.default_rng(5).uniform(-.4,.4,(self.sr//2,1))
    def test_identity(self):
        r=compare(self.x,self.x,self.sr)
        self.assertEqual(r["esr"],0)
        self.assertEqual(r["max_abs_error"],0)
        self.assertAlmostEqual(r["channels"][0]["correlation"],1)
        self.assertAlmostEqual(r["channels"][0]["spectrum"]["phase_rms_deg"],0)
    def test_gain(self):
        r=compare(self.x,.5*self.x,self.sr)
        self.assertAlmostEqual(r["esr"],.25)
        c=r["channels"][0]
        self.assertAlmostEqual(c["rms_delta_db"],-6.020599913)
        self.assertAlmostEqual(c["envelope"]["rmse_db"],6.020599913)
        for band in c["spectrum"]["bands"]:
            if band["candidate_minus_reference_db"] is not None:
                self.assertAlmostEqual(band["candidate_minus_reference_db"],-6.020599913)
    def test_inverted_polarity(self):
        r=compare(self.x,-self.x,self.sr)
        self.assertAlmostEqual(r["esr"],4)
        self.assertAlmostEqual(r["channels"][0]["correlation"],-1)
        self.assertAlmostEqual(r["channels"][0]["spectrum"]["phase_rms_deg"],180)
    def test_harmonics(self):
        t=np.arange(self.sr//2)/self.sr
        x=.5*np.sin(2*np.pi*1000*t)
        y=x+.05*np.sin(2*np.pi*2000*t)
        r=compare(x[:,None],y[:,None],self.sr,1000)["channels"][0]["tone"]
        self.assertLess(r["reference"]["thd_percent"],1e-8)
        self.assertAlmostEqual(r["candidate"]["thd_percent"],10,places=7)
        self.assertAlmostEqual(r["candidate"]["harmonics_dbc"][0]["dbc"],-20)
    def test_stereo(self):
        x=np.concatenate((self.x,self.x),axis=1)
        y=x.copy(); y[:,1]*=-1
        r=compare(x,y,self.sr)["stereo"]
        self.assertAlmostEqual(r["reference"]["lr_correlation"],1)
        self.assertAlmostEqual(r["candidate"]["lr_correlation"],-1)
        self.assertIsNone(r["candidate"]["side_to_mid_db"])
    def test_silence(self):
        z=np.zeros_like(self.x)
        r=compare(z,z,self.sr)
        self.assertIsNone(r["esr"])
        self.assertIsNone(r["channels"][0]["spectrum"]["phase_rms_deg"])
        self.assertIsNone(r["channels"][0]["envelope"]["rmse_db"])
    def test_invalid(self):
        with self.assertRaises(ValueError): compare(self.x,self.x[:-1],self.sr)
        with self.assertRaises(ValueError): compare(self.x,self.x*np.nan,self.sr)

class TestDatasetFidelity(unittest.TestCase):
    def test_fixed_snapshot(self):
        fixture=TestDataset("test_valid")
        fixture.setUp()
        try:
            report=train_dataset(fixture.folder,taps=2,hidden=8,steps=2,include_temporal=False)
            r=evaluate(fixture.folder,report,"fir")
            self.assertEqual(len(r["validation_cases"]),2)
            self.assertLess(r["rmse"],.0001)
            report["parameters"][0]["normalized"]=.9
            with self.assertRaises(ValueError): evaluate(fixture.folder,report,"fir")
        finally:
            fixture.doCleanups()

if __name__=="__main__": unittest.main()
