import unittest
import numpy as np
from neural_engine import fir_train, mlp_train, predict, evaluate, features, train_dataset
from test_dataset import TestDataset

class TestModels(unittest.TestCase):
    def test_lag_order(self):
        x=np.array([[1,10],[2,20],[3,30]],float)
        self.assertEqual(features(x,2)[1].tolist(),[[2,1],[20,10]])
    def test_fir_stereo(self):
        rng=np.random.default_rng(7)
        weights=np.array([[.5,.1],[.2,-.3],[.1,.7],[-.4,.2]])
        def clip():
            x=rng.uniform(-1,1,(4000,2))
            y=features(x,2).reshape(len(x),-1)@weights+.01
            return x,y,20
        a,b=clip(),clip()
        model=fir_train([a],taps=2,ridge=1e-9)
        self.assertLess(evaluate(model,[(1,*b)])["rmse"],1e-7)
    def test_mlp_saturation(self):
        rng=np.random.default_rng(8)
        x=rng.uniform(-1,1,(6000,1))
        y=.7*np.tanh(3*x)
        model=mlp_train([(x,y,20)],hidden=16,steps=500,batch=128)
        z=rng.uniform(-1,1,(2000,1))
        self.assertLess(evaluate(model,[(1,z,.7*np.tanh(3*z),20)])["rmse"],.035)
    def test_silent_reference(self):
        x=np.ones((20,1))
        model={"kind":"fir","taps":1,"weights":[[0]],"bias":[0]}
        self.assertIsNone(evaluate(model,[(0,x,x*0,1)])["esr"])

class TestEndToEnd(unittest.TestCase):
    def test_fixed_snapshot_dataset(self):
        fixture=TestDataset("test_valid")
        fixture.setUp()
        try:
            report=train_dataset(fixture.folder,taps=4,hidden=8,steps=10,adaptive=False,nonlinear=False)
            self.assertEqual(report["best_on_validation"],"fir")
            self.assertEqual(report["parameter_mode"],"fixed_snapshot")
            self.assertLess(report["models"][0]["validation"]["rmse"],.0001)
            self.assertEqual(len(report["models"][0]["validation"]["clips"]),2)
        finally:
            fixture.doCleanups()

if __name__=="__main__": unittest.main()
