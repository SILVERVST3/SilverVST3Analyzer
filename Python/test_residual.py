import unittest
import numpy as np
from neural_engine import residual_train, predict, predict_aligned, evaluate, accept_residual_candidate, residual_features

class TestResidual(unittest.TestCase):
    def test_even_odd_fit_with_delay(self):
        base={"kind":"delayed_fir","taps":5,"latency_samples":4,"weights":[[0.],[0.],[0.],[0.],[.7]],"bias":[0.]}
        def clip(seed):
            x=np.random.default_rng(seed).uniform(-.8,.8,(6000,1))
            z=np.pad(x,((0,4),(0,0)))[4:]
            y=.7*x+.09*z*z-.15*z*z*z
            return x,y,64
        tr=[clip(1)]; held=[(0,*clip(2))]
        model=residual_train(tr,base)
        a=evaluate(base,held); b=evaluate(model,held)
        self.assertLess(b["rmse"],a["rmse"]*.02)
        self.assertTrue(accept_residual_candidate(a,b))
        np.testing.assert_allclose(predict_aligned(model,np.zeros((128,1))),0,atol=1e-12)
    def test_neural_zero_and_bound(self):
        base={"kind":"fir","taps":1,"weights":[[.7]],"bias":[0.]}
        x=np.random.default_rng(6).uniform(-.8,.8,(2000,1))
        m=residual_train([(x,.7*x+.1*x*x,32)],base,"mlp",hidden=8,steps=100)
        np.testing.assert_allclose(predict(m,np.zeros((100,1))),0,atol=1e-12)
        probe=np.full((100,1),4.)
        self.assertLessEqual(np.max(np.abs(predict(m,probe)-predict(base,probe))),m["residual_limit"]+1e-12)
    def test_guard_rejects_regression(self):
        base={"rmse":.1,"clips":[{"clip_id":0,"rmse":.1},{"clip_id":1,"rmse":.1}],"bass_esr":.01}
        new={"rmse":.08,"clips":[{"clip_id":0,"rmse":.11},{"clip_id":1,"rmse":.05}],"bass_esr":.009}
        self.assertFalse(accept_residual_candidate(base,new))
        new["clips"][0]["rmse"]=.08; new["bass_esr"]=.02
        self.assertFalse(accept_residual_candidate(base,new))
        new["bass_esr"]=.01
        self.assertTrue(accept_residual_candidate(base,new))

if __name__=="__main__": unittest.main()
