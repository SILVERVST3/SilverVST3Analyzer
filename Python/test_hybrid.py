import unittest
import numpy as np
from neural_engine import hybrid_fir_train, delayed_fir_train, bass_lowpass, evaluate, predict_aligned, bass_validation, accept_bass_candidate

class TestHybrid(unittest.TestCase):
    def test_fit_slow_tail(self):
        sr=48000
        def clip(seed):
            x=np.random.default_rng(seed).normal(0,.2,(sr//2,2))
            y=.6*x+1.7*bass_lowpass(x,sr,40.)
            return x,y,4000
        train=[clip(11)]; held=[(0,*clip(12))]
        base=delayed_fir_train(train,16,0)
        model=hybrid_fir_train(train,16,0,sr,(40.,),ridge=1e-10)
        self.assertLess(evaluate(model,held)["rmse"],1e-6)
        a={**evaluate(base,held),"bass_esr":bass_validation(base,held,sr)}
        b={**evaluate(model,held),"bass_esr":bass_validation(model,held,sr)}
        self.assertTrue(accept_bass_candidate(a,b))
    def test_invalid_cutoff(self):
        x=np.ones((100,1))
        with self.assertRaises(ValueError): hybrid_fir_train([(x,x,10)],8,0,48000,(-20.,))
    def test_delay(self):
        rng=np.random.default_rng(5)
        x=rng.normal(0,.2,(2000,1))
        y=.5*np.pad(x,((0,4),(0,0)))[4:]
        model=hybrid_fir_train([(x,y,50)],16,4,48000,(80.,),ridge=1e-10)
        np.testing.assert_allclose(predict_aligned(model,x)[50:],y[50:],atol=1e-6)

if __name__=="__main__": unittest.main()
