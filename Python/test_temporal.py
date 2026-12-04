import unittest
import numpy as np
from temporal import TemporalFeatures, transform, DEFAULT_LAGS, DEFAULT_TIMES_MS
from neural_engine import temporal_train, TemporalPredictor, predict, mlp_train, evaluate

class TestTemporal(unittest.TestCase):
    def test_scalar_reference(self):
        x=np.random.default_rng(42).normal(size=(257,2))
        f=transform(x,48000)
        for j,t in enumerate(DEFAULT_TIMES_MS):
            a=np.exp(-1000/(48000*t))
            p=np.zeros(2)
            for i,row in enumerate(x):
                p=a*p+(1-a)*row*row
                np.testing.assert_allclose(f[i,(len(DEFAULT_LAGS)+j)*2:(len(DEFAULT_LAGS)+j+1)*2],np.sqrt(p),rtol=1e-6,atol=1e-7)
    def test_block_state(self):
        x=np.random.default_rng(4).uniform(-1,1,(4097,2))
        a=transform(x,48000)
        runtime=TemporalFeatures(48000,2)
        b=np.concatenate([runtime.process(x[i:i+137]) for i in range(0,len(x),137)])
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)
        runtime.reset()
        np.testing.assert_array_equal(a,runtime.process(x))
    def test_causal(self):
        x=np.ones((100,1))
        y=x.copy(); y[50:]=0
        np.testing.assert_array_equal(transform(x,44100)[:50],transform(y,44100)[:50])
    def test_learning_memory(self):
        rng=np.random.default_rng(17)
        def make():
            x=rng.uniform(-1,1,(12000,1))*np.repeat(rng.uniform(.1,1,12),1000)[:,None]
            f=transform(x,4000)
            # Target is a saturating response to a delayed sample, impossible for a memoryless MLP.
            y=np.tanh(2*f[:,3:4]).astype(float)
            return x,y,200
        a,b=make(),make()
        static=mlp_train([a],hidden=16,steps=500,batch=128)
        temporal=temporal_train([a],4000,hidden=24,steps=700,batch=128)
        sm=evaluate(static,[(1,*b)])["rmse"]
        tm=evaluate(temporal,[(1,*b)])["rmse"]
        self.assertLess(tm,.12)
        self.assertLess(tm,.4*sm)
        runtime=TemporalPredictor(temporal)
        y=np.concatenate([runtime.process(b[0][i:i+137]) for i in range(0,len(b[0]),137)])
        np.testing.assert_allclose(y,predict(temporal,b[0]),rtol=1e-6,atol=1e-7)
    def test_envelope_memory(self):
        x=np.concatenate((np.ones(400),np.zeros(400)))[:,None]
        z=transform(x,4000)
        self.assertGreater(z[600,-1],z[600,len(DEFAULT_LAGS)])
        self.assertGreater(z[600,-1],0)
if __name__=="__main__": unittest.main()
