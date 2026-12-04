import unittest
import numpy as np
from neural_engine import delayed_fir_train, predict, predict_aligned, evaluate
from export_cpp import generate

class TestAdaptiveFir(unittest.TestCase):
    def test_advance_and_latency(self):
        rng=np.random.default_rng(11)
        def clip():
            x=rng.uniform(-.5,.5,(3000,2))
            y=np.pad(x,((0,4),(0,0)))[4:]
            return x,y,32
        model=delayed_fir_train([clip()],taps=16,latency=4,ridge=1e-10)
        x,y,warm=clip()
        self.assertEqual(model["latency_samples"],4)
        np.testing.assert_allclose(predict_aligned(model,x)[warm:],y[warm:],atol=1e-8)
        np.testing.assert_allclose(predict(model,x)[warm+4:],y[warm:-4],atol=1e-8)
        self.assertLess(evaluate(model,[(0,x,y,warm)])["rmse"],1e-8)
        report={"schema_version":1,"alignment":"reported_latency_removed","sample_rate":48000,
                "input_channels":2,"output_channels":2,"parameter_mode":"fixed_snapshot",
                "models":[model],"best_on_validation":"delayed_fir"}
        self.assertIn("latencySamples=4",generate(report))
        model["latency_samples"]=16
        with self.assertRaises(ValueError): generate(report)
    def test_invalid_delay(self):
        with self.assertRaises(ValueError): delayed_fir_train([],16,17)
    def test_causal_no_delay(self):
        x=np.random.default_rng(2).normal(0,.1,(1000,1))
        model=delayed_fir_train([(x,.5*x,10)],taps=8,latency=0,ridge=1e-10)
        np.testing.assert_allclose(predict_aligned(model,x),.5*x,atol=1e-8)

if __name__=="__main__": unittest.main()
