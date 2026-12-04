"""Independent spectral-fold oracle; not a test of the native host."""
import unittest
import numpy as np

def candidates(sr, hz):
    direct = {h*hz for h in range(1,16) if 0 < h*hz < sr/2}
    folded = {abs((h*hz+sr//2)%sr-sr//2) for h in range(2,16) if h*hz >= sr/2}
    return folded-direct-{0,sr//2}

class TestSpectralFold(unittest.TestCase):
    def test_known_folds(self):
        for sr, expected in [(44100,8100),(48000,12000)]:
            self.assertIn(expected,candidates(sr,18000))
        self.assertNotIn(36000,candidates(96000,18000))
    def test_folded_second_harmonic(self):
        for sr in (44100,48000,96000):
            hz=18000
            t=np.arange(sr//2)/sr
            x=.5*np.sin(2*np.pi*hz*t)
            y=x+x*x
            spectrum=2*np.abs(np.fft.rfft(y))/len(y)
            folded=abs((2*hz+sr//2)%sr-sr//2)
            self.assertAlmostEqual(spectrum[folded//2],.125,places=8)
            self.assertAlmostEqual(spectrum[hz//2],.5,places=8)
    def test_no_double_count(self):
        for sr in (44100,48000,96000):
            for hz in (20,50,100,200,500,1000,2000,5000,10000,15000,18000,20000):
                self.assertTrue(all(0<f<sr/2 and f!=hz for f in candidates(sr,hz)))

if __name__=="__main__":
    unittest.main()
