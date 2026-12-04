"""Independent FFT oracle for the native CCIF-style measurement convention."""
import unittest
import numpy as np

def reference(y, sr):
    if len(y) != sr//2 or sr not in (44100, 48000, 96000):
        raise ValueError("Expected a coherent 500 ms window")
    spectrum = 2*np.abs(np.fft.rfft(y))/len(y)
    a = spectrum[np.array([19000,20000,1000,18000,21000])//2]
    carrier = np.linalg.norm(a[:2])
    if min(a[:2]) <= 1e-12:
        return None
    return 100*np.linalg.norm(a[2:])/carrier

class TestIMDReference(unittest.TestCase):
    def test_linear_and_known_products(self):
        for sr in (44100,48000,96000):
            with self.subTest(sr=sr):
                t=np.arange(sr//2)/sr
                sine=lambda f: np.sin(2*np.pi*f*t)
                clean=.2*(sine(19000)+sine(20000))
                self.assertLess(reference(clean,sr),1e-8)
                mixed=clean+.01*sine(1000)+.02*sine(18000)+.03*sine(21000)
                self.assertAlmostEqual(reference(mixed,sr),100*np.sqrt(.01**2+.02**2+.03**2)/np.sqrt(2*.2**2),places=8)
    def test_no_carrier(self):
        self.assertIsNone(reference(np.zeros(24000),48000))

if __name__=="__main__":
    unittest.main()
