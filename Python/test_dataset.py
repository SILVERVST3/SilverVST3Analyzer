import json
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
from dataset import read_float_wav, validate

def write_wav(path,x,sr=44100):
    ch=x.shape[1]
    raw=x.astype("<f4").tobytes()
    def chunk(tag,content):
        return tag+struct.pack("<I",len(content))+content
    body=b"WAVE"+chunk(b"fmt ",struct.pack("<HHIIHH",3,ch,sr,sr*ch*4,ch*4,32))+chunk(b"fact",struct.pack("<I",len(x)))+chunk(b"data",raw)
    path.write_bytes(b"RIFF"+struct.pack("<I",len(body))+body)

class TestDataset(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        sr=44100
        self.manifest={"schema_version":1,"status":"complete","parameter_mode":"fixed_snapshot","alignment":"reported_latency_removed",
            "sample_rate":sr,"frames_per_clip":4*sr,"warmup_frames":sr,"block_size":512,"plugin_identifier":"synthetic",
            "input_channels":1,"output_channels":1,"parameters":[{"index":0,"normalized":.5}],"clips":[]}
        for i in range(6):
            x=np.random.default_rng(i).uniform(-.5,.5,(4*sr,1)).astype(np.float32)
            a,b=f"clip-{i}-input.wav",f"clip-{i}-output.wav"
            write_wav(self.folder/a,x); write_wav(self.folder/b,2*x)
            self.manifest["clips"].append({"id":i,"seed":i,"split":"train" if i<4 else "validation","input":a,"output":b,"reported_latency_samples":0})
        self.save()
    def save(self):
        (self.folder/"manifest.json").write_text(json.dumps(self.manifest))
    def test_valid(self):
        result=validate(self.folder)
        self.assertEqual(result["training_clips"],4)
        self.assertEqual(result["validation_seconds_after_warmup"],6)
        self.assertAlmostEqual(result["clips"][0]["output_rms"]/result["clips"][0]["input_rms"],2)
    def test_incomplete(self):
        self.manifest["status"]="incomplete"; self.save()
        with self.assertRaises(ValueError): validate(self.folder)
    def test_duplicate(self):
        (self.folder/"clip-4-input.wav").write_bytes((self.folder/"clip-0-input.wav").read_bytes())
        with self.assertRaises(ValueError): validate(self.folder)
    def test_truncated(self):
        p=self.folder/"clip-0-input.wav"
        p.write_bytes(p.read_bytes()[:-4])
        with self.assertRaises(ValueError): read_float_wav(p)
    def test_nonfinite(self):
        p=self.folder/"clip-0-output.wav"
        write_wav(p,np.array([[np.nan]],dtype=np.float32))
        with self.assertRaises(ValueError): read_float_wav(p)
    def test_wrong_split(self):
        self.manifest["clips"][4]["split"]="train"; self.save()
        with self.assertRaises(ValueError): validate(self.folder)

if __name__=="__main__": unittest.main()
