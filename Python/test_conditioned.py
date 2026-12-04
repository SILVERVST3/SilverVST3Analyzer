import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
from conditioned import train, score, ConditionedPredictor, load
from test_dataset import write_wav

class TestConditioned(unittest.TestCase):
    def test_interpolation(self):
        rng=np.random.default_rng(22)
        def clip(p):
            x=rng.uniform(-.5,.5,(10000,1))
            return p,x,(.5+p)*x,200
        model=train([clip(p) for p in (0,.5,1)],4000,hidden=32,steps=1500,max_per_clip=4096)
        self.assertLess(score(model,[clip(.25),clip(.75)])["rmse"],.06)
        x=np.ones((1025,1))*.2
        a=ConditionedPredictor(model).process(x,.5)
        r=ConditionedPredictor(model)
        b=np.concatenate([r.process(x[i:i+137],.5) for i in range(0,len(x),137)])
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)
    def test_invalid_position(self):
        from conditioned import augment
        with self.assertRaises(ValueError): augment(np.ones((2,1)),1.1)

class TestConditionedCapture(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        sr=44100
        identity={"schema_version":1,"status":"complete","plugin_identifier":"synthetic","plugin_version":"1","sample_rate":sr}
        root={**identity,"parameter_index":0,"parameter_id":"gain","snapshots":[]}
        for k in range(5):
            p=k/4
            child=self.folder/f"position-{k}"
            child.mkdir()
            root["snapshots"].append({"position":p,"folder":child.name,"split":"train" if k%2==0 else "interpolation"})
            m={**identity,"parameter_mode":"fixed_snapshot","alignment":"reported_latency_removed",
               "frames_per_clip":4*sr,"warmup_frames":sr,"block_size":512,"input_channels":1,"output_channels":1,
               "parameters":[{"index":0,"id":"gain","normalized":p},{"index":1,"id":"other","normalized":.5}],"clips":[]}
            for i in range(6):
                x=np.random.default_rng(i).uniform(-.5,.5,(4*sr,1)).astype(np.float32)
                a,b=f"clip-{i}-input.wav",f"clip-{i}-output.wav"
                write_wav(child/a,x); write_wav(child/b,x*(.5+p))
                m["clips"].append({"id":i,"seed":i,"split":"train" if i<4 else "validation","input":a,"output":b,"reported_latency_samples":0})
            (child/"manifest.json").write_text(json.dumps(m))
        (self.folder/"conditioned.json").write_text(json.dumps(root))
    def test_split(self):
        _,_,_,train_clips,held=load(self.folder)
        self.assertEqual(len(train_clips),12)
        self.assertEqual({c[0] for c in train_clips},{0,.5,1})
        self.assertEqual(set(held),{0,.25,.5,.75,1})
        self.assertTrue(all(len(v)==2 for v in held.values()))
    def test_other_parameter_changed(self):
        path=self.folder/"position-2"/"manifest.json"
        m=json.loads(path.read_text()); m["parameters"][1]["normalized"]=.8
        path.write_text(json.dumps(m))
        with self.assertRaises(ValueError): load(self.folder)

if __name__=="__main__": unittest.main()
