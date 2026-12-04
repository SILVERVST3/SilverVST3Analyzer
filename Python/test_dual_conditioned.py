import unittest
from unittest.mock import patch
import tempfile
import json
from pathlib import Path
import numpy as np
from conditioned import train, score, ConditionedPredictor
from dual_conditioned import load, TRAIN_GRID, HELD_GRID, GRID

class TestDual(unittest.TestCase):
    def test_interaction_learning(self):
        rng=np.random.default_rng(23)
        def clip(p):
            x=rng.uniform(-.5,.5,(5000,1))
            a,b=p
            return p,x,(.5+.4*a+.3*b+.6*a*b)*x,100
        model=train([clip(p) for p in TRAIN_GRID],4000,hidden=32,steps=1500,max_per_clip=2048)
        self.assertEqual(model["control_count"],2)
        self.assertLess(score(model,[clip(p) for p in HELD_GRID])["rmse"],.065)
        runtime=ConditionedPredictor(model)
        x=np.ones((257,1))*.2
        with self.assertRaises(ValueError): runtime.process(x,.5)
        expected=ConditionedPredictor(model).process(x,(.25,.75))
        actual=np.concatenate([runtime.process(x[:128],(.25,.75)),runtime.process(x[128:],(.25,.75))])
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)

class TestDualGrid(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        identity={"schema_version":1,"status":"complete","plugin_identifier":"synthetic","plugin_version":"1","sample_rate":48000}
        self.root={**identity,"controls":[{"index":0,"id":"a"},{"index":1,"id":"b"}],"snapshots":[]}
        for k,p in enumerate(GRID):
            child=self.folder/f"position-{k}"; child.mkdir()
            self.root["snapshots"].append({"positions":p,"folder":child.name,"split":"train" if k<9 else "interpolation"})
            m={**identity,"input_channels":1,"output_channels":1,"warmup_frames":1,
               "parameters":[{"index":0,"id":"a","normalized":p[0]},{"index":1,"id":"b","normalized":p[1]},
                             {"index":2,"id":"fixed","normalized":.5}],
               "clips":[{"id":i,"split":"train" if i<4 else "validation","input":f"in-{i}","output":f"out-{i}"} for i in range(6)]}
            (child/"manifest.json").write_text(json.dumps(m))
        (self.folder/"dual.json").write_text(json.dumps(self.root))
    def read(self):
        report={"clips":[{"id":i,"split":"train" if i<4 else "validation","input_sha256":str(i)} for i in range(6)]}
        with patch("dual_conditioned.validate",return_value=report),patch("dual_conditioned.read_float_wav",return_value=(48000,np.ones((4,1)))):
            return load(self.folder)
    def test_coverage(self):
        _,_,_,train_clips,held=self.read()
        self.assertEqual(len(train_clips),36)
        self.assertEqual({c[0] for c in train_clips},set(TRAIN_GRID))
        self.assertEqual(set(held),set(GRID))
        self.assertTrue(all(len(c)==2 for c in held.values()))
    def test_wrong_fixed(self):
        path=self.folder/"position-12"/"manifest.json"
        m=json.loads(path.read_text()); m["parameters"][2]["normalized"]=.75
        path.write_text(json.dumps(m))
        with self.assertRaises(ValueError): self.read()
    def test_wrong_split(self):
        self.root["snapshots"][9]["split"]="train"
        (self.folder/"dual.json").write_text(json.dumps(self.root))
        with self.assertRaises(ValueError): self.read()

if __name__=="__main__": unittest.main()
