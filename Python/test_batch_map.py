import json
import tempfile
import unittest
from pathlib import Path
from batch_map import aggregate
from test_parameter_map import fixture

class TestBatchMap(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name)
        self.identity={"schema_version":1,"plugin_identifier":"synthetic","plugin_version":"1"}
        self.inventory={**self.identity,"parameters":[
            {"index":0,"id":"gain","name":"Gain","unit":"dB","normalized":.5,"automatable":True,"meta":False},
            {"index":1,"id":"meter","name":"Meter","unit":"","normalized":0,"automatable":False,"meta":False}]}
        self.manifest={**self.identity,"sample_rate":48000,"status":"complete",
                       "planned_indices":[0],"completed":[{"index":0,"file":"parameter-0.json"}],"failed_index":-1}
        self.capture={**fixture(lambda v,f,l:12*v),**self.identity,"sample_rate":48000,
                      "parameter_index":0,"parameter_id":"gain","original_normalized":.5,"baseline_normalized":[.5,0]}
    def write(self):
        for name,data in (("manifest.json",self.manifest),("parameters.json",self.inventory),("parameter-0.json",self.capture)):
            (self.folder/name).write_text(json.dumps(data),encoding="utf-8")
    def test_complete(self):
        self.write()
        r=aggregate(self.folder)
        self.assertTrue(r["complete"])
        self.assertEqual(r["completed_count"],1)
        self.assertEqual(r["parameters"][0]["channels"]["0"]["indicators"],["gain_change"])
    def test_partial(self):
        self.manifest.update(status="incomplete",completed=[])
        self.write()
        with self.assertRaises(ValueError): aggregate(self.folder)
        self.assertEqual(aggregate(self.folder,True)["missing_indices"],[0])
    def test_false_completion(self):
        self.manifest["completed"]=[]
        self.write()
        with self.assertRaises(ValueError): aggregate(self.folder)
    def test_baseline_mismatch(self):
        self.capture["baseline_normalized"]=[.75,0]
        self.write()
        with self.assertRaises(ValueError): aggregate(self.folder)
    def test_meter_variation_allowed(self):
        self.capture["baseline_normalized"]=[.5,.75]
        self.write()
        self.assertTrue(aggregate(self.folder)["complete"])
    def test_wrong_version(self):
        self.capture["plugin_version"]="2"
        self.write()
        with self.assertRaises(ValueError): aggregate(self.folder)
    def test_unexpected_filename(self):
        self.manifest["completed"][0]["file"]="../parameter-0.json"
        self.write()
        with self.assertRaises(ValueError): aggregate(self.folder)

if __name__=="__main__": unittest.main()
