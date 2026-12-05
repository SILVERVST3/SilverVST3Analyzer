import tempfile
import unittest
from pathlib import Path
from generate_vst3 import create_project
from test_export_cpp import report

class TestGenerator(unittest.TestCase):
    def test_all_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i,(kind,nc) in enumerate((("fir",0),("hybrid_fir_iir",0),("mlp",0),("temporal_mlp",0),("conditioned_temporal_mlp",1),("conditioned_temporal_mlp",2))):
                r,_=report(kind,2,2,nc)
                path=Path(tmp)/str(i)
                create_project(r,path,"Silver Model",f"Sm0{i}")
                self.assertIn("PLUGIN_CODE Sm0"+str(i),(path/"CMakeLists.txt").read_text())
                self.assertIn("controls="+str(nc),(path/"Source/Model.h").read_text())
                self.assertIn("createPluginFilter",(path/"Source/PluginProcessor.cpp").read_text())
                self.assertIn("SilverGenerated_VST3",(path/".github/workflows/windows.yml").read_text())
                self.assertIn("48000 Hz",(path/"README.md").read_text())
    def test_bad_name_and_code(self):
        r,_=report("fir")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"out"
            for name,code in (('Bad"Name',"Sm01"),("Silver","bad1"),("Silver","S1234")):
                with self.assertRaises(ValueError): create_project(r,path,name,code)
                self.assertFalse(path.exists())
    def test_no_overwrite(self):
        r,_=report("fir")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            with self.assertRaises(FileExistsError): create_project(r,path,"Silver Model","Sm01")
    def test_invalid_model_no_output(self):
        r,m=report("fir")
        m["weights"].pop()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"out"
            with self.assertRaises(ValueError): create_project(r,path,"Silver Model","Sm01")
            self.assertFalse(path.exists())

if __name__=="__main__": unittest.main()
