import tempfile
import unittest
from pathlib import Path
import json
from unittest.mock import patch
from pipeline import run
from test_export_cpp import report

class TestPipeline(unittest.TestCase):
    def test_success_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dataset=root/"data"; dataset.mkdir()
            (dataset/"manifest.json").write_text("{}")
            output=root/"job"
            r,_=report("fir")
            with patch("neural_engine.train_dataset",return_value=r), patch("fidelity_dataset.evaluate",return_value={"rmse":.02,"esr":.01}):
                status=run(dataset,output,"Silver Model","Sm01")
            self.assertEqual(status["status"],"complete")
            self.assertEqual(json.loads((output/"status.json").read_text())["validation_esr"],.01)
            self.assertTrue((output/"Plugin/Source/Model.h").is_file())
            self.assertTrue((output/"Plugin/.github/workflows/windows.yml").is_file())
            self.assertTrue((output/"models.json").is_file())
            self.assertTrue((output/"fidelity.json").is_file())
            with self.assertRaises(FileExistsError): run(dataset,output,"Silver Model","Sm01")
    def test_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dataset=root/"data"; dataset.mkdir()
            (dataset/"dual.json").write_text("{}")
            output=root/"job"
            with patch("dual_conditioned.train_dataset",side_effect=ValueError("bad dataset")):
                with self.assertRaises(ValueError): run(dataset,output,"Silver Model","Sm01")
            status=json.loads((output/"status.json").read_text())
            self.assertEqual(status["status"],"failed")
            self.assertEqual(status["stage"],"training")
            self.assertIn("bad dataset",status["error"])
            self.assertFalse((output/"Plugin").exists())
    def test_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"manifest.json").write_text("{}")
            (root/"conditioned.json").write_text("{}")
            with self.assertRaises(ValueError): run(root,root/"job","Silver Model","Sm01")
    def test_invalid_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with self.assertRaises(ValueError): run(root,root/"job",'Invalid"Name',"Sm01")
            self.assertFalse((root/"job").exists())

if __name__=="__main__": unittest.main()
