"""Single-process modeling pipeline for the Analyzer GUI and command line."""
import argparse
import json
import re
import traceback
from pathlib import Path

def atomic_json(path, data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)

def run(dataset,output,name,code):
    dataset=Path(dataset).resolve()
    output=Path(output).resolve()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,47}",name) or name.endswith(" "):
        raise ValueError("Invalid original product name")
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]{3}",code):
        raise ValueError("Invalid four-character plugin code")
    output.mkdir(parents=True,exist_ok=False)
    status={"schema_version":1,"status":"running","stage":"initializing","product_name":name,"plugin_code":code}
    def update(stage, state="running", error=None):
        status.update(stage=stage,status=state)
        if error is not None: status["error"]=error
        atomic_json(output/"status.json",status)
        with (output/"pipeline.log").open("a",encoding="utf-8") as log:
            log.write(f"{state}: {stage}"+(f": {error}" if error else "")+"\n")
    update("initializing")
    try:
        # Import inside the logged region so dependency failures are visible to the GUI.
        from neural_engine import train_dataset as train_fixed
        from conditioned import train_dataset as train_single
        from dual_conditioned import train_dataset as train_dual
        from fidelity_dataset import evaluate
        from generate_vst3 import create_project
        markers=[(file,mode,trainer) for file,mode,trainer in (
            ("manifest.json","fixed_snapshot",train_fixed),
            ("conditioned.json","single_control",train_single),
            ("dual.json","dual_control",train_dual)) if (dataset/file).is_file()]
        if len(markers)!=1: raise ValueError("Choose exactly one completed Silver dataset folder")
        _,mode,trainer=markers[0]
        status["parameter_mode"]=mode
        update("training")
        report=trainer(dataset)
        atomic_json(output/"models.json",report)
        update("fidelity")
        fidelity=evaluate(dataset,report)
        atomic_json(output/"fidelity.json",fidelity)
        status["validation_rmse"]=fidelity["rmse"]
        status["validation_esr"]=fidelity["esr"]
        status["model_latency_samples"]=fidelity.get("model_latency_samples",0)
        status["model_kind"]=fidelity.get("model_kind","unknown")
        update("generating")
        create_project(report,output/"Plugin",name,code)
        status["project"]="Plugin"
        status["warning"]="Generated source only. Validation metrics are not a fidelity guarantee or compiled-plugin test."
        update("complete","complete")
        return status
    except Exception as exc:
        update(status["stage"],"failed",str(exc))
        with (output/"pipeline.log").open("a",encoding="utf-8") as log:
            log.write(traceback.format_exc())
        raise

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--code",required=True)
    a=p.parse_args()
    run(a.dataset,a.output,a.name,a.code)

if __name__=="__main__": main()
