"""Evaluate Silver model predictions on the capture validation split."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset import validate, read_float_wav
from export_cpp import generate
from neural_engine import predict_aligned
from conditioned import ConditionedPredictor
from conditioned import load as load_single
from dual_conditioned import load as load_dual
from fidelity import compare

def params(rows):
    return {p["index"]:(p.get("id",""),p["normalized"]) for p in rows}

def evaluate(folder,report,kind=None):
    folder=Path(folder)
    generate(report,kind) # validate model shape, rate, and conditioning contract
    mode=report["parameter_mode"]
    cases=[]
    if mode=="fixed_snapshot":
        data=validate(folder)
        manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if params(manifest["parameters"])!=params(report["parameters"]):
            raise ValueError("Reference controls differ from training report")
        # A different capture with identical settings may be useful, but is not
        # automatically an independent test set.
        trained=report.get("dataset",{}).get("clips",[])
        known={c["input_sha256"] for c in trained if c["split"]=="train"}
        if any(c["input_sha256"] in known for c in data["clips"] if c["split"]=="validation"):
            raise ValueError("Validation stimulus appeared in recorded training split")
        choice=kind or report["best_on_validation"]
        model=next(m for m in report["models"] if m["kind"]==choice)
        for c in manifest["clips"]:
            if c["split"]!="validation": continue
            _,x=read_float_wav(folder/c["input"]); _,y=read_float_wav(folder/c["output"])
            cases.append(({"clip_id":c["id"]},None,x,y,manifest["warmup_frames"]))
        layout=(manifest["input_channels"],manifest["output_channels"])
    elif mode in ("single_control","dual_control"):
        manifest,layout,reference,_,held=(load_single if mode=="single_control" else load_dual)(folder)
        if params(report["fixed_parameters"])!=reference:
            raise ValueError("Fixed controls differ from training report")
        if mode=="single_control":
            if any(report[k]!=manifest[k] for k in ("parameter_index","parameter_id")):
                raise ValueError("Conditioning identity mismatch")
        elif report["controls"]!=manifest["controls"]:
            raise ValueError("Conditioning identities or order differ")
        model=report["model"]; choice=model["kind"]
        interpolation=report["interpolation_positions"]
        for pos,clips in held.items():
            positions=list(pos) if isinstance(pos,tuple) else pos
            for ordinal,(_,x,y,warm) in enumerate(clips):
                cases.append(({"validation_ordinal":ordinal,"positions":positions,
                               "position_split":"interpolation" if positions in interpolation else "seen_position"},
                              pos,x,y,warm))
    else: raise ValueError("Unsupported parameter mode")
    for key in ("plugin_identifier","plugin_version","sample_rate"):
        if manifest.get(key)!=report.get(key):
            raise ValueError("Reference provenance mismatch: "+key)
    if layout!=(report["input_channels"],report["output_channels"]):
        raise ValueError("Reference layout mismatch")
    sr=report["sample_rate"]
    results=[]; error_energy=reference_energy=0.; samples=0
    for metadata,pos,x,y,warm in cases:
        if pos is None: pred=predict_aligned(model,x)
        else:
            rt=ConditionedPredictor(model)
            pred=np.concatenate([rt.process(x[i:i+4096],pos) for i in range(0,len(x),4096)])
        a=y[warm:].astype(np.float64); b=pred[warm:]
        metrics=compare(a,b,sr)
        error_energy+=float(np.sum((a-b)**2)); reference_energy+=float(np.sum(a*a)); samples+=a.size
        results.append({**metadata,"metrics":metrics})
    if not samples: raise ValueError("No validation audio")
    return {"schema_version":1,"plugin_identifier":report["plugin_identifier"],
            "sample_rate":sr,"model_kind":choice,"parameter_mode":mode,"model_latency_samples":model.get("latency_samples",0),
            "rmse":float(np.sqrt(error_energy/samples)),
            "esr":error_energy/reference_energy if reference_energy>1e-20 else None,
            "validation_cases":results,
            "warning":"Python model versus captured reference, not compiled VST3. Reuses validation split; not an independent test or perceptual fidelity rating. Conditioned reports do not record training hashes."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--kind",choices=("fir","delayed_fir","hybrid_fir_iir","nonlinear_residual","mlp","temporal_mlp","conditioned_temporal_mlp"))
    a=p.parse_args()
    r=json.loads(a.report.read_text(encoding="utf-8"))
    a.output.write_text(json.dumps(evaluate(a.folder,r,a.kind),indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
