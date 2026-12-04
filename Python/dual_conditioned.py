"""Two-control conditioned model, with held-out interior configurations."""
import argparse
import itertools
import json
from pathlib import Path
from dataset import validate, read_float_wav
from conditioned import train, score

TRAIN_GRID=list(itertools.product((0.,.5,1.),repeat=2))
HELD_GRID=list(itertools.product((.25,.75),repeat=2))
GRID=TRAIN_GRID+HELD_GRID

def load(folder):
    folder=Path(folder)
    root=json.loads((folder/"dual.json").read_text(encoding="utf-8"))
    if root.get("schema_version")!=1 or root.get("status")!="complete":
        raise ValueError("Incomplete or unsupported dual capture")
    controls=root["controls"]
    if len(controls)!=2 or len({p["index"] for p in controls})!=2 or len({p["id"] for p in controls})!=2 or any(not p["id"] for p in controls):
        raise ValueError("Invalid control identity")
    snapshots=root["snapshots"]
    if len(snapshots)!=len(GRID): raise ValueError("Incomplete grid")
    reference=hashes=layout=None
    training=[]; held={}
    for k,(s,positions) in enumerate(zip(snapshots,GRID)):
        if tuple(s["positions"])!=positions or s["folder"]!=f"position-{k}" or s["split"]!=("train" if k<9 else "interpolation"):
            raise ValueError("Unexpected grid or split")
        path=folder/s["folder"]
        report=validate(path)
        m=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        if any(m[key]!=root[key] for key in ("plugin_identifier","plugin_version","sample_rate")):
            raise ValueError("Snapshot provenance mismatch")
        dims=(m["input_channels"],m["output_channels"])
        if layout is None: layout=dims
        if dims!=layout: raise ValueError("Layout mismatch")
        params={p["index"]:(p["id"],p["normalized"]) for p in m["parameters"]}
        for control,pos in zip(controls,positions):
            if params.pop(control["index"],None)!=(control["id"],pos):
                raise ValueError("Control readback mismatch")
        if reference is None: reference=params
        if params!=reference: raise ValueError("Other controls differ")
        digests=[(c["id"],c["split"],c["input_sha256"]) for c in report["clips"]]
        if hashes is None: hashes=digests
        if digests!=hashes: raise ValueError("Stimulus or split mismatch")
        held[positions]=[]
        for c in m["clips"]:
            if k>=9 and c["split"]=="train": continue
            _,x=read_float_wav(path/c["input"])
            _,y=read_float_wav(path/c["output"])
            entry=(positions,x,y,m["warmup_frames"])
            if c["split"]=="train": training.append(entry)
            else: held[positions].append(entry)
    return root,layout,reference,training,held

def train_dataset(folder,hidden=64,steps=2000):
    root,layout,reference,clips,held=load(folder)
    model=train(clips,root["sample_rate"],hidden,steps,max_per_clip=4096)
    return {"schema_version":1,"plugin_identifier":root["plugin_identifier"],"plugin_version":root["plugin_version"],
            "sample_rate":root["sample_rate"],"input_channels":layout[0],"output_channels":layout[1],
            "alignment":"reported_latency_removed","parameter_mode":"dual_control","controls":root["controls"],
            "fixed_parameters":[{"index":i,"id":v[0],"normalized":v[1]} for i,v in sorted(reference.items())],
            "training_positions":TRAIN_GRID,"interpolation_positions":HELD_GRID,
            "training_config":{"hidden":hidden,"steps":steps,"seed":42,"max_frames_per_clip":4096},
            "model":model,"validation_by_position":[{"positions":p,"split":"interpolation" if p in HELD_GRID else "seen_position",**score(model,c)} for p,c in held.items()],
            "warning":"Static two-control snapshots only; interpolation scores are not a guarantee of accuracy outside the sampled conditions. No dynamic automation or independent final test."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--steps",type=int,default=2000)
    a=p.parse_args()
    a.output.write_text(json.dumps(train_dataset(a.folder,a.hidden,a.steps),indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
