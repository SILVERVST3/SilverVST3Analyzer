"""Fixed-position conditioning; no audio-rate control automation in this version."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset import validate, read_float_wav
from temporal import TemporalFeatures, DEFAULT_LAGS, DEFAULT_TIMES_MS
from neural_engine import mlp_train, predict

def augment(features, position):
    p=np.atleast_1d(np.asarray(position,dtype=np.float32))
    if p.ndim!=1 or len(p) not in (1,2) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Expected one or two normalized positions in [0,1]")
    return np.column_stack((features,np.broadcast_to(2*p-1,(len(features),len(p)))))

class ConditionedPredictor:
    def __init__(self,model):
        if model["kind"]!="conditioned_temporal_mlp":
            raise ValueError("Unsupported model")
        self.network=model["network"]
        self.control_count=model.get("control_count",1)
        self.features=TemporalFeatures(model["sample_rate"],model["input_channels"],model["lags"],model["times_ms"])
    def reset(self):
        self.features.reset()
    def process(self,x,position):
        if np.atleast_1d(position).shape!=(self.control_count,):
            raise ValueError("Control count mismatch")
        # Validate before advancing state.
        augment(np.empty((0,0)),position)
        f=self.features.process(x)
        enriched=augment(f,position)
        if not len(f):
            return np.empty((0,len(self.network["b2"])))
        return predict(self.network,enriched)

def train(clips,sr,hidden=48,steps=1200,seed=42,max_per_clip=8192):
    if not clips or max_per_clip<1: raise ValueError("Missing training clips")
    rng=np.random.default_rng(seed)
    enriched=[]
    control_count=len(np.atleast_1d(clips[0][0]))
    for position,x,y,warm in clips:
        if np.atleast_1d(position).shape!=(control_count,): raise ValueError("Control count mismatch")
        if len(x)!=len(y) or not 0<=warm<len(x): raise ValueError("Invalid training clip")
        f=TemporalFeatures(sr,x.shape[1]).process(x)
        idx=rng.choice(np.arange(warm,len(x)),min(max_per_clip,len(x)-warm),replace=False)
        enriched.append((augment(f[idx],position),y[idx],0))
    network=mlp_train(enriched,hidden=hidden,steps=steps,seed=seed)
    return {"kind":"conditioned_temporal_mlp","sample_rate":sr,"input_channels":clips[0][1].shape[1],
            "lags":list(DEFAULT_LAGS),"times_ms":list(DEFAULT_TIMES_MS),"conditioning":"2*position-1","control_count":control_count,
            "network":network}

def score(model,clips):
    err=ref=0.; n=0
    for position,x,y,warm in clips:
        runtime=ConditionedPredictor(model)
        pred=np.concatenate([runtime.process(x[i:i+4096],position) for i in range(0,len(x),4096)])[warm:]
        target=y[warm:].astype(np.float64)
        if pred.shape!=target.shape: raise ValueError("Prediction layout mismatch")
        err+=float(np.sum((pred-target)**2)); ref+=float(np.sum(target**2)); n+=target.size
    if not n: raise ValueError("Missing evaluation frames")
    return {"rmse":float(np.sqrt(err/n)),"esr":err/ref if ref>1e-20 else None}

def load(folder):
    folder=Path(folder)
    root=json.loads((folder/"conditioned.json").read_text(encoding="utf-8"))
    if root.get("schema_version")!=1 or root.get("status")!="complete":
        raise ValueError("Incomplete conditioned capture")
    snapshots=root["snapshots"]
    if len(snapshots)!=5: raise ValueError("Expected five snapshots")
    reference=None; reference_hashes=None; layout=None; train_clips=[]; held={}
    for k,s in enumerate(snapshots):
        pos=k/4
        if s["position"]!=pos or s["folder"]!=f"position-{k}" or s["split"]!=("train" if k%2==0 else "interpolation"):
            raise ValueError("Unexpected position or split")
        path=folder/s["folder"]
        report=validate(path)
        m=json.loads((path/"manifest.json").read_text(encoding="utf-8"))
        for key in ("plugin_identifier","plugin_version","sample_rate"):
            if m[key]!=root[key]: raise ValueError("Snapshot provenance mismatch")
        dims=(m["input_channels"],m["output_channels"])
        if layout is None: layout=dims
        if dims!=layout: raise ValueError("Snapshot layout mismatch")
        params={p["index"]:(p["id"],p["normalized"]) for p in m["parameters"]}
        selected=root["parameter_index"]
        if params.pop(selected,None)!=(root["parameter_id"],pos):
            raise ValueError("Conditioning control readback mismatch")
        if reference is None: reference=params
        if params!=reference: raise ValueError("Other parameter positions differ")
        hashes=[(c["id"],c["split"],c["input_sha256"]) for c in report["clips"]]
        if reference_hashes is None: reference_hashes=hashes
        if hashes!=reference_hashes: raise ValueError("Stimulus or split differs between snapshots")
        held[pos]=[]
        for c in m["clips"]:
            if k%2 and c["split"]=="train": continue
            _,x=read_float_wav(path/c["input"]); _,y=read_float_wav(path/c["output"])
            entry=(pos,x,y,m["warmup_frames"])
            if c["split"]=="train": train_clips.append(entry)
            else: held[pos].append(entry)
    return root,layout,reference,train_clips,held

def train_dataset(folder,hidden=48,steps=1200):
    root,layout,reference,clips,held=load(folder)
    model=train(clips,root["sample_rate"],hidden,steps)
    scores=[{"position":p,"split":"interpolation" if p in (.25,.75) else "seen_position",
             **score(model,c)} for p,c in held.items()]
    return {"schema_version":1,"plugin_identifier":root["plugin_identifier"],"plugin_version":root["plugin_version"],
            "sample_rate":root["sample_rate"],"input_channels":layout[0],"output_channels":layout[1],
            "alignment":"reported_latency_removed","parameter_mode":"single_control",
            "parameter_index":root["parameter_index"],"parameter_id":root["parameter_id"],
            "fixed_parameters":[{"index":i,"id":v[0],"normalized":v[1]} for i,v in sorted(reference.items())],
            "training_positions":[0,.5,1],"interpolation_positions":[.25,.75],
            "training_config":{"hidden":hidden,"steps":steps,"seed":42,"max_frames_per_clip":8192},
            "model":model,"validation_by_position":scores,
            "warning":"Short synthetic dataset. Static control positions only; no automation validation, independent final test, or proven fidelity."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--hidden",type=int,default=48)
    p.add_argument("--steps",type=int,default=1200)
    a=p.parse_args()
    a.output.write_text(json.dumps(train_dataset(a.folder,a.hidden,a.steps),indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
