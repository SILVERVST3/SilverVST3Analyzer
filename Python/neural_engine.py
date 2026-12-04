"""CPU baseline models for fixed-snapshot Silver datasets, using NumPy only."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset import validate, read_float_wav
from temporal import TemporalFeatures, transform, DEFAULT_LAGS, DEFAULT_TIMES_MS

def features(x, taps):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or taps<1:
        raise ValueError("Expected frames by channels and positive tap count")
    padded=np.pad(x,((taps-1,0),(0,0)))
    w=np.lib.stride_tricks.sliding_window_view(padded,taps,axis=0)
    return w[:,:,::-1] # frame, input channel, causal lag

def fir_train(clips,taps=64,ridge=1e-6,max_rows=65536):
    if not 1<=taps<=256 or ridge<=0 or max_rows<1 or not clips:
        raise ValueError("Invalid FIR settings")
    xs,ys=[],[]
    for x,y,warm in clips:
        idx=np.linspace(warm,len(x)-1,min(max_rows//len(clips),len(x)-warm),dtype=int)
        f=features(x,taps)[idx].reshape(len(idx),-1)
        xs.append(f); ys.append(y[idx])
    x=np.concatenate(xs); y=np.concatenate(ys).astype(np.float64)
    if not len(x): raise ValueError("No training rows")
    # Include unregularized DC term.
    xm=x.mean(0); ym=y.mean(0); xc=x-xm; yc=y-ym
    gram=xc.T@xc/len(x)
    weights=np.linalg.solve(gram+ridge*np.eye(gram.shape[0]),xc.T@yc/len(x))
    bias=ym-xm@weights
    return {"kind":"fir","taps":taps,"weights":weights.tolist(),"bias":bias.tolist()}

def mlp_train(clips,hidden=32,steps=800,batch=512,seed=42,lr=.003):
    if not clips or hidden<1 or steps<1 or batch<1 or lr<=0: raise ValueError("Invalid MLP settings")
    x=np.concatenate([a[w:] for a,b,w in clips]).astype(np.float64)
    y=np.concatenate([b[w:] for a,b,w in clips]).astype(np.float64)
    if not len(x): raise ValueError("No training samples")
    rng=np.random.default_rng(seed)
    scale=max(float(np.sqrt(np.mean(x*x))),1e-6)
    yscale=max(float(np.sqrt(np.mean(y*y))),1e-6)
    x=x/scale; y=y/yscale
    p=[rng.normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],hidden)),np.zeros(hidden),
       rng.normal(0,.1/np.sqrt(hidden),(hidden,y.shape[1])),np.zeros(y.shape[1])]
    m=[np.zeros_like(a) for a in p]; v=[np.zeros_like(a) for a in p]
    for step in range(1,steps+1):
        idx=rng.integers(0,len(x),batch)
        xb=x[idx]; target=y[idx]
        h=np.tanh(xb@p[0]+p[1]); pred=h@p[2]+p[3]
        dy=2*(pred-target)/target.size
        dh=(dy@p[2].T)*(1-h*h)
        grads=[xb.T@dh,dh.sum(0),h.T@dy,dy.sum(0)]
        for i,g in enumerate(grads):
            m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
            p[i]-=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
    if not all(np.isfinite(a).all() for a in p): raise ValueError("Nonfinite trained weights")
    return {"kind":"mlp","activation":"tanh","input_scale":scale,"output_scale":yscale,
            "w1":p[0].tolist(),"b1":p[1].tolist(),"w2":p[2].tolist(),"b2":p[3].tolist()}

def temporal_train(clips,sample_rate,hidden=32,steps=800,batch=512,seed=42):
    enriched=[(transform(x,sample_rate),y,warm) for x,y,warm in clips]
    network=mlp_train(enriched,hidden=hidden,steps=steps,batch=batch,seed=seed)
    return {"kind":"temporal_mlp","sample_rate":sample_rate,
            "input_channels":clips[0][0].shape[1],"lags":list(DEFAULT_LAGS),
            "times_ms":list(DEFAULT_TIMES_MS),"network":network}

class TemporalPredictor:
    """Retains input history across blocks; reset only at a clip/stream boundary."""
    def __init__(self,model):
        if model["kind"]!="temporal_mlp":
            raise ValueError("Expected temporal MLP")
        self.network=model["network"]
        self.features=TemporalFeatures(model["sample_rate"],model["input_channels"],
                                       model["lags"],model["times_ms"])
    def reset(self):
        self.features.reset()
    def process(self,x):
        f=self.features.process(x)
        if not len(f):
            return np.empty((0,len(self.network["b2"])),dtype=np.float64)
        return predict(self.network,f)

def predict(model,x):
    x=np.asarray(x,dtype=np.float64)
    out=[]
    if model["kind"]=="fir":
        taps=model["taps"]; f=features(x,taps)
        weights=np.asarray(model["weights"]); bias=np.asarray(model["bias"])
        for i in range(0,len(x),4096):
            block=f[i:i+4096]
            out.append(block.reshape(len(block),-1)@weights+bias)
    elif model["kind"]=="mlp":
        w1,b1,w2,b2=[np.asarray(model[k]) for k in ("w1","b1","w2","b2")]
        for i in range(0,len(x),4096):
            out.append((np.tanh(x[i:i+4096]/model["input_scale"]@w1+b1)@w2+b2)*model["output_scale"])
    elif model["kind"]=="temporal_mlp":
        runtime=TemporalPredictor(model)
        for i in range(0,len(x),4096):
            out.append(runtime.process(x[i:i+4096]))
    else: raise ValueError("Unknown model kind")
    y=np.concatenate(out)
    if not np.isfinite(y).all(): raise ValueError("Nonfinite prediction")
    return y

def evaluate(model,clips):
    total_error=total_ref=0.; count=0; details=[]
    for i,x,y,warm in clips:
        target=y[warm:].astype(np.float64)
        pred=predict(model,x)[warm:]
        if pred.shape!=target.shape: raise ValueError("Prediction shape mismatch")
        err=float(np.sum((pred-target)**2)); ref=float(np.sum(target**2))
        total_error+=err; total_ref+=ref; count+=target.size
        details.append({"clip_id":i,"rmse":float(np.sqrt(err/target.size)),
                        "esr":err/ref if ref>1e-20 else None})
    if not count: raise ValueError("No evaluation frames")
    return {"rmse":float(np.sqrt(total_error/count)),"esr":total_error/total_ref if total_ref>1e-20 else None,"clips":details}

def train_dataset(folder,taps=64,hidden=32,steps=800,include_temporal=True):
    folder=Path(folder)
    validation=validate(folder)
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    train=[]; held=[]
    for c in manifest["clips"]:
        _,x=read_float_wav(folder/c["input"]); _,y=read_float_wav(folder/c["output"])
        warm=manifest["warmup_frames"]
        if c["split"]=="train": train.append((x,y,warm))
        else: held.append((c["id"],x,y,warm))
    models=[fir_train(train,taps=taps),mlp_train(train,hidden=hidden,steps=steps)]
    if include_temporal:
        models.append(temporal_train(train,manifest["sample_rate"],hidden=hidden,steps=steps))
    for model in models: model["validation"]=evaluate(model,held)
    # Validation ranks the candidates; it is not an independent final test.
    best=min(models,key=lambda m:m["validation"]["rmse"])["kind"]
    return {"schema_version":1,"plugin_identifier":manifest["plugin_identifier"],
            "plugin_version":manifest.get("plugin_version"),"sample_rate":manifest["sample_rate"],
            "input_channels":manifest["input_channels"],"output_channels":manifest["output_channels"],
            "alignment":manifest["alignment"],"parameter_mode":"fixed_snapshot","parameters":manifest["parameters"],
            "training_config":{"fir_taps":taps,"mlp_hidden":hidden,"mlp_steps":steps,"temporal_enabled":include_temporal,"seed":42},
            "dataset":validation,"models":models,"best_on_validation":best,
            "warning":"Prototype fixed-setting models; no independent test set, dynamic controls or verified physical alignment. Temporal MLP uses fixed causal lag and RMS features; it is not a general recurrent network."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--taps",type=int,default=64)
    p.add_argument("--hidden",type=int,default=32)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--no-temporal",action="store_true")
    a=p.parse_args()
    report=train_dataset(a.folder,a.taps,a.hidden,a.steps,not a.no_temporal)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
