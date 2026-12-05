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

def bass_lowpass(x,sample_rate,cutoff=120.):
    """Causal, unity-DC one-pole analysis filter, FFT convolution in float64.
    Only used for fitting, never inserted into the exported audio path."""
    a=np.exp(-2*np.pi*cutoff/sample_rate)
    x=np.asarray(x,dtype=np.float64)
    n=len(x)
    size=1<<(2*n-1).bit_length()
    kernel=(1-a)*a**np.arange(n)
    return np.fft.irfft(np.fft.rfft(x,size,axis=0)*np.fft.rfft(kernel,size)[:,None],size,axis=0)[:n]

def delayed_fir_train(clips,taps=256,latency=8,ridge=1e-6,max_rows=65536,
                      bass_weight=0.,sample_rate=48000):
    """Fit y[t] using x[t+latency-lag]. At runtime the FIR is causal;
    its output at t+latency represents y[t]. Bounded batch normal equations."""
    if not 1<=taps<=256 or type(latency) is not int or not 0<=latency<=16 or latency>=taps or ridge<=0 or not clips or max_rows<len(clips):
        raise ValueError("Invalid adaptive FIR settings")
    if not np.isfinite(bass_weight) or not 0<=bass_weight<=256 or sample_rate not in (44100,48000,96000):
        raise ValueError("Invalid bass weighting")
    ni=clips[0][0].shape[1]; no=clips[0][1].shape[1]
    dim=ni*taps
    gram=np.zeros((dim,dim)); cross=np.zeros((dim,no))
    sx=np.zeros(dim); sy=np.zeros(no); count=0
    for x,y,warm in clips:
        if x.shape!=(len(y),ni) or y.shape[1]!=no or not 0<=warm<len(x)-latency:
            raise ValueError("Invalid adaptive FIR clip")
        idx=np.linspace(warm,len(x)-1-latency,min(max_rows//len(clips),len(x)-latency-warm),dtype=int)
        f=features(x,taps)
        for start in range(0,len(idx),2048):
            rows=idx[start:start+2048]
            a=f[rows+latency].reshape(len(rows),dim)
            b=y[rows].astype(np.float64)
            gram+=a.T@a; cross+=a.T@b
            sx+=a.sum(0); sy+=b.sum(0); count+=len(rows)
    xm=sx/count; ym=sy/count
    g=gram/count-np.outer(xm,xm)
    c=cross/count-np.outer(xm,ym)
    if bass_weight:
        # The linear filter commutes with the FIR; remove its DC offset
        # using the full-band means. Warm-up eliminates startup transients.
        low_g=np.zeros_like(g); low_c=np.zeros_like(c); low_n=0
        for x,y,warm in clips:
            start=max(warm,taps+int(.1*sample_rate))
            if start>=len(x)-latency: continue
            idx=np.linspace(start,len(x)-1-latency,min(max_rows//len(clips),len(x)-latency-start),dtype=int)
            fx=features(bass_lowpass(x,sample_rate),taps)
            fy=bass_lowpass(y,sample_rate)
            for offset in range(0,len(idx),2048):
                rows=idx[offset:offset+2048]
                aa=fx[rows+latency].reshape(len(rows),dim)-xm
                bb=fy[rows]-ym
                low_g+=aa.T@aa; low_c+=aa.T@bb; low_n+=len(rows)
        if low_n:
            g+=bass_weight*low_g/low_n
            c+=bass_weight*low_c/low_n
    w=np.linalg.solve(g+ridge*np.eye(dim),c)
    bias=ym-xm@w
    if not np.isfinite(w).all() or not np.isfinite(bias).all(): raise ValueError("Invalid FIR fit")
    return {"kind":"delayed_fir","taps":taps,"latency_samples":latency,"weights":w.tolist(),"bias":bias.tolist()}

def hybrid_fir_train(clips,taps,latency,sample_rate,cutoffs=(20.,40.,80.,160.,320.),ridge=1e-6,max_rows=65536):
    """Fit FIR and parallel stable first-order lowpass states jointly.
    Cutoffs are fixed, only the linear mixing weights are learned."""
    if (not clips or type(taps) is not int or not 1<=taps<=256 or
        type(latency) is not int or not 0<=latency<=min(taps-1,16) or
        sample_rate not in (44100,48000,96000) or not 1<=len(cutoffs)<=8 or
        list(cutoffs)!=sorted(set(cutoffs)) or any(not np.isfinite(f) or not 10<=f<=2000 for f in cutoffs) or
        not np.isfinite(ridge) or ridge<=0 or max_rows<len(clips)):
        raise ValueError("Invalid hybrid FIR/IIR settings")
    ni=clips[0][0].shape[1]; no=clips[0][1].shape[1]
    dim=ni*(taps+len(cutoffs))
    gram=np.zeros((dim,dim)); cross=np.zeros((dim,no))
    sx=np.zeros(dim); sy=np.zeros(no); count=0
    for x,y,warm in clips:
        if x.shape!=(len(y),ni) or y.shape[1]!=no or not 0<=warm<len(x)-latency:
            raise ValueError("Invalid hybrid clip")
        idx=np.linspace(warm,len(x)-1-latency,min(max_rows//len(clips),len(x)-latency-warm),dtype=int)
        f=features(x,taps)
        low=np.concatenate([bass_lowpass(x,sample_rate,hz) for hz in cutoffs],axis=1)
        for offset in range(0,len(idx),2048):
            rows=idx[offset:offset+2048]; at=rows+latency
            a=np.column_stack([f[at].reshape(len(rows),ni*taps),low[at]])
            b=y[rows].astype(np.float64)
            gram+=a.T@a; cross+=a.T@b
            sx+=a.sum(0); sy+=b.sum(0); count+=len(rows)
    xm=sx/count; ym=sy/count
    weights=np.linalg.solve(gram/count-np.outer(xm,xm)+ridge*np.eye(dim),cross/count-np.outer(xm,ym))
    bias=ym-xm@weights
    if not np.isfinite(weights).all() or not np.isfinite(bias).all():
        raise ValueError("Nonfinite hybrid fit")
    return {"kind":"hybrid_fir_iir","sample_rate":sample_rate,"taps":taps,"latency_samples":latency,
            "cutoffs_hz":list(cutoffs),"weights":weights[:ni*taps].tolist(),
            "iir_weights":weights[ni*taps:].tolist(),"bias":bias.tolist()}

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

RESIDUAL_LAGS=(0,1,2,4,8,16,32)

def residual_features(x,linear,lags):
    """Bounded causal even/odd features. Lag-major input pairs, then output pairs.
    No lookahead: the base model supplies its own declared alignment delay."""
    x=np.clip(np.asarray(x,dtype=np.float64),-1.,1.)
    linear=np.clip(np.asarray(linear,dtype=np.float64)*.25,-1.,1.)
    padded=np.pad(x,((max(lags),0),(0,0)))
    parts=[]
    for lag in lags:
        z=padded[max(lags)-lag:max(lags)-lag+len(x)]
        parts.extend((z*z,z*z*z))
    parts.extend((linear*linear,linear*linear*linear))
    return np.concatenate(parts,axis=1)

def residual_train(clips,base,method="polynomial",hidden=32,steps=1200,seed=42):
    """Fit a bounded nonlinear correction to a frozen linear model.
    Training and prediction use identical causal feature timing."""
    if not clips or base["kind"] not in ("fir","delayed_fir","hybrid_fir_iir") or method not in ("polynomial","mlp"):
        raise ValueError("Invalid residual training configuration")
    delay=base.get("latency_samples",0); lags=list(RESIDUAL_LAGS)
    enriched=[]; peak=0.
    for x,y,warm in clips:
        if not 0<=warm<len(x) or len(x)!=len(y):
            raise ValueError("Invalid residual training clip")
        xp=np.pad(x,((0,delay),(0,0)))
        linear=predict(base,xp)
        f=residual_features(xp,linear,lags)[delay:delay+len(x)]
        target=y.astype(np.float64)-linear[delay:delay+len(x)]
        peak=max(peak,float(np.max(np.abs(target[warm:]))))
        enriched.append((f,target,warm))
    bound=min(4.,max(1e-6,1.25*peak))
    if method=="polynomial":
        rows=[]; targets=[]
        for a,b,warm in enriched:
            idx=np.linspace(warm,len(a)-1,min(65536//len(enriched),len(a)-warm),dtype=int)
            rows.append(a[idx]); targets.append(b[idx])
        a=np.concatenate(rows); b=np.concatenate(targets)
        # No intercept: a zero feature vector has zero correction.
        weights=np.linalg.solve(a.T@a/len(a)+1e-7*np.eye(a.shape[1]),a.T@b/len(a))
        network={"kind":"polynomial","weights":weights.tolist()}
    else:
        network=mlp_train(enriched,hidden=hidden,steps=steps,seed=seed,lr=.002)
    return {"kind":"nonlinear_residual","base":{k:v for k,v in base.items() if k!="validation"},
            "latency_samples":delay,"lags":lags,"residual_limit":bound,"network":network}

def accept_residual_candidate(baseline,candidate):
    """Require >=2% global RMSE improvement, no per-clip regression,
    and no more than 2% relative low-band ESR increase if measurable."""
    if not baseline["rmse"]>0 or candidate["rmse"]>baseline["rmse"]*.98:
        return False
    old={c["clip_id"]:c["rmse"] for c in baseline["clips"]}
    new={c["clip_id"]:c["rmse"] for c in candidate["clips"]}
    if old.keys()!=new.keys() or any(new[k]>old[k] for k in old):
        return False
    a,b=baseline.get("bass_esr"),candidate.get("bass_esr")
    return a is None or (b is not None and b<=a*1.02)

def predict(model,x):
    x=np.asarray(x,dtype=np.float64)
    out=[]
    if model["kind"] in ("fir","delayed_fir","hybrid_fir_iir"):
        taps=model["taps"]; f=features(x,taps)
        weights=np.asarray(model["weights"]); bias=np.asarray(model["bias"])
        low=None
        if model["kind"]=="hybrid_fir_iir":
            low=np.concatenate([bass_lowpass(x,model["sample_rate"],hz) for hz in model["cutoffs_hz"]],axis=1)
            iw=np.asarray(model["iir_weights"])
        for i in range(0,len(x),4096):
            block=f[i:i+4096]
            pred=block.reshape(len(block),-1)@weights+bias
            if low is not None: pred+=low[i:i+len(block)]@iw
            out.append(pred)
    elif model["kind"]=="nonlinear_residual":
        linear=predict(model["base"],x)
        f=residual_features(x,linear,model["lags"])
        net=model["network"]
        if net["kind"]=="polynomial":
            correction=f@np.asarray(net["weights"])
        else:
            # Subtract the learned zero-feature offset, avoiding extra DC.
            correction=predict(net,f)-predict(net,np.zeros((1,f.shape[1])))
        out.append(linear+np.clip(correction,-model["residual_limit"],model["residual_limit"]))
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

def predict_aligned(model,x):
    """Remove only the model's explicitly declared latency for offline scoring.
    Flush with zero input as in the reference capture. Runtime predict is causal."""
    delay=model.get("latency_samples",0)
    if type(delay) is not int or not 0<=delay<=16 or (delay and model["kind"] not in ("delayed_fir","hybrid_fir_iir","nonlinear_residual")):
        raise ValueError("Invalid model latency")
    if delay:
        return predict(model,np.pad(x,((0,delay),(0,0))))[delay:delay+len(x)]
    return predict(model,x)

def evaluate(model,clips):
    total_error=total_ref=0.; count=0; details=[]
    for i,x,y,warm in clips:
        target=y[warm:].astype(np.float64)
        pred=predict_aligned(model,x)[warm:]
        if pred.shape!=target.shape: raise ValueError("Prediction shape mismatch")
        err=float(np.sum((pred-target)**2)); ref=float(np.sum(target**2))
        total_error+=err; total_ref+=ref; count+=target.size
        details.append({"clip_id":i,"rmse":float(np.sqrt(err/target.size)),
                        "esr":err/ref if ref>1e-20 else None})
    if not count: raise ValueError("No evaluation frames")
    return {"rmse":float(np.sqrt(total_error/count)),"esr":total_error/total_ref if total_ref>1e-20 else None,"clips":details}

def bass_validation(model,clips,sample_rate):
    """Windowed residual/reference energy in 20-160 Hz, across held clips.
    Returns None for insufficient low-band excitation."""
    error=reference=total=0.
    for _,x,y,warm in clips:
        a=y[warm:].astype(np.float64)
        b=predict_aligned(model,x)[warm:]
        w=np.hanning(len(a))[:,None]
        f=np.fft.rfftfreq(len(a),1/sample_rate)
        mask=(f>=20)&(f<160)
        ref=np.abs(np.fft.rfft(a*w,axis=0))**2
        err=np.abs(np.fft.rfft((b-a)*w,axis=0))**2
        reference+=float(ref[mask].sum())/len(a)
        error+=float(err[mask].sum())/len(a)
        total+=float(ref.sum())/len(a)
    return error/reference if reference>max(total*1e-6,1e-20) else None

def accept_bass_candidate(baseline,candidate):
    old,new=baseline.get("bass_esr"),candidate.get("bass_esr")
    return (old is not None and new is not None and old>0 and new<=.9*old
            and candidate["rmse"]<=baseline["rmse"])

def train_dataset(folder,taps=64,hidden=32,steps=800,include_temporal=True,adaptive=True,bass_refine=True,hybrid=True,nonlinear=True):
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
    trials=[]
    if adaptive:
        # Bounded search; retain baseline on ties. No independent test claim.
        best_adaptive=None
        for nt,d in ((128,0),(256,0),(256,4),(256,8),(256,16)):
            candidate=delayed_fir_train(train,nt,d)
            candidate["validation"]=evaluate(candidate,held)
            trials.append({"taps":nt,"latency_samples":d,**candidate["validation"]})
            if best_adaptive is None or candidate["validation"]["rmse"]<best_adaptive["validation"]["rmse"]:
                best_adaptive=candidate
        models.append(best_adaptive)
    bass_trials=[]
    if adaptive and bass_refine:
        baseline=min(models,key=lambda m:m["validation"]["rmse"])
        if baseline["kind"] in ("fir","delayed_fir"):
            sr=manifest["sample_rate"]
            base_metrics={**baseline["validation"],"bass_esr":bass_validation(baseline,held,sr)}
            bass_trials.append({"weight":0., "taps":baseline["taps"],
                                "latency_samples":baseline.get("latency_samples",0),**base_metrics})
            winner=None
            for weight in (16.,128.):
                candidate=delayed_fir_train(train,best_adaptive["taps"],best_adaptive["latency_samples"],
                                             bass_weight=weight,sample_rate=sr)
                candidate["validation"]=evaluate(candidate,held)
                metrics={**candidate["validation"],"bass_esr":bass_validation(candidate,held,sr)}
                accepted=accept_bass_candidate(base_metrics,metrics)
                bass_trials.append({"weight":weight,"taps":candidate["taps"],
                                    "latency_samples":candidate["latency_samples"],"eligible":accepted,**metrics})
                if accepted and (winner is None or metrics["rmse"]<winner["validation"]["rmse"]):
                    candidate["bass_weight"]=weight
                    winner=candidate
            if winner is not None:
                models=[m for m in models if m["kind"]!="delayed_fir"]+[winner]
    hybrid_trials=[]
    if adaptive and hybrid:
        baseline=min(models,key=lambda m:m["validation"]["rmse"])
        if baseline["kind"] in ("fir","delayed_fir"):
            sr=manifest["sample_rate"]
            metrics={**baseline["validation"],"bass_esr":bass_validation(baseline,held,sr)}
            winner=None
            for cutoffs in ((30.,80.,160.),(20.,40.,80.,160.,320.)):
                candidate=hybrid_fir_train(train,baseline["taps"],baseline.get("latency_samples",0),sr,cutoffs)
                candidate["validation"]=evaluate(candidate,held)
                v={**candidate["validation"],"bass_esr":bass_validation(candidate,held,sr)}
                accepted=accept_bass_candidate(metrics,v)
                hybrid_trials.append({"cutoffs_hz":list(cutoffs),"baseline_kind":baseline["kind"],
                    "baseline_rmse":metrics["rmse"],"baseline_bass_esr":metrics["bass_esr"],
                    "eligible":accepted,**v})
                if accepted and (winner is None or v["rmse"]<winner["validation"]["rmse"]):
                    winner=candidate
            if winner is not None: models.append(winner)
    residual_trials=[]
    if nonlinear:
        baseline=min(models,key=lambda m:m["validation"]["rmse"])
        if baseline["kind"] in ("fir","delayed_fir","hybrid_fir_iir"):
            sr=manifest["sample_rate"]
            baseline_metrics={**baseline["validation"],"bass_esr":bass_validation(baseline,held,sr)}
            winner=None
            for method in ("polynomial","mlp"):
                candidate=residual_train(train,baseline,method,hidden=hidden,steps=max(1200,steps))
                candidate["validation"]=evaluate(candidate,held)
                metrics={**candidate["validation"],"bass_esr":bass_validation(candidate,held,sr)}
                eligible=accept_residual_candidate(baseline_metrics,metrics)
                residual_trials.append({"method":method,"baseline_kind":baseline["kind"],
                    "baseline_rmse":baseline_metrics["rmse"],"baseline_bass_esr":baseline_metrics["bass_esr"],
                    "eligible":eligible,**metrics})
                if eligible and (winner is None or metrics["rmse"]<winner["validation"]["rmse"]):
                    winner=candidate
            if winner is not None: models.append(winner)
    # Validation ranks the candidates; it is not an independent final test.
    best=min(models,key=lambda m:m["validation"]["rmse"])["kind"]
    return {"schema_version":1,"plugin_identifier":manifest["plugin_identifier"],
            "plugin_version":manifest.get("plugin_version"),"sample_rate":manifest["sample_rate"],
            "input_channels":manifest["input_channels"],"output_channels":manifest["output_channels"],
            "alignment":manifest["alignment"],"parameter_mode":"fixed_snapshot","parameters":manifest["parameters"],
            "training_config":{"fir_taps":taps,"mlp_hidden":hidden,"mlp_steps":steps,"temporal_enabled":include_temporal,"seed":42,"adaptive_fir":adaptive,"bass_refine":bass_refine,"hybrid":hybrid,"nonlinear":nonlinear},
            "adaptive_fir_trials":trials,"bass_refinement_trials":bass_trials,"hybrid_trials":hybrid_trials,"residual_trials":residual_trials,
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
    p.add_argument("--no-adaptive",action="store_true")
    p.add_argument("--no-bass-refine",action="store_true")
    p.add_argument("--no-hybrid",action="store_true")
    p.add_argument("--no-nonlinear",action="store_true")
    a=p.parse_args()
    report=train_dataset(a.folder,a.taps,a.hidden,a.steps,not a.no_temporal,not a.no_adaptive,not a.no_bass_refine,not a.no_hybrid,not a.no_nonlinear)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
