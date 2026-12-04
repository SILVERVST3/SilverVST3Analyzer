"""Objective comparison of already aligned audio; no perceptual fidelity percentage."""
import argparse
import json
from pathlib import Path
import numpy as np
from dataset import read_float_wav

FLOOR=1e-15
BANDS=(20,40,80,160,320,640,1280,2560,5120,10240,20000)

def db(x):
    return float(20*np.log10(max(float(x),FLOOR)))

def power_db(x):
    return db(np.sqrt(max(float(x),0.)))

def rms(x):
    return float(np.sqrt(np.mean(x*x)))

def correlation(a,b):
    a=a-a.mean(); b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a,b)/den,-1,1)) if den>1e-20 else None

def spectral(a,b,sr):
    n=min(4096,len(a))
    if n<256: return {"bands":[],"phase_rms_deg":None,"coherent_bins":0}
    hop=n//2
    starts=range(0,len(a)-n+1,hop)
    w=np.hanning(n)
    fa=np.stack([np.fft.rfft(a[i:i+n]*w) for i in starts])
    fb=np.stack([np.fft.rfft(b[i:i+n]*w) for i in starts])
    pa=np.mean(abs(fa)**2,axis=0); pb=np.mean(abs(fb)**2,axis=0)
    cross=np.mean(fb*np.conj(fa),axis=0)
    freqs=np.fft.rfftfreq(n,1/sr)
    total=float(pa.sum())
    bands=[]
    for lo,hi in zip(BANDS,BANDS[1:]):
        mask=(freqs>=lo)&(freqs<hi)
        ref=float(pa[mask].sum()); cand=float(pb[mask].sum())
        if not mask.any() or ref<=max(total*1e-6,1e-24):
            delta=None
        else: delta=power_db(cand)-power_db(ref)
        bands.append({"low_hz":lo,"high_hz":hi,"candidate_minus_reference_db":delta})
    denom=pa*pb
    coherent=np.divide(abs(cross)**2,denom,out=np.zeros_like(pa),where=denom>1e-40)
    mask=(freqs>=20)&(freqs<=20000)&(pa>max(float(pa.max())*1e-6,1e-24))&(pb>1e-24)&(coherent>=.8)
    phase=float(np.sqrt(np.average(np.angle(cross[mask])**2,weights=pa[mask]))*180/np.pi) if mask.any() and len(fa)>1 else None
    return {"bands":bands,"phase_rms_deg":phase,"coherent_bins":int(mask.sum()) if phase is not None else 0,
            "fft_size":n,"windows":len(fa)}

def envelope(a,b,sr):
    n=max(1,round(sr*.02)); count=len(a)//n
    if not count: return {"window_ms":20,"active_windows":0,"rmse_db":None,"max_error_db":None}
    ra=np.sqrt(np.mean(a[:count*n].reshape(count,n)**2,axis=1))
    rb=np.sqrt(np.mean(b[:count*n].reshape(count,n)**2,axis=1))
    mask=ra>max(float(ra.max())*1e-3,1e-12)
    delta=20*np.log10(np.maximum(rb[mask],FLOOR)/ra[mask])
    return {"window_ms":20,"active_windows":int(mask.sum()),
            "rmse_db":rms(delta) if len(delta) else None,
            "max_error_db":float(np.max(abs(delta))) if len(delta) else None}

def stereo(x):
    mid=(x[:,0]+x[:,1])*.5; side=(x[:,0]-x[:,1])*.5
    return {"lr_correlation":correlation(x[:,0],x[:,1]),
            "side_to_mid_db":db(rms(side))-db(rms(mid)) if rms(mid)>1e-12 else None,
            "right_to_left_db":db(rms(x[:,1]))-db(rms(x[:,0])) if rms(x[:,0])>1e-12 else None}

def tone_metrics(x,sr,hz):
    # Joint least-squares fit avoids leakage between harmonic estimates.
    if not np.isfinite(hz) or hz<=0 or hz>=sr/2 or len(x)*hz/sr<10:
        raise ValueError("Tone frequency must permit at least ten cycles below Nyquist")
    h=min(15,int(np.ceil(sr/(2*hz)))-1)
    t=np.arange(len(x))/sr
    columns=[np.ones(len(x))]
    for k in range(1,h+1):
        columns.extend((np.sin(2*np.pi*k*hz*t),np.cos(2*np.pi*k*hz*t)))
    mat=np.column_stack(columns)
    coeff=np.linalg.lstsq(mat,x,rcond=None)[0]
    amps=np.hypot(coeff[1::2],coeff[2::2])
    fundamental=float(amps[0])
    if fundamental<=1e-12:
        return {"fundamental_peak_dbfs":None,"thd_percent":None,"harmonics_dbc":[]}
    return {"fundamental_peak_dbfs":db(fundamental),
            "thd_percent":float(100*np.linalg.norm(amps[1:])/fundamental),
            "harmonics_dbc":[{"order":k,"dbc":db(a)-db(fundamental)} for k,a in enumerate(amps[1:],2)]}

def compare(reference,candidate,sr,tone_hz=None):
    a=np.asarray(reference,dtype=np.float64); b=np.asarray(candidate,dtype=np.float64)
    if sr not in (44100,48000,96000) or a.ndim!=2 or a.shape!=b.shape or a.shape[1] not in (1,2) or not len(a):
        raise ValueError("Expected equal nonempty aligned mono/stereo audio at a supported rate")
    if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError("Nonfinite audio")
    # WAV float32 range cannot overflow float64 squares.
    if max(np.max(abs(a)),np.max(abs(b)))>np.finfo(np.float32).max: raise ValueError("Audio outside float32 range")
    error=b-a; er=float(np.sum(error**2)); ref=float(np.sum(a**2))
    rows=[]
    for c in range(a.shape[1]):
        x,y=a[:,c],b[:,c]
        row={"channel":c,"reference_rms_dbfs":db(rms(x)),"candidate_rms_dbfs":db(rms(y)),
             "rms_delta_db":db(rms(y))-db(rms(x)) if rms(x)>1e-12 else None,
             "reference_peak_dbfs":db(np.max(abs(x))),"candidate_peak_dbfs":db(np.max(abs(y))),
             "correlation":correlation(x,y),"residual_rms_dbfs":db(rms(y-x)),
             "spectrum":spectral(x,y,sr),"envelope":envelope(x,y,sr)}
        if tone_hz is not None:
            row["tone"]={"reference":tone_metrics(x,sr,tone_hz),"candidate":tone_metrics(y,sr,tone_hz)}
        rows.append(row)
    return {"sample_rate":sr,"frames":len(a),"rmse":rms(error),"max_abs_error":float(np.max(abs(error))),
            "esr":er/ref if ref>1e-20 else None,
            "residual_to_reference_db":power_db(er/ref) if ref>1e-20 else None,
            "channels":rows,"stereo":{"reference":stereo(a),"candidate":stereo(b)} if a.shape[1]==2 else None,
            "warning":"No level normalization or automatic alignment. Spectral bands compare output energy, not transfer functions. Phase uses coherent bins only. Envelope is a dynamics proxy, not attack/release. No perceptual score."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--skip-seconds",type=float,default=0.)
    p.add_argument("--tone-hz",type=float,help="Only for steady single-tone captures")
    a=p.parse_args()
    sr,x=read_float_wav(a.reference); sr2,y=read_float_wav(a.candidate)
    if sr!=sr2 or x.shape!=y.shape: raise ValueError("Sample rate or shape mismatch")
    if not np.isfinite(a.skip_seconds) or not 0<=a.skip_seconds<len(x)/sr: raise ValueError("Invalid skip")
    skip=round(a.skip_seconds*sr)
    result=compare(x[skip:],y[skip:],sr,a.tone_hz)
    result["skipped_frames"]=skip
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
