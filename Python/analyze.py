"""Analyze paired Silver Analyzer CSV captures. Requires numpy."""
import argparse
import json
from pathlib import Path
import numpy as np

def analyze(x, y, sr, mode):
    if len(x) != len(y) or len(x) < 32 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid capture")
    rms = lambda a: float(np.sqrt(np.mean(a*a)))
    db = lambda a: 20*np.log10(np.maximum(a, 1e-15))
    result = {"input_rms": rms(x), "output_rms": rms(y), "gain_db": float(db(rms(y))-db(rms(x)))}
    if mode == "impulse":
        X, Y = np.fft.rfft(x), np.fft.rfft(y)
        valid = np.abs(X) > max(np.max(np.abs(X))*1e-8, 1e-15)
        H = np.divide(Y, X, out=np.zeros_like(Y), where=valid)
        freq = np.fft.rfftfreq(len(x), 1/sr)
        result["response"] = [{"hz":float(f),"db":float(g),"phase_deg":float(p)} for f,g,p,v in zip(freq,db(np.abs(H)),np.angle(H,deg=True),valid) if v and 20<=f<=20000]
        result["peak_delay_samples"] = int(np.argmax(np.abs(y))-np.argmax(np.abs(x)))
    elif mode == "sine":
        # Fit DC and harmonics jointly on the second half, avoiding FFT leakage.
        t = np.arange(len(y)//2,len(y))/sr
        orders = np.arange(1,min(15,int(np.ceil(sr/2000))-1)+1)
        A = np.column_stack([np.ones(len(t))]+[fn(2*np.pi*1000*k*t) for k in orders for fn in (np.sin,np.cos)])
        segment=y[len(y)//2:]
        coef=np.linalg.lstsq(A,segment,rcond=None)[0]
        amps=np.hypot(coef[1::2],coef[2::2])
        if amps[0]>1e-12:
            fundamental=A[:,1:3]@coef[1:3]
            result["harmonics_dbc"]={str(k):float(db(a/amps[0])) for k,a in zip(orders,amps)}
            result["thd_percent_h2_h15"]=float(100*np.linalg.norm(amps[1:])/amps[0])
            result["thdn_percent_unweighted"]=float(100*rms(segment-coef[0]-fundamental)/rms(fundamental))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--mode",choices=["impulse","sine","sweep","noise"],required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    d=np.genfromtxt(a.capture,delimiter=",",names=True)
    t=d["time_seconds"]
    dt=np.diff(t)
    if len(dt)<31 or np.any(dt<=0): raise ValueError("Invalid time axis")
    sr=round(1/np.median(dt))
    if not np.allclose(dt,1/sr,rtol=0.01,atol=1e-9): raise ValueError("Nonuniform time axis")
    channels={}
    for name in d.dtype.names:
        if name.startswith("output_"):
            source="input_"+name.split("_")[-1]
            if source not in d.dtype.names: source="input_0"
            channels[name]=analyze(d[source],d[name],sr,a.mode)
    a.output.write_text(json.dumps({"sample_rate":sr,"mode":a.mode,"channels":channels},indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
