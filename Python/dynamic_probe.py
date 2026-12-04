"""Interpret Dynamic Probe CSV. All metrics describe observable behavior."""
import argparse
import json
from pathlib import Path
import numpy as np

NAMES=("quiet_history","loud_history","continuous","burst")
T=(np.arange(600)+.5)/100

def analyze(trials):
    for name in NAMES:
        a=np.asarray(trials[name],dtype=float)
        if a.shape!=(600,4) or not np.isfinite(a).all() or np.any(a<0):
            raise ValueError("Expected 600 finite nonnegative RMS/peak rows per scenario")
        trials[name]=a
    quiet,loud,cont,burst=(trials[n] for n in NAMES)
    def db(a):
        return 20*np.log10(np.maximum(a,1e-15))
    def ratio(a,b):
        return float(db(a)-db(b))
    matched=(T<1)|(T>=3)
    if not np.allclose(quiet[matched,0],loud[matched,0],rtol=1e-4,atol=1e-9):
        raise ValueError("History comparison requires identical probe input")
    delta=db(loud[:,1])-db(quiet[:,1])
    baseline=float(np.median(delta[T<.5]))
    noise=float(np.max(np.abs(delta[T<.5]-baseline)))
    delta-=baseline
    threshold=max(.5,3*noise)
    if abs(baseline)>.5 or noise>.5:
        pre=None
        memory=None
    else:
        # Contiguous differences immediately before the input step only.
        k=99
        while k>=50 and abs(delta[k])>=threshold:
            k-=1
        pre=float((99-k)*10)
        memory={"max_abs_db_first_500ms":float(np.max(np.abs(delta[300:350]))),
                "median_db_first_100ms":float(np.median(delta[300:310])),
                "median_db_last_500ms":float(np.median(delta[550:600]))}
    sel=(T>=3)&(T<5)
    rms=lambda z: float(np.sqrt(np.mean(z*z)))
    ci,bi=rms(cont[sel,0]),rms(burst[sel,0])
    if min(ci,bi)<=1e-12 or abs(ratio(bi,ci))>.1:
        raise ValueError("Crest comparison requires matched input RMS")
    cg=ratio(rms(cont[sel,1]),ci)
    bg=ratio(rms(burst[sel,1]),bi)
    return {"window_ms":10,"baseline_difference_db":baseline,"baseline_variation_db":noise,
            "difference_threshold_db":threshold,
            "pre_step_difference_window_ms":pre,
            "memory_after_loud_history":memory,
            "crest_comparison":{"continuous_input_crest_db":ratio(np.max(cont[sel,2]),ci),
                "burst_input_crest_db":ratio(np.max(burst[sel,2]),bi),
                "continuous_gain_db":cg,"burst_gain_db":bg,"burst_minus_continuous_gain_db":bg-cg},
            "warning":"Pre-step difference is an indicator after reported latency alignment, not a lookahead measurement. Crest sensitivity does not uniquely identify a detector; attack, release and filtering also affect it."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    d=np.atleast_1d(np.genfromtxt(a.capture,delimiter=",",names=True,dtype=None,encoding="utf-8"))
    channels={}
    for sr in np.unique(d["sample_rate"]):
        for c in np.unique(d["output_channel"]):
            rows=d[(d["sample_rate"]==sr)&(d["output_channel"]==c)]
            if not len(rows): continue
            trials={}
            if len(np.unique(rows["reported_latency_samples"]))!=1:
                raise ValueError("Inconsistent latency")
            for n in NAMES:
                z=rows[rows["scenario"]==n]
                z=z[np.argsort(z["time_seconds"])]
                if len(z)!=600 or not np.allclose(z["time_seconds"],T,rtol=0,atol=1e-7):
                    raise ValueError("Invalid time axis")
                trials[n]=np.column_stack([z[k] for k in ("input_rms","output_rms","input_peak","output_peak")])
            channels[f"{int(sr)}Hz_ch{int(c)}"]=analyze(trials)
    a.output.write_text(json.dumps({"channels":channels},indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
