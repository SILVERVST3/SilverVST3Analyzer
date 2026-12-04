"""Analyze Dynamic Step CSV: empirical 63.2% transition times in dB."""
import argparse
import json
from pathlib import Path
import numpy as np

def analyze(t, gain):
    t, gain = np.asarray(t), np.asarray(gain)
    if t.shape != (800,) or gain.shape != (800,) or not np.isfinite(gain).all() or not np.allclose(t,(np.arange(800)+.5)/100,atol=1e-7,rtol=0):
        raise ValueError("Expected 800 finite 10 ms gain windows")
    def plateau(a,b):
        z=gain[(t>=a)&(t<b)]
        return float(np.median(z)),float(np.ptp(z))
    low,ls=plateau(1.5,2)
    high,hs=plateau(3.5,4)
    end,es=plateau(7.5,8)
    def transition(start,stop,initial,final,spread):
        if abs(final-initial)<.5 or spread>.5:
            return None
        target=initial+(1-np.exp(-1))*(final-initial)
        idx=np.flatnonzero((t>=start)&(t<stop)&((gain-target)*np.sign(final-initial)>=0))
        if not len(idx): return None
        i=idx[0]
        if t[i]-start<.01:
            return {"time_ms":None,"status":"below_10_ms_resolution"}
        prev=gain[i-1]
        crossing=t[i] if gain[i]==prev else t[i-1]+(target-prev)/(gain[i]-prev)*(t[i]-t[i-1])
        return {"time_ms":float(max(0,crossing-start)*1000),"status":"estimated"}
    return {"baseline_gain_db":low,"high_gain_db":high,"final_gain_db":end,
            "high_level_gain_change_db":high-low,"plateau_ranges_db":[ls,hs,es],
            "attack_63_percent_db":transition(2,4,low,high,max(ls,hs)),
            "release_63_percent_db":transition(4,8,high,end,max(hs,es)),
            "window_ms":10,"warning":"Times are empirical dB-envelope crossings, not internal knob values."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    data=np.genfromtxt(a.capture,delimiter=",",names=True)
    channels={}
    for c in np.unique(data["output_channel"]):
        d=data[data["output_channel"]==c]
        channels[str(int(c))]=analyze(d["time_seconds"],d["gain_db"])
    a.output.write_text(json.dumps({"channels":channels},indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
