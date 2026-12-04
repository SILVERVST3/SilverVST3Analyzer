"""Estimate effective static compressor parameters from Level Sweep CSV.

Uses the fundamental peak amplitude, not total RMS (which includes distortion).
Threshold is in input peak dBFS, not necessarily the plugin's detector units.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def knee_curve(x, threshold, width):
    d = np.asarray(x, dtype=float) - threshold
    if width == 0:
        return np.maximum(d, 0)
    return np.where(d < -width/2, 0,
                    np.where(d > width/2, d, (d+width/2)**2/(2*width)))

def fit(x, gain):
    x, gain = np.asarray(x, dtype=float), np.asarray(gain, dtype=float)
    if x.ndim != 1 or x.shape != gain.shape or len(x) < 16:
        raise ValueError("Expected at least 16 paired sweep levels")
    valid = np.isfinite(x) & np.isfinite(gain)
    x, gain = x[valid], gain[valid]
    idx = np.argsort(x)
    x, gain = x[idx], gain[idx]
    if len(x)<16 or np.any(np.diff(x)<=0) or np.ptp(x)<20:
        raise ValueError("Insufficient unique finite sweep levels")
    baseline = float(np.mean(gain))
    linear_error = float(np.sqrt(np.mean((gain-baseline)**2)))
    result = {"status":"no_reliable_compressor_fit", "linear_gain_db":baseline,
              "linear_rmse_db":linear_error, "valid_levels":len(x),
              "input_range_peak_dbfs":[float(x[0]),float(x[-1])]}
    if linear_error < .15:
        result["status"]="approximately_linear"
        return result
    best = None
    # Gain model: G - (1 - 1/R) * knee_curve(input, T, W).
    # Require at least 5 dB of measured range on both sides of the knee.
    for width in np.arange(0,25,1.0):
        lo, hi = x[0]+5+width/2, x[-1]-5-width/2
        for threshold in np.arange(np.ceil(lo*2)/2,hi+1e-9,.5):
            h = knee_curve(x,threshold,width)
            hc = h-h.mean()
            denom = hc@hc
            if denom <= 0:
                continue
            compression = float(np.clip(-(hc@(gain-baseline))/denom,0,1))
            makeup = float(np.mean(gain+compression*h))
            prediction = makeup-compression*h
            rmse = float(np.sqrt(np.mean((gain-prediction)**2)))
            if best is None or rmse < best[0]:
                best = (rmse,float(threshold),float(width),compression,makeup,prediction)
    if best is None:
        return result
    error, threshold, width, comp, makeup, prediction = best
    result["candidate_rmse_db"]=error
    if comp<.05 or error>max(.3,.2*linear_error) or error>.5*linear_error:
        return result
    result.update(status="compressor_like_curve", threshold_peak_dbfs=threshold,
                  knee_width_db=width, knee_type="hard" if width==0 else "soft",
                  ratio=None if comp>=.995 else 1/(1-comp),
                  limiter_like=comp>=.995, baseline_gain_db=makeup,
                  rmse_db=error, max_error_db=float(np.max(np.abs(gain-prediction))),
                  curve=[{"input_peak_dbfs":float(a),"measured_output_fundamental_peak_dbfs":float(a+b),
                          "fitted_output_fundamental_peak_dbfs":float(a+c)}
                         for a,b,c in zip(x,gain,prediction)])
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    d=np.atleast_1d(np.genfromtxt(a.capture,delimiter=",",names=True))
    channels={}
    for sr in np.unique(d["sample_rate"]):
        for c in np.unique(d["output_channel"]):
            rows=d[(d["sample_rate"]==sr)&(d["output_channel"]==c)]
            if len(rows):
                channels[f"{int(sr)}Hz_ch{int(c)}"]=fit(rows["input_peak_dbfs"],rows["fundamental_gain_db"])
    a.output.write_text(json.dumps({"channels":channels,
        "warning":"Effective curve only; saturation and limiting can also resemble compression. Baseline gain includes all fixed gain, not necessarily makeup control. Two-second stimuli may not reach steady state."},
        indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__":
    main()
