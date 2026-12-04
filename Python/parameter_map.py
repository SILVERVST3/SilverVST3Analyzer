"""Summarize a selected-control sweep without inferring proprietary algorithms."""
import argparse
import json
from pathlib import Path
import math
import numpy as np

def analyze(data):
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported schema")
    rows = data["rows"]
    if not rows:
        raise ValueError("No observations")
    grid = {}
    channels = set()
    for row in rows:
        v = float(row["requested_normalized"])
        actual = float(row["observed_normalized"])
        if not (math.isfinite(v) and math.isfinite(actual) and 0<=v<=1 and 0<=actual<=1):
            raise ValueError("Invalid normalized parameter")
        c, f, lev = row["output_channel"], row["frequency_hz"], row["input_peak_dbfs"]
        if c not in (0,1) or f not in (100,1000,10000) or lev not in (-36,-12):
            raise ValueError("Unexpected stimulus or channel")
        key = (c, v, f, lev)
        if key in grid:
            raise ValueError("Duplicate observation")
        for field in ("fundamental_gain_db","thdn_percent"):
            a=row[field]
            if a is not None and not math.isfinite(float(a)):
                raise ValueError("Nonfinite metric")
        grid[key]=row
        channels.add(c)
    result={}
    for c in sorted(channels):
        values=sorted({v for ch,v,f,l in grid if ch==c})
        if len(values)<2:
            raise ValueError("Need at least two parameter positions")
        if any((c,v,f,l) not in grid for v in values for f in (100,1000,10000) for l in (-36,-12)):
            raise ValueError("Incomplete sweep")
        observations=[grid[c,v,f,l] for v in values for f in (100,1000,10000) for l in (-36,-12)]
        actual=np.array([r["observed_normalized"] for r in observations],float)
        readback_error=float(max(abs(r["requested_normalized"]-r["observed_normalized"]) for r in observations))
        gains=np.array([r["fundamental_gain_db"] for r in observations],float).reshape(-1,3,2)
        distortion=np.array([r["thdn_percent"] for r in observations],float).reshape(-1,3,2)
        latency=np.array([r["latency_samples"] for r in observations],float)
        if not np.isfinite(latency).all() or np.any(latency<0):
            raise ValueError("Invalid latency")
        flags=[]
        metrics={"max_readback_error":readback_error,"latency_range_samples":float(np.ptp(latency)),
                 "observed_normalized_range":float(np.ptp(actual))}
        if metrics["latency_range_samples"]>0: flags.append("latency_change")
        if readback_error>.01: flags.append("requested_observed_mismatch")
        if not np.isfinite(gains).all():
            flags.append("fundamental_missing")
        else:
            # Compare changes relative to the first position, removing baseline coloration.
            delta=gains-gains[0]
            gain_span=float(np.max(np.ptp(gains,axis=0)))
            freq_span=float(np.max(np.ptp(delta,axis=1)))
            level_span=float(np.max(np.ptp(delta,axis=2)))
            metrics.update(gain_span_db=gain_span,frequency_dependence_db=freq_span,level_dependence_db=level_span)
            if gain_span>=.5: flags.append("gain_change")
            if freq_span>=.5: flags.append("frequency_dependent")
            if level_span>=.5: flags.append("level_dependent")
        if np.isfinite(distortion).all():
            span=float(np.max(np.ptp(distortion,axis=0)))
            metrics["thdn_span_percentage_points"]=span
            if span>=.1: flags.append("residual_distortion_or_noise_change")
        if not flags: flags.append("no_change_detected_in_test_grid")
        result[str(c)]={"positions":len(values),"indicators":flags,"metrics":metrics}
    return {"schema_version":1,"parameter_id":data.get("parameter_id"),"parameter_index":data.get("parameter_index"),
            "plugin_identifier":data.get("plugin_identifier"),"sample_rate":data.get("sample_rate"),
            "channels":result,"warning":"Indicators only: sparse static sine measurements cannot identify dynamics, phase-only effects, routing, or internal algorithms."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=analyze(json.loads(a.capture.read_text(encoding="utf-8")))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
