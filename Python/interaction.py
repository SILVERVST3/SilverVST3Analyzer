"""Two-control endpoint interaction analysis in dB and residual percentage points."""
import argparse
import json
import itertools
from pathlib import Path
import math

def analyze(data):
    if data.get("schema_version") != 1 or data["parameter_a_index"] == data["parameter_b_index"]:
        raise ValueError("Invalid interaction schema or controls")
    n = data["output_channels"]
    if n not in (1, 2) or data["sample_rate"] not in (44100, 48000, 96000):
        raise ValueError("Unsupported channel count or sample rate")
    grid = {}
    for row in data["rows"]:
        key = tuple(row[k] for k in ("output_channel","frequency_hz","input_peak_dbfs","a","b","repeat"))
        if key in grid:
            raise ValueError("Duplicate observation")
        for metric in ("fundamental_gain_db","thdn_percent"):
            value = row[metric]
            if value is not None and (not math.isfinite(value) or (metric=="thdn_percent" and value<0)):
                raise ValueError("Invalid metric")
        if not math.isfinite(row["latency_samples"]) or row["latency_samples"]<0:
            raise ValueError("Invalid latency")
        grid[key] = row
    groups = list(itertools.product(range(n),(100,1000,10000),(-36,-12)))
    cells = [(0,0),(1,0),(0,1),(1,1)]
    expected = {(*g,*ab,r) for g in groups for ab in cells for r in (0,1)}
    if set(grid) != expected:
        raise ValueError("Incomplete or unexpected interaction grid")
    results = []
    for g in groups:
        item = dict(zip(("output_channel","frequency_hz","input_peak_dbfs"),g))
        latency = [grid[(*g,*ab,r)]["latency_samples"] for ab in cells for r in (0,1)]
        item["latency_span_samples"]=max(latency)-min(latency)
        for metric, threshold in (("fundamental_gain_db",.5),("thdn_percent",.1)):
            pairs = [[grid[(*g,*ab,r)][metric] for r in (0,1)] for ab in cells]
            if any(x is None for pair in pairs for x in pair):
                item[metric]={"status":"missing_fundamental"}
                continue
            mean = [sum(pair)/2 for pair in pairs]
            contrast = mean[3]-mean[1]-mean[2]+mean[0]
            spread = max(abs(p[0]-p[1]) for p in pairs)
            # Four cells enter the contrast; guard against cumulative repeat differences.
            cutoff = max(threshold,4*spread)
            item[metric]={"cell_means_00_10_01_11":mean,"interaction_contrast":contrast,
                          "max_repeat_difference":spread,"detection_threshold":cutoff,
                          "status":"repeat_or_order_sensitive" if spread>threshold else
                                   "interaction_detected" if abs(contrast)>=cutoff else "not_detected"}
        results.append(item)
    return {"schema_version":1,"plugin_identifier":data["plugin_identifier"],
            "plugin_version":data["plugin_version"],"sample_rate":data["sample_rate"],
            "parameter_a_index":data["parameter_a_index"],"parameter_b_index":data["parameter_b_index"],
            "groups":results,"warning":"Endpoint interactions at fixed reference settings only. Repeat and assignment-order effects are confounded. Gain contrast uses dB; THD+N contrast uses percentage points."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("capture",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    data=json.loads(a.capture.read_text(encoding="utf-8"))
    a.output.write_text(json.dumps(analyze(data),indent=2,allow_nan=False),encoding="utf-8")
if __name__=="__main__": main()
