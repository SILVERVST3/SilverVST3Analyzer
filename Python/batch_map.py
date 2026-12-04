"""Aggregate Map All captures into a measured control profile (not an audio dataset)."""
import argparse
import json
from pathlib import Path
import numpy as np
from parameter_map import analyze

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def aggregate(folder, allow_partial=False):
    folder=Path(folder)
    manifest=load_json(folder/"manifest.json")
    inventory=load_json(folder/"parameters.json")
    if manifest.get("schema_version")!=1 or inventory.get("schema_version")!=1:
        raise ValueError("Unsupported schema")
    status=manifest["status"]
    if status not in ("complete","in_progress","incomplete"):
        raise ValueError("Unknown batch status")
    if status!="complete" and not allow_partial:
        raise ValueError("Incomplete batch; use --allow-partial for inspection only")
    for key in ("plugin_identifier","plugin_version"):
        if manifest[key]!=inventory[key]:
            raise ValueError("Plugin identity mismatch")
    params=inventory["parameters"]
    if [p["index"] for p in params]!=list(range(len(params))):
        raise ValueError("Invalid inventory indices")
    planned=manifest["planned_indices"]
    expected=[p["index"] for p in params if p["automatable"] and not p["meta"]]
    if planned!=expected:
        raise ValueError("Invalid planned indices")
    baseline=np.array([p["normalized"] for p in params],float)
    if not np.isfinite(baseline).all() or np.any((baseline<0)|(baseline>1)):
        raise ValueError("Invalid baseline")
    profiles={}
    for item in manifest["completed"]:
        idx=item["index"]
        if idx not in planned or idx in profiles or item["file"]!=f"parameter-{idx}.json":
            raise ValueError("Unexpected capture entry")
        capture=load_json(folder/item["file"])
        for key in ("plugin_identifier","plugin_version","sample_rate"):
            if capture[key]!=manifest[key]:
                raise ValueError("Capture provenance mismatch")
        if capture["parameter_index"]!=idx or capture["parameter_id"]!=params[idx]["id"]:
            raise ValueError("Parameter identity mismatch")
        other=np.asarray(capture["baseline_normalized"],float)
        if other.shape!=baseline.shape or not np.allclose(other[planned],baseline[planned],rtol=0,atol=1e-4):
            raise ValueError("Capture baseline differs from inventory")
        if not np.isclose(capture["original_normalized"],baseline[idx],rtol=0,atol=1e-4):
            raise ValueError("Original parameter position mismatch")
        report=analyze(capture)
        profiles[idx]={"index":idx,"id":params[idx]["id"],"name":params[idx]["name"],
                       "unit":params[idx]["unit"],"baseline_normalized":float(baseline[idx]),
                       "source_file":item["file"],"channels":report["channels"]}
    missing=[i for i in planned if i not in profiles]
    if status=="complete" and missing:
        raise ValueError("Manifest claims completion but captures are missing")
    return {"schema_version":1,"plugin_identifier":manifest["plugin_identifier"],
            "plugin_version":manifest["plugin_version"],"sample_rate":manifest["sample_rate"],
            "batch_status":status,"complete":status=="complete" and not missing,
            "planned_count":len(planned),"completed_count":len(profiles),"missing_indices":missing,
            "baseline_normalized":baseline.tolist(),
            "parameters":[profiles[i] for i in planned if i in profiles],
            "warning":"Single-control static measurements only; no interactions or paired waveforms for neural training."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args()
    result=aggregate(a.folder,a.allow_partial)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
