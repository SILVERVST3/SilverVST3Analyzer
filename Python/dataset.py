"""Strict reader for Silver's IEEE float32 WAV dataset format."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

def read_float_wav(path):
    raw=Path(path).read_bytes()
    if len(raw)<12 or raw[:4]!=b"RIFF" or raw[8:12]!=b"WAVE" or struct.unpack_from("<I",raw,4)[0]!=len(raw)-8:
        raise ValueError("Invalid RIFF length or signature")
    chunks={}
    pos=12
    while pos<len(raw):
        if pos+8>len(raw): raise ValueError("Truncated chunk header")
        tag,size=struct.unpack_from("<4sI",raw,pos)
        start=pos+8
        end=start+size
        if end+(size&1)>len(raw) or tag in chunks: raise ValueError("Invalid or duplicate WAV chunk")
        chunks[tag]=raw[start:end]
        pos=end+(size&1)
    fmt=chunks.get(b"fmt ",b"")
    if len(fmt)!=16: raise ValueError("Unexpected format chunk")
    code,ch,sr,byte_rate,align,bits=struct.unpack("<HHIIHH",fmt)
    if code!=3 or bits!=32 or ch not in (1,2) or sr not in (44100,48000,96000) or align!=4*ch or byte_rate!=sr*align:
        raise ValueError("Expected mono/stereo IEEE float32 WAV")
    payload=chunks.get(b"data",b"")
    if not payload or len(payload)%align: raise ValueError("Invalid data length")
    x=np.frombuffer(payload,dtype="<f4").reshape(-1,ch)
    if chunks.get(b"fact")!=struct.pack("<I",len(x)) or not np.isfinite(x).all():
        raise ValueError("Invalid frame count or nonfinite samples")
    return sr,x

def validate(folder):
    folder=Path(folder)
    m=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version")!=1 or m.get("status")!="complete" or m.get("parameter_mode")!="fixed_snapshot" or m.get("alignment")!="reported_latency_removed":
        raise ValueError("Incomplete or unsupported dataset")
    sr=m["sample_rate"]; frames=m["frames_per_clip"]; warm=m["warmup_frames"]
    if sr not in (44100,48000,96000) or frames!=4*sr or warm!=sr or m["block_size"]!=512:
        raise ValueError("Invalid timing metadata")
    if not isinstance(m["plugin_identifier"],str) or not m["plugin_identifier"]:
        raise ValueError("Missing plugin identity")
    ic,oc=m["input_channels"],m["output_channels"]
    if ic not in (1,2) or oc not in (1,2): raise ValueError("Unsupported layout")
    indices=set()
    for p in m["parameters"]:
        if not isinstance(p["index"],int) or p["index"]<0 or p["index"] in indices or not 0<=p["normalized"]<=1:
            raise ValueError("Invalid parameter snapshot")
        indices.add(p["index"])
    clips=m["clips"]
    if len(clips)!=6 or {c["id"] for c in clips}!=set(range(6)) or len({c["seed"] for c in clips})!=6:
        raise ValueError("Invalid clip coverage or repeated seed")
    hashes=set(); summary=[]
    for c in sorted(clips,key=lambda r:r["id"]):
        i=c["id"]
        if c["split"]!=("train" if i<4 else "validation") or not 0<=c["reported_latency_samples"]<=5*sr:
            raise ValueError("Invalid split or latency")
        if c["input"]!=f"clip-{i}-input.wav" or c["output"]!=f"clip-{i}-output.wav":
            raise ValueError("Unexpected filename")
        rs,x=read_float_wav(folder/c["input"])
        ry,y=read_float_wav(folder/c["output"])
        if rs!=sr or ry!=sr or x.shape!=(frames,ic) or y.shape!=(frames,oc):
            raise ValueError("Pair format mismatch")
        digest=hashlib.sha256(x.tobytes()).hexdigest()
        if digest in hashes or np.max(np.abs(x))>1 or not np.any(x[warm:]):
            raise ValueError("Duplicate, silent or out-of-range stimulus")
        hashes.add(digest)
        rms=lambda a:float(np.sqrt(np.mean(a.astype(np.float64)**2)))
        summary.append({"id":i,"split":c["split"],"input_sha256":digest,
                        "input_rms":rms(x[warm:]),"output_rms":rms(y[warm:]),
                        "output_peak":float(np.max(np.abs(y))),"reported_latency_samples":c["reported_latency_samples"]})
    return {"sample_rate":sr,"training_clips":4,"validation_clips":2,
            "training_seconds_after_warmup":12,"validation_seconds_after_warmup":6,
            "clips":summary,"warning":"Valid structure does not prove correct physical latency or adequate training coverage."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(validate(a.folder),indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__": main()
