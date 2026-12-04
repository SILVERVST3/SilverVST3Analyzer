"""Generate synthetic fixture projects; these are not models of a commercial effect."""
import argparse
from pathlib import Path
from generate_vst3 import create_project

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    model={"kind":"conditioned_temporal_mlp","sample_rate":48000,"input_channels":2,
           "lags":[0,1],"times_ms":[10.0],"control_count":2,"conditioning":"2*position-1",
           "network":{"kind":"mlp","activation":"tanh","input_scale":1.0,"output_scale":1.0,
                      "w1":[[1.,0.],[0.,1.]]+[[0.,0.]]*4+[[.2,.2],[-.1,-.1]],
                      "b1":[0.,0.],"w2":[[1.,0.],[0.,1.]],"b2":[0.,0.]}}
    r={"schema_version":1,"alignment":"reported_latency_removed","sample_rate":48000,
       "input_channels":2,"output_channels":2,"parameter_mode":"dual_control","model":model}
    create_project(r,a.output,"Silver Synthetic Test","Smt1")

if __name__=="__main__": main()
