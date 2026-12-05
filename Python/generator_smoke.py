"""Generate synthetic fixture projects; these are not models of a commercial effect."""
import argparse
import numpy as np
import shutil
from conditioned import ConditionedPredictor
from neural_engine import predict
from pathlib import Path
from generate_vst3 import create_project

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--delayed",action="store_true")
    p.add_argument("--hybrid",action="store_true")
    p.add_argument("--residual",action="store_true")
    a=p.parse_args()
    model={"kind":"conditioned_temporal_mlp","sample_rate":48000,"input_channels":2,
           "lags":[0,1],"times_ms":[10.0],"control_count":2,"conditioning":"2*position-1",
           "network":{"kind":"mlp","activation":"tanh","input_scale":1.0,"output_scale":1.0,
                      "w1":[[1.,0.],[0.,1.],[.15,.03],[-.02,.12],[.1,0.],[0.,.08],[.2,.2],[-.1,-.1]],
                      "b1":[0.,0.],"w2":[[1.,0.],[0.,1.]],"b2":[0.,0.]}}
    r={"schema_version":1,"alignment":"reported_latency_removed","sample_rate":48000,
       "input_channels":2,"output_channels":2,"parameter_mode":"dual_control","model":model}
    if a.delayed or a.hybrid or a.residual:
        weights=np.zeros((32,2))
        weights[0,0]=.15; weights[8,0]=.7
        weights[16,1]=.15; weights[24,1]=.7
        model={"kind":"delayed_fir","taps":16,"latency_samples":8,
               "weights":weights.tolist(),"bias":[0.,0.]}
        if a.hybrid or a.residual:
            model.update(kind="hybrid_fir_iir",sample_rate=48000,cutoffs_hz=[20.,80.,320.],
                         iir_weights=[[.1,.02],[.01,.12],[.03,0.],[0.,.04],[-.02,.01],[.02,-.01]])
        if a.residual:
            weights=np.zeros((2*(2*3+2),2)); weights[0,0]=.08; weights[3,1]=-.12
            model={"kind":"nonlinear_residual","base":model,"latency_samples":8,"lags":[0,1,4],
                   "residual_limit":.25,"network":{"kind":"polynomial","weights":weights.tolist()}}
        r.pop("model")
        r.update(parameter_mode="fixed_snapshot",models=[model],best_on_validation=model["kind"])
    create_project(r,a.output,"Silver Synthetic Residual" if a.residual else "Silver Synthetic Hybrid" if a.hybrid else "Silver Synthetic Delayed" if a.delayed else "Silver Synthetic Test","Smr1" if a.residual else "Smh1" if a.hybrid else "Smd1" if a.delayed else "Smt1")
    if a.fixture:
        source=Path(__file__).resolve().parents[1]/"Source"/"GeneratedVst3Check.cpp"
        shutil.copyfile(source,a.output/"Source"/source.name)
        for filename in ("DatasetWorker.cpp","DatasetCapture.h"):
            shutil.copyfile(source.parent/filename,a.output/"Source"/filename)
        with (a.output/"CMakeLists.txt").open("a",encoding="utf-8") as f:
            f.write("""
juce_add_console_app(SilverVst3Check PRODUCT_NAME "SilverVst3Check")
target_sources(SilverVst3Check PRIVATE Source/GeneratedVst3Check.cpp)
target_compile_definitions(SilverVst3Check PRIVATE JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(SilverVst3Check PRIVATE juce::juce_audio_utils juce::juce_recommended_config_flags)
juce_add_console_app(SilverDatasetWorker PRODUCT_NAME "SilverDatasetWorker")
target_sources(SilverDatasetWorker PRIVATE Source/DatasetWorker.cpp)
target_compile_definitions(SilverDatasetWorker PRIVATE JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(SilverDatasetWorker PRIVATE juce::juce_audio_utils juce::juce_audio_processors juce::juce_recommended_config_flags)
""")
        write_fixture(model,a.fixture)

def write_fixture(model,path):
    cases=[(48000,64,(.5,.5)),(48000,137,(.25,.75)),(48000,512,(1.,0.)),
           (48000,1024,(0.,1.)),(44100,128,(.25,.75)),(96000,256,(.5,.5))]
    n=8193
    rng=np.random.default_rng(1901)
    x=rng.uniform(-.65,.65,(n,2)).astype(np.float32)
    x[2048:4096]*=.05
    x[4096:6144]=0
    with Path(path).open("w",encoding="utf-8") as f:
        f.write(str(len(cases))+"\n")
        for sr,block,p in cases:
            delayed=model["kind"] in ("delayed_fir","hybrid_fir_iir","nonlinear_residual")
            if delayed: p=()
            y=(predict(model,x) if delayed else ConditionedPredictor(model).process(x,p)) if sr==48000 else x
            latency=model.get("latency_samples",0) if sr==48000 else 0
            f.write(" ".join(map(str,(sr,block,n,2,2,len(p),latency,*p)))+"\n")
            np.savetxt(f,np.column_stack((x,y)),fmt="%.10g")


if __name__=="__main__": main()
