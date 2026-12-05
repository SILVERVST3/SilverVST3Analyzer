import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from export_cpp import generate
from neural_engine import predict
from conditioned import ConditionedPredictor

def network(n,o,seed=4):
    rng=np.random.default_rng(seed)
    return {"kind":"mlp","activation":"tanh","input_scale":.4,"output_scale":.8,
            "w1":rng.normal(0,.3,(n,7)).tolist(),"b1":rng.normal(0,.1,7).tolist(),
            "w2":rng.normal(0,.3,(7,o)).tolist(),"b2":rng.normal(0,.1,o).tolist()}

def report(kind,ni=2,no=2,nc=0):
    r={"schema_version":1,"alignment":"reported_latency_removed","sample_rate":48000,
       "input_channels":ni,"output_channels":no,
       "parameter_mode":("fixed_snapshot","single_control","dual_control")[nc]}
    if kind in ("fir","delayed_fir","hybrid_fir_iir"):
        rng=np.random.default_rng(5)
        m={"kind":kind,"taps":5,"weights":rng.normal(0,.2,(ni*5,no)).tolist(),"bias":[.01]*no}
        if kind in ("delayed_fir","hybrid_fir_iir"): m["latency_samples"]=4
        if kind=="hybrid_fir_iir":
            m.update(sample_rate=48000,cutoffs_hz=[20.,80.,320.],
                     iir_weights=rng.normal(0,.2,(ni*3,no)).tolist())
    elif kind=="nonlinear_residual":
        _,base=report("hybrid_fir_iir",ni,no)
        lags=[0,1,4]; n=2*(ni*len(lags)+no)
        m={"kind":kind,"base":base,"latency_samples":4,"lags":lags,"residual_limit":.2,
           "network":network(n,no)}
    elif kind=="mlp":
        m=network(ni,no)
    else:
        m={"kind":kind,"sample_rate":48000,"input_channels":ni,"lags":[0,1,4,16],
           "times_ms":[1.,50.,500.],"network":network(ni*7+nc,no)}
        if nc: m.update(control_count=nc,conditioning="2*position-1")
    if nc: r["model"]=m
    else: r.update(models=[m],best_on_validation=kind)
    return r,m

DRIVER=r"""
#include "Model.h"
#include <iostream>
#include <iomanip>
int main() {
    using M=silver_generated::Model;
    M m;
    if (!M::supportsSampleRate(48000) || M::supportsSampleRate(44100)) return 2;
    std::cout << std::setprecision(17);
    int reset;
    while (std::cin >> reset) {
        if(reset) m.reset();
        M::Input in{};
        M::Controls controls{};
        for(auto& x:in) if(!(std::cin>>x)) return 3;
        for(auto& p:controls) if(!(std::cin>>p)) return 4;
        auto out=m.process(in,controls);
        for(auto y:out) std::cout << y << ' ';
        std::cout << '\n';
    }
}
"""

class TestExport(unittest.TestCase):
    def compare(self,kind,ni=2,no=2,nc=0,polynomial=False):
        compiler=shutil.which("g++") or shutil.which("clang++")
        if compiler is None: self.fail("A C++ compiler is required for export parity tests")
        r,m=report(kind,ni,no,nc)
        if polynomial:
            m["network"]={"kind":"polynomial","weights":np.random.default_rng(44).normal(0,.3,(2*(ni*len(m["lags"])+no),no)).tolist()}
        rng=np.random.default_rng(32)
        x=rng.uniform(-.8,.8,(1301,ni))
        params=(.25,.75)[:nc]
        if nc:
            runtime=ConditionedPredictor(m)
            expected=np.concatenate([runtime.process(x[i:i+137],params) for i in range(0,len(x),137)])
        else: expected=predict(m,x)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"Model.h").write_text(generate(r),encoding="utf-8")
            (p/"driver.cpp").write_text(DRIVER,encoding="utf-8")
            exe=p/"test"
            subprocess.run([compiler,"-std=c++17","-O2","-Wall","-Wextra",str(p/"driver.cpp"),"-o",str(exe)],check=True,capture_output=True,text=True,timeout=60)
            rows=[" ".join(map(str,[int(i==0),*row,*params])) for i,row in enumerate(x)]
            data="\n".join(rows+rows)+"\n"
            out=subprocess.run([str(exe)],input=data,check=True,capture_output=True,text=True,timeout=30)
            actual=np.fromstring(out.stdout,sep=" ").reshape(2*len(x),no)
        np.testing.assert_allclose(actual[:len(x)],expected,atol=2e-7,rtol=2e-6)
        np.testing.assert_array_equal(actual[:len(x)],actual[len(x):])
    def test_fir(self): self.compare("fir")
    def test_delayed_fir(self): self.compare("delayed_fir")
    def test_residual_mlp(self): self.compare("nonlinear_residual")
    def test_residual_polynomial(self): self.compare("nonlinear_residual",1,1,polynomial=True)
    def test_bad_residual_delay(self):
        r,m=report("nonlinear_residual"); m["latency_samples"]=2
        with self.assertRaises(ValueError): generate(r)
    def test_hybrid(self): self.compare("hybrid_fir_iir")
    def test_hybrid_mono(self): self.compare("hybrid_fir_iir",1,1)
    def test_invalid_hybrid(self):
        r,m=report("hybrid_fir_iir"); m["cutoffs_hz"][0]=-20
        with self.assertRaises(ValueError): generate(r)
        r,m=report("hybrid_fir_iir"); m["iir_weights"].pop()
        with self.assertRaises(ValueError): generate(r)
    def test_mlp(self): self.compare("mlp",1,2)
    def test_temporal(self): self.compare("temporal_mlp",2,1)
    def test_one_control(self): self.compare("conditioned_temporal_mlp",1,1,1)
    def test_two_controls(self): self.compare("conditioned_temporal_mlp",2,2,2)
    def test_bad_shape(self):
        r,m=report("fir"); m["weights"].pop()
        with self.assertRaises(ValueError): generate(r)
    def test_nonfinite(self):
        r,m=report("mlp"); m["b1"][0]=float("nan")
        with self.assertRaises(ValueError): generate(r)
    def test_wrong_rate(self):
        r,m=report("temporal_mlp"); m["sample_rate"]=96000
        with self.assertRaises(ValueError): generate(r)
    def test_wrong_control_count(self):
        r,m=report("conditioned_temporal_mlp",2,2,2); m["control_count"]=1
        with self.assertRaises(ValueError): generate(r)
    def test_deterministic_header(self):
        r,_=report("mlp")
        self.assertEqual(generate(r),generate(copy.deepcopy(r)))

if __name__=="__main__": unittest.main()
