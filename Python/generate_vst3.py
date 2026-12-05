"""Create a buildable JUCE project from a Silver model report."""
import argparse
import json
import re
from pathlib import Path
from export_cpp import generate

CMAKE = """cmake_minimum_required(VERSION 3.22)
project(SilverGenerated VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.6 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(SilverGenerated
    COMPANY_NAME "Silver"
    PLUGIN_MANUFACTURER_CODE Slvr
    PLUGIN_CODE @CODE@
    PRODUCT_NAME "@NAME@"
    FORMATS VST3
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE)
target_sources(SilverGenerated PRIVATE Source/PluginProcessor.cpp)
target_compile_definitions(SilverGenerated PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(SilverGenerated PRIVATE juce::juce_audio_utils juce::juce_recommended_config_flags)
"""

PROCESSOR = r'''#include <juce_audio_utils/juce_audio_utils.h>
#include "Model.h"
#include <atomic>
#include <memory>
#include <limits>

using Model=silver_generated::Model;

class Processor final : public juce::AudioProcessor {
    static juce::AudioChannelSet layout(int n) {
        return n==1?juce::AudioChannelSet::mono():juce::AudioChannelSet::stereo();
    }
    static juce::String id(int c) {return "control"+juce::String(c+1);}
    static juce::AudioProcessorValueTreeState::ParameterLayout parameters() {
        juce::AudioProcessorValueTreeState::ParameterLayout result;
        for(int c=0;c<Model::controls;++c)
            result.add(std::make_unique<juce::AudioParameterFloat>(
                juce::ParameterID{id(c),1},"Control "+juce::String(c+1),
                juce::NormalisableRange<float>(0.0f,1.0f),0.5f));
        return result;
    }
    Model model;
    std::atomic<bool> active{false};
    juce::AudioProcessorValueTreeState state;
    std::array<std::atomic<float>*,Model::controls> values{};
public:
    Processor():AudioProcessor(BusesProperties()
        .withInput("Input",layout(Model::inputs),true)
        .withOutput("Output",layout(Model::outputs),true)),
        state(*this,nullptr,"SilverModelState",parameters()) {
        for(int c=0;c<Model::controls;++c) values[c]=state.getRawParameterValue(id(c));
    }
    const juce::String getName() const override {return "@NAME@";}
    bool acceptsMidi() const override {return false;}
    bool producesMidi() const override {return false;}
    bool isMidiEffect() const override {return false;}
    double getTailLengthSeconds() const override {return supported()?Model::tailSeconds:0.0;} // FIR/IIR estimated decay; neural tail not characterized
    int getNumPrograms() override {return 1;}
    int getCurrentProgram() override {return 0;}
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override {return {};}
    void changeProgramName(int,const juce::String&) override {}
    bool isBusesLayoutSupported(const BusesLayout& b) const override {
        return b.getMainInputChannelSet()==layout(Model::inputs)
            && b.getMainOutputChannelSet()==layout(Model::outputs);
    }
    void prepareToPlay(double sr,int) override {
        model.reset();
        setLatencySamples(Model::supportsSampleRate(sr)?Model::latencySamples:0);
        active.store(Model::supportsSampleRate(sr),std::memory_order_relaxed);
    }
    void releaseResources() override {active.store(false,std::memory_order_relaxed);}
    void reset() override {model.reset();}
    bool supported() const {return active.load(std::memory_order_relaxed);}
    void processBlock(juce::AudioBuffer<float>& buffer,juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals guard;
        midi.clear();
        if(buffer.getNumChannels()<juce::jmax(Model::inputs,Model::outputs)) {
            buffer.clear(); return;
        }
        if(!supported()) {
            // Unsupported rates: explicitly pass dry audio, clear unmatched outputs.
            for(int c=Model::inputs;c<Model::outputs;++c) buffer.clear(c,0,buffer.getNumSamples());
            return;
        }
        Model::Controls p{};
        for(int c=0;c<Model::controls;++c) {
            const float v=values[c]->load(std::memory_order_relaxed);
            p[c]=std::isfinite(v)?juce::jlimit(0.0f,1.0f,v):0.5f;
        }
        for(int i=0;i<buffer.getNumSamples();++i) {
            Model::Input x{};
            for(int c=0;c<Model::inputs;++c) x[c]=buffer.getSample(c,i);
            const auto y=model.process(x,p);
            for(int c=0;c<Model::outputs;++c) {
                const double v=y[c];
                buffer.setSample(c,i,std::isfinite(v)&&std::abs(v)<=std::numeric_limits<float>::max()?static_cast<float>(v):0.0f);
            }
        }
    }
    bool hasEditor() const override {return true;}
    juce::AudioProcessorEditor* createEditor() override;
    void getStateInformation(juce::MemoryBlock& dest) override {
        if(auto xml=state.copyState().createXml()) copyXmlToBinary(*xml,dest);
    }
    void setStateInformation(const void* data,int size) override {
        if(auto xml=getXmlFromBinary(data,size))
            if(xml->hasTagName(state.state.getType().toString()))
                state.replaceState(juce::ValueTree::fromXml(*xml));
    }
    juce::AudioProcessorValueTreeState& getState() {return state;}
};

class Editor final : public juce::AudioProcessorEditor,private juce::Timer {
    Processor& owner;
    juce::Label title,status;
    std::array<juce::Slider,Model::controls> sliders;
    std::array<juce::Label,Model::controls> labels;
    std::array<std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment>,Model::controls> attachments;
    void timerCallback() override {
        status.setText(owner.supported()?"Model active - "+juce::String(Model::sampleRate)+" Hz":
            "Dry bypass - requires "+juce::String(Model::sampleRate)+" Hz",juce::dontSendNotification);
    }
public:
    explicit Editor(Processor& p):AudioProcessorEditor(p),owner(p) {
        title.setText("@NAME@",juce::dontSendNotification);
        title.setFont(juce::Font(juce::FontOptions(20.0f)));
        addAndMakeVisible(title); addAndMakeVisible(status);
        for(int c=0;c<Model::controls;++c) {
            labels[c].setText("Control "+juce::String(c+1),juce::dontSendNotification);
            sliders[c].setSliderStyle(juce::Slider::LinearHorizontal);
            sliders[c].setTextBoxStyle(juce::Slider::TextBoxRight,false,80,24);
            addAndMakeVisible(labels[c]); addAndMakeVisible(sliders[c]);
            attachments[c]=std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
                p.getState(),"control"+juce::String(c+1),sliders[c]);
        }
        setSize(420,130+Model::controls*48);
        timerCallback(); startTimerHz(4);
    }
    ~Editor() override {stopTimer();}
    void paint(juce::Graphics& g) override {g.fillAll(juce::Colour(0xff202630));}
    void resized() override {
        auto r=getLocalBounds().reduced(16);
        title.setBounds(r.removeFromTop(32)); status.setBounds(r.removeFromTop(40));
        for(int c=0;c<Model::controls;++c) {
            auto row=r.removeFromTop(48);
            labels[c].setBounds(row.removeFromLeft(100)); sliders[c].setBounds(row);
        }
    }
};
juce::AudioProcessorEditor* Processor::createEditor() {return new Editor(*this);}
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {return new Processor();}
'''

WORKFLOW = """name: Build generated VST3
on: [push, workflow_dispatch]
jobs:
  build:
    runs-on: windows-2022
    steps:
      - uses: actions/checkout@v4
      - run: cmake -S . -B build -A x64
      - run: cmake --build build --config Release --target SilverGenerated_VST3 --parallel 2
      - uses: actions/upload-artifact@v4
        with:
          name: SilverGenerated-Windows-x64
          path: build/SilverGenerated_artefacts/Release/VST3/
          if-no-files-found: error
"""

def create_project(report,folder,name,code,kind=None):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,47}",name) or name.endswith(" "):
        raise ValueError("Use a simple original product name")
    if not re.fullmatch(r"[A-Z][A-Za-z0-9]{3}",code):
        raise ValueError("Choose a unique four-character plugin code starting with uppercase")
    header=generate(report,kind)
    folder=Path(folder)
    if folder.exists(): raise FileExistsError("Destination must not exist")
    files={"CMakeLists.txt":CMAKE.replace("@NAME@",name).replace("@CODE@",code),
           "Source/PluginProcessor.cpp":PROCESSOR.replace("@NAME@",name),
           "Source/Model.h":header,
           ".github/workflows/windows.yml":WORKFLOW,
           ".gitignore":"build/\n.vs/\n",
           "README.md":f"""# {name}

Prototype independent Silver model plugin. Build with Visual Studio 2022:
```
cmake -S . -B build -A x64
cmake --build build --config Release --target SilverGenerated_VST3
```
Trained rate: {report["sample_rate"]} Hz. Other rates pass dry audio (unmatched outputs are cleared).
Exact trained input/output layout only. Controls are normalized and generic, in training order;
dynamic automation has not been characterized. No Python or reference VST3 needed at runtime.
The model reports its explicit causal latency at the trained rate; at other rates dry bypass has zero latency. Linear filters report an estimated decay tail; neural tail is not characterized.
Review JUCE licensing and your authorization to model/distribute the reference behavior.
Choose a distinct product name and plugin code for each different generated plugin.
"""}
    folder.mkdir(parents=True)
    for relative,content in files.items():
        path=folder/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(content,encoding="utf-8")
    return folder

def main():
    p=argparse.ArgumentParser()
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--code",required=True)
    p.add_argument("--kind",choices=("fir","delayed_fir","hybrid_fir_iir","nonlinear_residual","mlp","temporal_mlp","conditioned_temporal_mlp"))
    a=p.parse_args()
    create_project(json.loads(a.report.read_text(encoding="utf-8")),a.output,a.name,a.code,a.kind)

if __name__=="__main__": main()
