#pragma once
#include <juce_audio_utils/juce_audio_utils.h>
#include <cmath>
#include <algorithm>
#include <vector>

namespace silver {
inline bool writeFloatWav(const juce::File& file,const juce::AudioBuffer<float>& audio,int sr) {
    const int channels=audio.getNumChannels(), frames=audio.getNumSamples();
    const int bytes=frames*channels*4;
    juce::MemoryOutputStream out;
    out.write("RIFF",4); out.writeInt(48+bytes); out.write("WAVE",4);
    out.write("fmt ",4); out.writeInt(16); out.writeShort(3); // IEEE float
    out.writeShort(static_cast<short>(channels)); out.writeInt(sr);
    out.writeInt(sr*channels*4); out.writeShort(static_cast<short>(channels*4)); out.writeShort(32);
    out.write("fact",4); out.writeInt(4); out.writeInt(frames);
    out.write("data",4); out.writeInt(bytes);
    for(int i=0;i<frames;++i)
        for(int c=0;c<channels;++c)
            if(!out.writeFloat(audio.getSample(c,i))) return false;
    return out.getDataSize()==static_cast<size_t>(56+bytes) && file.replaceWithData(out.getData(),out.getDataSize());
}

inline juce::String captureDataset(juce::AudioPluginInstance& source,juce::AudioPluginFormatManager& formats,
                                   const juce::File& parent,int sr,int selected=-1,float position=0,
                                   const juce::String& folderName="Silver-audio-dataset",bool* success=nullptr) {
    if(success) *success=false;
    constexpr int block=512;
    const int inputs=source.getTotalNumInputChannels(), outputs=source.getTotalNumOutputChannels();
    if(inputs<1 || inputs>2 || outputs<1 || outputs>2) return "Dataset supports mono/stereo effects only.";
    if(sr!=44100 && sr!=48000 && sr!=96000) return "Unsupported sample rate.";
    juce::MemoryBlock state; source.getStateInformation(state);
    if(state.getSize()==0) return "Dataset requires restorable plugin state.";
    juce::PluginDescription desc; source.fillInPluginDescription(desc);
    const auto layout=source.getBusesLayout();
    struct Control {juce::String id; float value; int index;};
    std::vector<Control> controls;
    auto& params=source.getParameters();
    for(int i=0;i<params.size();++i) {
        auto* p=params[i];
        if(!p->isAutomatable() || p->isMetaParameter()) continue;
        const float v=p->getValue();
        if(!std::isfinite(v)||v<0||v>1) return "Invalid parameter baseline.";
        auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(p);
        controls.push_back({hosted?hosted->getParameterID():juce::String(),v,i});
    }
    if(selected>=0) {
        if(selected>=params.size() || !std::isfinite(position) || position<0 || position>1 || params[selected]->isDiscrete() || params[selected]->isBoolean()) return "Select a continuous control.";
        auto it=std::find_if(controls.begin(),controls.end(),[&](const Control& c){return c.index==selected;});
        if(it==controls.end()) return "Selected control is not eligible.";
        it->value=position;
    }
    const int paramCount=params.size();
    const auto folder=parent.getNonexistentChildFile(folderName,"",true);
    if(folder.createDirectory().failed()) return "Cannot create dataset folder.";
    const int frames=4*sr;
    juce::Array<juce::var> clips, settings;
    for(const auto& p:controls) {
        auto* row=new juce::DynamicObject();
        row->setProperty("index",p.index); row->setProperty("id",p.id); row->setProperty("normalized",double(p.value));
        settings.add(juce::var(row));
    }
    const auto manifest=[&](const juce::String& status,const juce::String& error) {
        auto* root=new juce::DynamicObject();
        root->setProperty("schema_version",1);
        root->setProperty("plugin_identifier",desc.createIdentifierString());
        root->setProperty("plugin_version",desc.version);
        root->setProperty("sample_rate",sr); root->setProperty("block_size",block);
        root->setProperty("input_channels",inputs); root->setProperty("output_channels",outputs);
        root->setProperty("warmup_frames",sr); root->setProperty("frames_per_clip",frames);
        root->setProperty("alignment","reported_latency_removed");
        root->setProperty("parameter_mode","fixed_snapshot");
        root->setProperty("parameters",juce::var(settings)); root->setProperty("clips",juce::var(clips));
        root->setProperty("status",status); root->setProperty("error",error);
        return folder.getChildFile("manifest.json").replaceWithText(juce::JSON::toString(juce::var(root)));
    };
    const auto fail=[&](const juce::String& error) {
        const bool ok=manifest("incomplete",error);
        return "Dataset incomplete: "+error+"\n"+folder.getFullPathName()+(ok?"":"\nManifest update failed.");
    };
    if(!manifest("in_progress",{})) return "Cannot write dataset manifest.";
    const auto verify=[&](juce::AudioPluginInstance& p) {
        if(p.getTotalNumInputChannels()!=inputs || p.getTotalNumOutputChannels()!=outputs || p.getParameters().size()!=paramCount) return false;
        for(const auto& c:controls) {
            auto* q=p.getParameters()[c.index];
            auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(q);
            const auto id=hosted?hosted->getParameterID():juce::String();
            if(id!=c.id || !std::isfinite(q->getValue()) || std::abs(q->getValue()-c.value)>1e-4f) return false;
        }
        return true;
    };
    for(int trial=0;trial<6;++trial) {
        juce::String error;
        auto target=formats.createPluginInstance(desc,sr,block,error);
        if(!target) return fail("Cannot create measurement instance: "+error);
        if(!target->setBusesLayout(layout)) return fail("Cannot replicate bus layout.");
        target->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        target->setNonRealtime(true); target->prepareToPlay(sr,block); target->reset();
        if(selected>=0) {
            if(target->getParameters().size()!=paramCount) {target->releaseResources(); return fail("Parameter count changed.");}
            const auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(target->getParameters()[selected]);
            const auto it=std::find_if(controls.begin(),controls.end(),[&](const Control& c){return c.index==selected;});
            if(!hosted || hosted->getParameterID()!=it->id) {target->releaseResources(); return fail("Control identity changed.");}
            target->getParameters()[selected]->setValueNotifyingHost(position);
        }
        const int latency=target->getLatencySamples();
        bool valid=latency>=0 && latency<=5*sr && verify(*target);
        if(!valid) {target->releaseResources(); return fail("Invalid latency or parameter readback.");}
        juce::AudioBuffer<float> dry(inputs,frames), wet(outputs,frames), audio(std::max(inputs,outputs),block);
        dry.clear(); wet.clear();
        const int seed=14021+trial*7919;
        for(int c=0;c<inputs;++c) {
            juce::Random rng(seed+c*101);
            double filtered=0, phase=0;
            const double p1=rng.nextDouble()*juce::MathConstants<double>::twoPi;
            const double p2=rng.nextDouble()*juce::MathConstants<double>::twoPi;
            for(int i=0;i<frames;++i) {
                const double t=double(i)/sr;
                const double env=std::pow(10.0,(-32.0+26.0*(0.5+0.5*std::sin(2.0*t+p1)))/20.0);
                const double noise=2*rng.nextDouble()-1;
                filtered=.92*filtered+.08*noise;
                const double freq=trial==2?30*std::pow(400.0,t/4.0): 73+trial*37+c*53;
                phase+=juce::MathConstants<double>::twoPi*freq/sr;
                double x=0;
                if(trial==0||trial==4) x=.55*noise+.45*std::sin(phase);
                else if(trial==1||trial==5) x=.5*std::sin(phase)+.3*std::sin(phase*2.71+p1)+.2*std::sin(phase*5.13+p2);
                else if(trial==2) x=std::sin(phase);
                else x=(i/(sr/10)%3==0?1.0:.12)*(.7*std::sin(phase)+.3*filtered);
                dry.setSample(c,i,static_cast<float>(env*x));
            }
        }
        juce::MidiBuffer midi;
        const int count=((frames+latency+block-1)/block)*block;
        for(int start=0;start<count && valid;start+=block) {
            if(target->getTotalNumInputChannels()!=inputs || target->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
            audio.clear(); midi.clear();
            for(int c=0;c<inputs;++c) {
                const int n=std::max(0,std::min(block,frames-start));
                if(n>0) audio.copyFrom(c,0,dry,c,start,n);
            }
            target->processBlock(audio,midi);
            if(target->getLatencySamples()!=latency) {valid=false; break;}
            for(int c=0;c<outputs;++c)
                for(int i=0;i<block;++i) {
                    const float y=audio.getSample(c,i); const int aligned=start+i-latency;
                    if(!std::isfinite(y)) {valid=false; continue;}
                    if(aligned>=0 && aligned<frames) wet.setSample(c,aligned,y);
                }
        }
        valid=valid && verify(*target);
        target->releaseResources();
        if(!valid) return fail("Invalid audio, latency, layout or parameter drift.");
        const juce::String prefix="clip-"+juce::String(trial);
        const auto inName=prefix+"-input.wav",outName=prefix+"-output.wav";
        if(!writeFloatWav(folder.getChildFile(inName),dry,sr)||!writeFloatWav(folder.getChildFile(outName),wet,sr))
            return fail("Cannot write WAV pair.");
        auto* row=new juce::DynamicObject();
        row->setProperty("id",trial); row->setProperty("seed",seed);
        row->setProperty("split",trial<4?"train":"validation");
        row->setProperty("input",inName); row->setProperty("output",outName);
        row->setProperty("reported_latency_samples",latency);
        row->setProperty("stimulus",trial==0||trial==4?"noise_tone":trial==1||trial==5?"multitone":trial==2?"sweep":"bursts");
        clips.add(juce::var(row));
        if(!manifest("in_progress",{})) return "WAV saved, manifest update failed: "+folder.getFullPathName();
    }
    if(!manifest("complete",{})) return "WAV saved, final manifest update failed.";
    if(success) *success=true;
    return "Dataset complete: 6 paired float WAV clips (4 train, 2 validation).\n"+folder.getFullPathName();
}
inline juce::String captureConditionedDataset(juce::AudioPluginInstance& source,juce::AudioPluginFormatManager& formats,
                                          const juce::File& parent,int sr,int selected) {
    if(selected<0 || selected>=source.getParameters().size()) return "Select a continuous parameter first.";
    auto* p=source.getParameters()[selected];
    auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(p);
    if(!hosted || !p->isAutomatable() || p->isMetaParameter() || p->isDiscrete() || p->isBoolean())
        return "Conditioned dataset requires a continuous automatable VST3 parameter.";
    const auto id=hosted->getParameterID();
    juce::PluginDescription desc; source.fillInPluginDescription(desc);
    const auto folder=parent.getNonexistentChildFile("Silver-conditioned-dataset","",true);
    if(folder.createDirectory().failed()) return "Cannot create conditioned dataset folder.";
    juce::Array<juce::var> snapshots;
    const auto manifest=[&](const juce::String& status) {
        auto* root=new juce::DynamicObject();
        root->setProperty("schema_version",1); root->setProperty("status",status);
        root->setProperty("plugin_identifier",desc.createIdentifierString());
        root->setProperty("plugin_version",desc.version); root->setProperty("sample_rate",sr);
        root->setProperty("parameter_index",selected); root->setProperty("parameter_id",id);
        root->setProperty("snapshots",juce::var(snapshots));
        return folder.getChildFile("conditioned.json").replaceWithText(juce::JSON::toString(juce::var(root)));
    };
    if(!manifest("in_progress")) return "Cannot write conditioned manifest.";
    for(int k=0;k<5;++k) {
        const float position=float(k)/4.0f;
        const auto name="position-"+juce::String(k);
        bool success=false;
        const auto report=captureDataset(source,formats,folder,sr,selected,position,name,&success);
        if(!success) {manifest("incomplete"); return "Conditioned capture stopped:\n"+report;}
        auto* row=new juce::DynamicObject();
        row->setProperty("position",double(position)); row->setProperty("folder",name);
        row->setProperty("split",k%2==0?"train":"interpolation");
        snapshots.add(juce::var(row));
        if(!manifest("in_progress")) return "Cannot update conditioned manifest.";
    }
    if(!manifest("complete")) return "Cannot finalize conditioned manifest.";
    return "Conditioned dataset complete: 5 positions, 30 paired clips.\n"+folder.getFullPathName();
}
} // namespace silver
