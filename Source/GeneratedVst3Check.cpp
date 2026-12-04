#include <juce_audio_utils/juce_audio_utils.h>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <algorithm>
#include <stdexcept>

// Fixture format: case count; for each case rate, block size, frame count,
// input/output channel counts, control count, expected latency, control values; then input/output rows.
static void require(bool ok,const char* msg) {if(!ok) throw std::runtime_error(msg);}
static juce::AudioChannelSet channels(int n) {
    return n==1?juce::AudioChannelSet::mono():juce::AudioChannelSet::stereo();
}
int main(int argc,char** argv) {
    try {
        require(argc==3||argc==4,"Usage: SilverVst3Check plugin.vst3 fixture.txt [capture-job-folder]");
        juce::ScopedJuceInitialiser_GUI init;
        juce::AudioPluginFormatManager formats;
        formats.addDefaultFormats();
        const auto file=juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[1]));
        juce::OwnedArray<juce::PluginDescription> descriptions;
        for(auto* f:formats.getFormats())
            if(f->getName()=="VST3") f->findAllTypesForFile(descriptions,file.getFullPathName());
        require(descriptions.size()==1,"Expected exactly one VST3 component");
        std::ifstream fixture(argv[2]);
        int cases=0;
        require(bool(fixture>>cases)&&cases>0&&cases<=100,"Invalid case count");
        std::cout<<std::setprecision(10);
        double worst=0;
        for(int k=0;k<cases;++k) {
            int sr=0,block=0,n=0,ni=0,no=0,nc=0,latency=0;
            require(bool(fixture>>sr>>block>>n>>ni>>no>>nc>>latency),"Invalid case header");
            require((sr==44100||sr==48000||sr==96000)&&block>=1&&block<=4096&&n>=1&&n<=1000000
                &&ni>=1&&ni<=2&&no>=1&&no<=2&&nc>=0&&nc<=2&&latency>=0&&latency<=16,"Unsupported fixture dimensions");
            std::vector<float> positions(nc);
            for(auto& p:positions) require(bool(fixture>>p)&&std::isfinite(p)&&p>=0&&p<=1,"Invalid control value");
            juce::AudioBuffer<float> input(ni,n),expected(no,n);
            for(int i=0;i<n;++i) {
                for(int c=0;c<ni;++c) {float x=0;require(bool(fixture>>x)&&std::isfinite(x),"Invalid input");input.setSample(c,i,x);}
                for(int c=0;c<no;++c) {float x=0;require(bool(fixture>>x)&&std::isfinite(x),"Invalid expected output");expected.setSample(c,i,x);}
            }
            juce::String error;
            auto plugin=formats.createPluginInstance(*descriptions[0],sr,block,error);
            if(!plugin) throw std::runtime_error(error.toStdString());
            auto layout=plugin->getBusesLayout();
            require(layout.inputBuses.size()==1&&layout.outputBuses.size()==1,"Unexpected bus count");
            layout.inputBuses.set(0,channels(ni));layout.outputBuses.set(0,channels(no));
            require(plugin->setBusesLayout(layout),"Cannot configure trained layout");
            plugin->setNonRealtime(true);
            plugin->prepareToPlay(sr,block);
            require(plugin->getLatencySamples()==latency,"Unexpected latency");
            std::vector<juce::AudioProcessorParameter*> controls;
            for(int c=0;c<nc;++c) {
                const auto name="Control "+juce::String(c+1);
                juce::AudioProcessorParameter* match=nullptr;
                for(auto* p:plugin->getParameters()) if(p->getName(128)==name) {
                    require(match==nullptr,"Ambiguous control");
                    match=p;
                }
                require(match&&match->isAutomatable(),"Missing automatable control");
                controls.push_back(match);
                match->setValueNotifyingHost(positions[c]);
            }
            // Deliver queued VST3 parameter changes to the processor before saving.
            juce::AudioBuffer<float> flush(std::max(ni,no),block);
            juce::MidiBuffer flushMidi;
            flush.clear(); plugin->processBlock(flush,flushMidi);
            // Exercise state round trip before rendering; parameters must survive serialization.
            juce::MemoryBlock state;
            plugin->getStateInformation(state);
            require(state.getSize()>0,"Empty plugin state");
            for(int c=0;c<nc;++c) controls[c]->setValueNotifyingHost(positions[c]>.5f?0.f:1.f);
            flush.clear(); flushMidi.clear(); plugin->processBlock(flush,flushMidi);
            plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            for(int c=0;c<nc;++c) require(std::abs(controls[c]->getValue()-positions[c])<1e-5f,"Control state round trip failed");
            if(k==0 && argc==4) {
                const auto jobFolder=juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[3]));
                require(jobFolder.createDirectory().wasOk(),"Cannot create capture fixture directory");
                juce::PluginDescription description;plugin->fillInPluginDescription(description);
                require(description.createXml()->writeTo(jobFolder.getChildFile("plugin.xml")),"Cannot write plugin description");
                require(jobFolder.getChildFile("state.bin").replaceWithData(state.getData(),state.getSize()),"Cannot write state");
                auto* job=new juce::DynamicObject();
                job->setProperty("schema_version",1);job->setProperty("sample_rate",sr);
                job->setProperty("inputs",ni);job->setProperty("outputs",no);
                job->setProperty("a",-1);job->setProperty("b",-1);
                juce::Array<juce::var> values;
                for(auto* p:plugin->getParameters()) {
                    auto* row=new juce::DynamicObject();
                    auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(p);
                    row->setProperty("id",hosted?hosted->getParameterID():juce::String());
                    row->setProperty("normalized",double(p->getValue()));
                    values.add(juce::var(row));
                }
                job->setProperty("parameters",juce::var(values));
                require(jobFolder.getChildFile("job.json").replaceWithText(juce::JSON::toString(juce::var(job))),"Cannot write job");
            }
            plugin->reset();
            juce::MidiBuffer midi;
            juce::AudioBuffer<float> buffer(std::max(ni,no),block);
            double maxError=0,squared=0,reference=0;
            for(int start=0;start<n;start+=block) {
                const int size=std::min(block,n-start);
                buffer.setSize(std::max(ni,no),size,false,false,true);
                buffer.clear(); midi.clear();
                for(int c=0;c<ni;++c) buffer.copyFrom(c,0,input,c,start,size);
                plugin->processBlock(buffer,midi);
                require(plugin->getLatencySamples()==latency,"Latency changed");
                for(int c=0;c<no;++c)
                    for(int i=0;i<size;++i) {
                        const double y=buffer.getSample(c,i),ref=expected.getSample(c,start+i);
                        require(std::isfinite(y),"Nonfinite plugin output");
                        const double e=std::abs(y-ref);
                        maxError=std::max(maxError,e);squared+=e*e;reference+=ref*ref;
                    }
            }
            plugin->releaseResources();
            std::cout<<"case="<<k<<" rate="<<sr<<" block="<<block<<" frames="<<n
                     <<" max_abs="<<maxError<<" rmse="<<std::sqrt(squared/(n*no))
                     <<" esr="<<(reference>0?squared/reference:0)<<std::endl;
            worst=std::max(worst,maxError);
            require(maxError<=2e-5,"Plugin output does not match expected samples");
        }
        std::string trailing;require(!(fixture>>trailing),"Unexpected trailing fixture data");
        std::cout<<"PASS cases="<<cases<<" max_abs="<<worst<<std::endl;
        return 0;
    } catch(const std::exception& e) {std::cerr<<"FAIL: "<<e.what()<<std::endl;return 1;}
}
