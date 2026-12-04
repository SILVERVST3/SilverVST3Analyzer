#include "DatasetCapture.h"
#include <iostream>
#include <stdexcept>

static void require(bool ok,const char* text) {if(!ok) throw std::runtime_error(text);}
int main(int argc,char** argv) {
    if(argc!=2) {std::cerr<<"Usage: SilverDatasetWorker job-folder\n";return 2;}
    const auto folder=juce::File::getCurrentWorkingDirectory().getChildFile(juce::String::fromUTF8(argv[1]));
    const auto resultFile=folder.getChildFile("result.json");
    const auto result=[&](const juce::String& status,const juce::String& message) {
        auto* o=new juce::DynamicObject();
        o->setProperty("status",status);o->setProperty("message",message);
        return resultFile.replaceWithText(juce::JSON::toString(juce::var(o)));
    };
    try {
        juce::ScopedJuceInitialiser_GUI init;
        const auto job=juce::JSON::parse(folder.getChildFile("job.json").loadFileAsString());
        require(job.isObject() && int(job.getProperty("schema_version",0))==1,"Invalid job");
        const int sr=job.getProperty("sample_rate",0),ni=job.getProperty("inputs",0),no=job.getProperty("outputs",0);
        const int a=job.getProperty("a",-1),b=job.getProperty("b",-1);
        require((sr==44100||sr==48000||sr==96000)&&ni>=1&&ni<=2&&no>=1&&no<=2,"Invalid rate or layout");
        require(a>=-1&&b>=-1&&(b<0||(a>=0&&a!=b)),"Invalid control selection");
        auto xml=juce::XmlDocument::parse(folder.getChildFile("plugin.xml"));
        juce::PluginDescription desc;
        require(xml!=nullptr&&desc.loadFromXml(*xml)&&desc.pluginFormatName=="VST3","Invalid VST3 description");
        juce::MemoryBlock state;
        require(folder.getChildFile("state.bin").loadFileAsData(state)&&state.getSize()>0&&state.getSize()<=64*1024*1024,"Invalid state snapshot");
        juce::AudioPluginFormatManager formats;formats.addDefaultFormats();
        juce::String error;
        auto source=formats.createPluginInstance(desc,sr,512,error);
        if(!source) throw std::runtime_error(error.toStdString());
        auto layout=source->getBusesLayout();
        require(layout.inputBuses.size()==1&&layout.outputBuses.size()==1,"Beta supports single main input/output bus only");
        layout.inputBuses.set(0,ni==1?juce::AudioChannelSet::mono():juce::AudioChannelSet::stereo());
        layout.outputBuses.set(0,no==1?juce::AudioChannelSet::mono():juce::AudioChannelSet::stereo());
        require(source->setBusesLayout(layout),"Cannot restore bus layout");
        source->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        source->setNonRealtime(true);source->prepareToPlay(sr,512);source->reset();
        const auto expected=job.getProperty("parameters",{});
        require(expected.isArray()&&expected.getArray()->size()==source->getParameters().size(),"Parameter count mismatch");
        for(int i=0;i<source->getParameters().size();++i) {
            auto* p=source->getParameters()[i];const auto& v=expected.getArray()->getReference(i);
            auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(p);
            require(v.isObject()&&v.getProperty("id",{}).toString()==(hosted?hosted->getParameterID():juce::String()),"Parameter identity mismatch");
            if(p->isAutomatable()&&!p->isMetaParameter()) {
                const double wanted=v.getProperty("normalized",-1);
                require(std::isfinite(wanted)&&wanted>=0&&wanted<=1&&std::abs(p->getValue()-wanted)<=1e-4,"State parameter readback mismatch");
            }
        }
        // Dataset files are written inside the unique job directory. No original plugin files are modified.
        juce::String report;
        if(b>=0) report=silver::captureDualDataset(*source,formats,folder,sr,a,b);
        else if(a>=0) report=silver::captureConditionedDataset(*source,formats,folder,sr,a);
        else report=silver::captureDataset(*source,formats,folder,sr);
        source->releaseResources();
        const auto manifestFile=b>=0?folder.getChildFile("Silver-dual-dataset/dual.json"):
            a>=0?folder.getChildFile("Silver-conditioned-dataset/conditioned.json"):
                 folder.getChildFile("Silver-audio-dataset/manifest.json");
        const auto manifest=juce::JSON::parse(manifestFile.loadFileAsString());
        require(manifest.getProperty("status",{}).toString()=="complete",report.toRawUTF8());
        return result("complete",report)?0:1;
    } catch(const std::exception& e) {
        result("failed",juce::String::fromUTF8(e.what()));return 1;
    }
}
