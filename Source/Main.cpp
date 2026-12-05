#include <juce_audio_utils/juce_audio_utils.h>
#include "DatasetCapture.h"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <limits>
#include <vector>
#include <algorithm>
#include <initializer_list>
#include <regex>
class Host final : public juce::Component, private juce::Timer {
    juce::AudioPluginFormatManager formats;
    std::unique_ptr<juce::AudioPluginInstance> plugin;
    std::unique_ptr<juce::AudioProcessorEditor> editor;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::TextButton open{"Open VST3"};
    juce::TextEditor info;
    juce::TextButton run{"Capture CSV"};
    juce::TextButton sweep{"Level Sweep"};
    juce::TextButton imd{"IMD Sweep"};
    juce::TextButton spectral{"Frequency Sweep"};
    juce::TextButton dynamic{"Dynamic Step"};
    juce::TextButton history{"Dynamic Probe"};
    juce::TextButton paramExport{"Export Parameters"}, paramSweep{"Parameter Sweep"}, paramBatch{"Map All"};
    juce::ComboBox parameter, parameterB;
    juce::TextButton interaction{"Interaction Test"};
    juce::TextButton dataset{"Build Dataset"}, conditioned{"Control Dataset"}, dual{"Dual Dataset"};
    juce::TextButton trainModel{"Train + Export"}, cancelModel{"Cancel Training"}, openModel{"Open Output"};
    juce::TextEditor pythonPath, modelName, modelCode;
    juce::File modelOutput, captureJob, captureDatasetFolder;
    std::unique_ptr<juce::ChildProcess> captureProcess;
    juce::TextButton cancelCapture{"Cancel Capture"};
    double captureStarted=0, captureLimit=0;
    std::unique_ptr<juce::ChildProcess> modelProcess;
    juce::ComboBox signal, rate;
    juce::Slider level;
    juce::Label levelLabel{"levelLabel","Peak dBFS"};
    std::unique_ptr<juce::FileChooser> saveChooser;
    void setJobBusy(bool busy) {
        for(auto* c:std::initializer_list<juce::Component*>{&open,&run,&sweep,&imd,&spectral,&dynamic,&history,&paramExport,&paramSweep,&paramBatch,&interaction,&dataset,&conditioned,&dual,&trainModel,&parameter,&parameterB,&rate})
            c->setEnabled(!busy);
        if(editor) editor->setEnabled(!busy);
    }
    void finishCapture(const juce::String& reason={}) {
        stopTimer();
        const auto exitCode=captureProcess?captureProcess->getExitCode():1;
        captureProcess.reset();
        const auto result=juce::JSON::parse(captureJob.getChildFile("result.json").loadFileAsString());
        const bool ok=reason.isEmpty() && exitCode==0 && result.getProperty("status",{}).toString()=="complete"
            && captureDatasetFolder.isDirectory();
        const bool removed=captureJob.getChildFile("state.bin").deleteFile();
        cancelCapture.setEnabled(false); setJobBusy(false);
        juce::String message=ok?"Dataset capture complete. Select this folder with Train + Export.":
            reason.isNotEmpty()?reason:"Capture worker failed or exited unexpectedly (code "+juce::String(exitCode)+").";
        message+="\n"+(ok?captureDatasetFolder:captureJob).getFullPathName();
        message+="\n"+result.getProperty("message",{}).toString();
        if(!removed) message+="\nWarning: temporary state.bin could not be removed; remove it manually.";
        if(!ok) {
            auto* status=new juce::DynamicObject();
            status->setProperty("status","incomplete");
            status->setProperty("message",message);
            captureJob.getChildFile("result.json").replaceWithText(juce::JSON::toString(juce::var(status)));
        }
        info.setText(message);
    }
    void stopCapture(const juce::String& reason) {
        if(captureProcess && captureProcess->kill() && captureProcess->waitForProcessToFinish(2000))
            finishCapture(reason);
        else info.setText("Worker termination failed; retry Cancel Capture.");
    }
    void startCapture(const juce::File& parent,int a=-1,int b=-1) {
        if(captureProcess || modelProcess || !plugin || !parent.isDirectory()) return;
        const auto layout=plugin->getBusesLayout();
        const int ni=plugin->getTotalNumInputChannels(),no=plugin->getTotalNumOutputChannels();
        if(layout.inputBuses.size()!=1||layout.outputBuses.size()!=1||ni<1||ni>2||no<1||no>2) {
            info.setText("Beta dataset capture supports a single mono/stereo input and output bus.");return;
        }
        if((a>=plugin->getParameters().size())||(b>=plugin->getParameters().size())||(b>=0&&(a<0||a==b))) {
            info.setText("Invalid parameter selection.");return;
        }
        const auto worker=juce::File::getSpecialLocation(juce::File::currentExecutableFile).getSiblingFile("SilverDatasetWorker.exe");
        if(!worker.existsAsFile()) {info.setText("SilverDatasetWorker.exe missing beside the Analyzer.");return;}
        juce::MemoryBlock state;plugin->getStateInformation(state);
        if(state.getSize()==0||state.getSize()>64*1024*1024) {info.setText("Cannot capture restorable plugin state.");return;}
        juce::PluginDescription desc;plugin->fillInPluginDescription(desc);
        captureJob=parent.getNonexistentChildFile("Silver-capture","",true);
        if(captureJob.createDirectory().failed()) {info.setText("Cannot create capture job.");return;}
        captureDatasetFolder=captureJob.getChildFile(b>=0?"Silver-dual-dataset":a>=0?"Silver-conditioned-dataset":"Silver-audio-dataset");
        auto* job=new juce::DynamicObject();
        job->setProperty("schema_version",1);job->setProperty("sample_rate",rate.getSelectedId()==2?44100:rate.getSelectedId()==3?96000:48000);
        job->setProperty("inputs",ni);job->setProperty("outputs",no);job->setProperty("a",a);job->setProperty("b",b);
        juce::Array<juce::var> params;
        for(auto* p:plugin->getParameters()) {
            auto* row=new juce::DynamicObject();
            row->setProperty("id",parameterId(*p));row->setProperty("normalized",double(p->getValue()));
            params.add(juce::var(row));
        }
        job->setProperty("parameters",juce::var(params));
        if(!captureJob.getChildFile("job.json").replaceWithText(juce::JSON::toString(juce::var(job)))
           || !desc.createXml()->writeTo(captureJob.getChildFile("plugin.xml"))
           || !captureJob.getChildFile("state.bin").replaceWithData(state.getData(),state.getSize())) {
            captureJob.getChildFile("state.bin").deleteFile();info.setText("Cannot write capture job.");return;
        }
        juce::StringArray args;args.add(worker.getFullPathName());args.add(captureJob.getFullPathName());
        auto process=std::make_unique<juce::ChildProcess>();
        if(!process->start(args,0)) {captureJob.getChildFile("state.bin").deleteFile();info.setText("Cannot start capture worker.");return;}
        captureProcess=std::move(process);captureStarted=juce::Time::getMillisecondCounterHiRes();
        captureLimit=(b>=0?30.0:a>=0?20.0:10.0)*60.0*1000.0;
        setJobBusy(true);cancelCapture.setEnabled(true);
        info.setText("Isolated dataset capture started.");startTimer(500);
    }
    void finishModel(bool cancelled) {
        stopTimer();
        const auto status=juce::JSON::parse(modelOutput.getChildFile("status.json").loadFileAsString());
        const auto code=modelProcess?modelProcess->getExitCode():1;
        modelProcess.reset();
        setJobBusy(false); cancelModel.setEnabled(false);
        openModel.setEnabled(modelOutput.isDirectory());
        const bool complete=!cancelled && code==0 && status.getProperty("status",{}).toString()=="complete"
            && modelOutput.getChildFile("Plugin/CMakeLists.txt").existsAsFile();
        juce::String report=cancelled?"Training cancelled. Partial files retained.":
            complete?"Training and project export complete (source only).":
            "Training failed or incomplete. Exit code: "+juce::String(code);
        report+="\n"+modelOutput.getFullPathName();
        if(complete) report+="\nValidation RMSE: "+status.getProperty("validation_rmse",{}).toString()
            +"\nValidation ESR: "+status.getProperty("validation_esr",{}).toString()
            +"\nModel: "+status.getProperty("model_kind",{}).toString()
            +"\nModel latency (samples): "+status.getProperty("model_latency_samples",{}).toString();
        if(complete && static_cast<bool>(status.getProperty("reference_peak_warning",false)))
            report+="\nWarning: reference peaks exceed 0 dBFS. Keep headroom in your DAW.";
        else if(!complete && !cancelled) report+="\n"+status.getProperty("error",{}).toString();
        info.setText(report);
    }
    void timerCallback() override {
        if(captureProcess) {
            if(!captureProcess->isRunning()) {finishCapture();return;}
            const double elapsed=juce::Time::getMillisecondCounterHiRes()-captureStarted;
            if(elapsed>=captureLimit) {stopCapture("Capture worker exceeded the job timeout.");return;}
            info.setText("Isolated dataset capture running: "+juce::String(elapsed/1000,1)+" s\n"+captureJob.getFullPathName());
            return;
        }
        if(!modelProcess) {stopTimer();return;}
        if(!modelProcess->isRunning()) {finishModel(false);return;}
        const auto status=juce::JSON::parse(modelOutput.getChildFile("status.json").loadFileAsString());
        info.setText("Model pipeline: "+status.getProperty("stage","starting").toString()
                     +"\n"+modelOutput.getFullPathName()+"\nTraining runs in a separate process.");
    }
    void startModel(const juce::File& folder) {
        if(modelProcess || captureProcess || !folder.isDirectory()) return;
        const auto script=juce::File::getSpecialLocation(juce::File::currentExecutableFile)
            .getSiblingFile("Python").getChildFile("pipeline.py");
        if(!script.existsAsFile()) {info.setText("Python/pipeline.py missing beside the executable.");return;}
        const auto python=pythonPath.getText().trim(), name=modelName.getText().trim(), code=modelCode.getText().trim();
        if(python.isEmpty()||name.isEmpty()||code.isEmpty()) {info.setText("Enter Python executable, product name and unique four-character plugin code.");return;}
        if(!std::regex_match(name.toStdString(),std::regex("[A-Za-z][A-Za-z0-9 _-]{0,47}"))) {
            info.setText("Invalid product name: use 1-48 ASCII letters, digits, spaces, hyphens or underscores, starting with a letter.");return;
        }
        if(!std::regex_match(code.toStdString(),std::regex("[A-Z][A-Za-z0-9]{3}"))) {
            info.setText("Invalid plugin code: four alphanumeric characters, first uppercase (e.g. Sm01).");return;
        }
        modelOutput=folder.getParentDirectory().getNonexistentChildFile("Silver-model","",true);
        juce::StringArray args;
        args.add(python); args.add(script.getFullPathName());
        args.add("--dataset"); args.add(folder.getFullPathName());
        args.add("--output"); args.add(modelOutput.getFullPathName());
        args.add("--name"); args.add(name);
        args.add("--code"); args.add(code);
        auto process=std::make_unique<juce::ChildProcess>();
        if(!process->start(args,0)) {info.setText("Could not launch Python. Choose an installed python.exe with NumPy.");return;}
        modelProcess=std::move(process);
        setJobBusy(true); cancelModel.setEnabled(true); openModel.setEnabled(false);
        info.setText("Starting training pipeline...");
        startTimer(500);
    }
    static juce::String parameterId(juce::AudioProcessorParameter& p) {
        if(auto* hosted=dynamic_cast<juce::HostedAudioProcessorParameter*>(&p)) return hosted->getParameterID();
        return {};
    }
    void refreshParameters() {
        parameter.clear(juce::dontSendNotification); parameterB.clear(juce::dontSendNotification);
        if(!plugin) return;
        auto& params=plugin->getParameters();
        for(int i=0;i<params.size();++i)
            if(params[i]->isAutomatable() && !params[i]->isMetaParameter()) {
                const auto label=juce::String(i)+": "+params[i]->getName(128);
                parameter.addItem(label,i+1); parameterB.addItem(label,i+1);
            }
    }
    bool exportParameters(const juce::File& file) {
        if(!plugin) return false;
        juce::Array<juce::var> rows;
        auto& params=plugin->getParameters();
        for(int i=0;i<params.size();++i) {
            auto& p=*params[i];
            auto* row=new juce::DynamicObject();
            row->setProperty("index",i);
            row->setProperty("id",parameterId(p));
            row->setProperty("name",p.getName(128));
            row->setProperty("unit",p.getLabel());
            row->setProperty("normalized",double(p.getValue()));
            row->setProperty("default_normalized",double(p.getDefaultValue()));
            row->setProperty("display",p.getCurrentValueAsText());
            row->setProperty("steps",p.getNumSteps());
            row->setProperty("discrete",p.isDiscrete());
            row->setProperty("boolean",p.isBoolean());
            row->setProperty("automatable",p.isAutomatable());
            row->setProperty("meta",p.isMetaParameter());
            rows.add(juce::var(row));
        }
        auto* root=new juce::DynamicObject();
        root->setProperty("schema_version",1);
        root->setProperty("plugin",plugin->getName());
        juce::PluginDescription desc; plugin->fillInPluginDescription(desc);
        root->setProperty("manufacturer",desc.manufacturerName);
        root->setProperty("plugin_version",desc.version);
        root->setProperty("plugin_identifier",desc.createIdentifierString());
        root->setProperty("parameters",juce::var(rows));
        const bool ok=file.replaceWithText(juce::JSON::toString(juce::var(root)));
        info.setText(juce::String(ok?"Parameter inventory saved: ":"Cannot write inventory: ")+file.getFullPathName());
        return ok;
    }
    bool captureParameter(const juce::File& file, int index) {
        if(!plugin || index<0 || index>=plugin->getParameters().size()) return false;
        auto* p=plugin->getParameters()[index];
        if(!p->isAutomatable() || p->isMetaParameter()) {info.setText("Select an automatable non-meta parameter."); return false;}
        const auto id=parameterId(*p);
        const float original=p->getValue();
        if(!std::isfinite(original)) {info.setText("Invalid initial parameter value."); return false;}
        const int steps=p->getNumSteps();
        const bool discrete=p->isDiscrete() || p->isBoolean();
        std::vector<float> values;
        if(discrete && steps>=2 && steps<=16) {
            for(int k=0;k<steps;++k) values.push_back(float(k)/float(steps-1));
        } else {
            for(int k=0;k<=4;++k) {
                float v=float(k)/4.0f;
                if(discrete && steps>1) v=static_cast<float>(std::round(double(v)*(steps-1))/(steps-1));
                values.push_back(v);
            }
        }
        values.push_back(original);
        std::sort(values.begin(),values.end());
        values.erase(std::unique(values.begin(),values.end(),[](float a,float b){return std::abs(a-b)<1e-6f;}),values.end());
        const int sr=rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {info.setText("Parameter sweep supports mono/stereo effects only."); return false;}
        juce::MemoryBlock state; plugin->getStateInformation(state);
        if(state.getSize()==0) {info.setText("Parameter sweep requires a restorable plugin state."); return false;}
        std::vector<float> baseline;
        std::vector<bool> verifyBaseline;
        for(auto* control:plugin->getParameters()) {
            if(!std::isfinite(control->getValue())) {info.setText("Invalid baseline value."); return false;}
            baseline.push_back(control->getValue());
            verifyBaseline.push_back(control->isAutomatable() && !control->isMetaParameter());
        }
        const auto matchesBaseline=[&] {
            auto& controls=plugin->getParameters();
            if(static_cast<size_t>(controls.size())!=baseline.size()) return false;
            for(int i=0;i<controls.size();++i)
                if(verifyBaseline[static_cast<size_t>(i)] && (!std::isfinite(controls[i]->getValue()) || std::abs(controls[i]->getValue()-baseline[static_cast<size_t>(i)])>1e-4f)) return false;
            return true;
        };
        const bool previousOffline=plugin->isNonRealtime();
        const double previousRate=plugin->getSampleRate();
        const int previousBlock=plugin->getBlockSize();
        auto restore=[&] {
            plugin->releaseResources();
            plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            plugin->setNonRealtime(previousOffline);
            plugin->prepareToPlay(previousRate>0?previousRate:48000.0,previousBlock>0?previousBlock:512);
            plugin->reset();
        };
        juce::Array<juce::var> rows;
        const int count=((sr*2+block-1)/block)*block, window=sr/2;
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        bool valid=true;
        for(float v:values) {
            if(!valid) break;
            for(int hz:{100,1000,10000}) {
                if(!valid) break;
                for(int dB:{-36,-12}) {
                    plugin->releaseResources();
                    plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
                    plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
                    if(!matchesBaseline()) {valid=false; break;}
                    auto& params=plugin->getParameters();
                    if(index>=params.size() || parameterId(*params[index])!=id) {valid=false; break;}
                    auto* current=params[index];
                    current->setValueNotifyingHost(v);
                    if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
                    const int latency=plugin->getLatencySamples();
                    const double amp=std::pow(10.0,dB/20.0);
                    double ss[2]{},cc[2]{},power[2]{},dc[2]{};
                    for(int start=0;start<count && valid;start+=block) {
                        if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
                        audio.clear(); midi.clear();
                        for(int i=0;i<block;++i) {
                            const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*hz*(start+i)/sr));
                            for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                        }
                        plugin->processBlock(audio,midi);
                        for(int i=0;i<block;++i) {
                            const int n=start+i;
                            const double angle=juce::MathConstants<double>::twoPi*hz*n/sr;
                            for(int c=0;c<outputs;++c) {
                                const double y=audio.getSample(c,i);
                                if(!std::isfinite(y)) {valid=false; continue;}
                                if(n<count-window) continue;
                                ss[c]+=y*std::sin(angle); cc[c]+=y*std::cos(angle); power[c]+=y*y; dc[c]+=y;
                            }
                        }
                    }
                    if(!valid || plugin->getLatencySamples()!=latency || !std::isfinite(current->getValue())) {valid=false; break;}
                    for(int c=0;c<outputs;++c) {
                        const double a=2*std::hypot(ss[c],cc[c])/window;
                        const double mean=dc[c]/window, ms=power[c]/window, fundamental=a*a/2;
                        auto* row=new juce::DynamicObject();
                        row->setProperty("requested_normalized",double(v));
                        row->setProperty("observed_normalized",double(current->getValue()));
                        row->setProperty("display",current->getCurrentValueAsText());
                        row->setProperty("frequency_hz",hz);
                        row->setProperty("input_peak_dbfs",dB);
                        row->setProperty("output_channel",c);
                        row->setProperty("latency_samples",latency);
                        row->setProperty("output_rms",std::sqrt(ms));
                        if(a>1e-12) {
                            row->setProperty("fundamental_gain_db",20*std::log10(a/amp));
                            row->setProperty("thdn_percent",100*std::sqrt(std::max(0.0,ms-mean*mean-fundamental)/fundamental));
                        } else {
                            row->setProperty("fundamental_gain_db",juce::var());
                            row->setProperty("thdn_percent",juce::var());
                        }
                        rows.add(juce::var(row));
                    }
                }
            }
        }
        restore();
        if(!matchesBaseline()) {info.setText("Parameter state readback failed after restoration."); return false;}
        if(!valid) {info.setText("Parameter sweep aborted: invalid samples, latency or layout changed."); return false;}
        auto* root=new juce::DynamicObject();
        root->setProperty("schema_version",1);
        root->setProperty("plugin",plugin->getName());
        juce::PluginDescription desc; plugin->fillInPluginDescription(desc);
        root->setProperty("plugin_identifier",desc.createIdentifierString());
        root->setProperty("plugin_version",desc.version);
        root->setProperty("parameter_index",index);
        root->setProperty("parameter_id",id);
        root->setProperty("original_normalized",double(original));
        root->setProperty("sample_rate",sr);
        juce::Array<juce::var> baselineValues;
        for(float v:baseline) baselineValues.add(juce::var(double(v)));
        root->setProperty("baseline_normalized",juce::var(baselineValues));
        root->setProperty("rows",juce::var(rows));
        const bool ok=file.replaceWithText(juce::JSON::toString(juce::var(root)));
        info.setText(juce::String(ok?"Parameter sweep saved: ":"Cannot write parameter sweep: ")+file.getFullPathName());
        return ok;
    }
    void captureInteraction(const juce::File& file,int ia,int ib) {
        if(!plugin || ia<0 || ib<0 || ia==ib || ia>=plugin->getParameters().size() || ib>=plugin->getParameters().size()) {
            info.setText("Select two distinct controls."); return;
        }
        const auto eligible=[](juce::AudioProcessorParameter* p){return p->isAutomatable() && !p->isMetaParameter();};
        auto& originalParams=plugin->getParameters();
        if(!eligible(originalParams[ia]) || !eligible(originalParams[ib])) {info.setText("Select eligible controls."); return;}
        const int sr=rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(),outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {info.setText("Interaction supports mono/stereo effects only."); return;}
        juce::MemoryBlock state; plugin->getStateInformation(state);
        if(state.getSize()==0) {info.setText("Restorable state required."); return;}
        std::vector<float> baseline;
        std::vector<bool> verify;
        juce::StringArray ids;
        for(auto* p:originalParams) {
            const float v=p->getValue();
            if(!std::isfinite(v) || v<0 || v>1) {info.setText("Invalid initial parameter value."); return;}
            baseline.push_back(v); verify.push_back(eligible(p)); ids.add(parameterId(*p));
        }
        const auto check=[&](int a,int b,bool changed) {
            auto& ps=plugin->getParameters();
            if(ps.size()!=ids.size()) return false;
            for(int i=0;i<ps.size();++i) {
                if(parameterId(*ps[i])!=ids[i]) return false;
                if(!verify[static_cast<size_t>(i)]) continue;
                const double target=changed && i==ia ? a : changed && i==ib ? b : baseline[static_cast<size_t>(i)];
                const double value=ps[i]->getValue();
                if(!std::isfinite(value) || std::abs(value-target)>1e-4) return false;
            }
            return true;
        };
        const bool previousOffline=plugin->isNonRealtime();
        const double previousRate=plugin->getSampleRate();
        const int previousBlock=plugin->getBlockSize();
        const auto restore=[&] {
            plugin->releaseResources();
            plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            plugin->setNonRealtime(previousOffline);
            plugin->prepareToPlay(previousRate>0?previousRate:48000.0,previousBlock>0?previousBlock:512);
            plugin->reset();
        };
        const int count=((sr*2+block-1)/block)*block, window=sr/2;
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        juce::Array<juce::var> rows;
        bool valid=true;
        for(int repeat=0;repeat<2 && valid;++repeat)
        for(int a=0;a<2 && valid;++a)
        for(int b=0;b<2 && valid;++b)
        for(int hz:{100,1000,10000}) {
            if(!valid) break;
            for(int dB:{-36,-12}) {
                plugin->releaseResources();
                plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
                plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
                if(!check(0,0,false)) {valid=false; break;}
                // Reverse assignment order on repeat to expose linked controls.
                if(repeat==0) {
                    plugin->getParameters()[ia]->setValueNotifyingHost(float(a));
                    if(plugin->getParameters().size()!=ids.size()) {valid=false; break;}
                    plugin->getParameters()[ib]->setValueNotifyingHost(float(b));
                } else {
                    plugin->getParameters()[ib]->setValueNotifyingHost(float(b));
                    if(plugin->getParameters().size()!=ids.size()) {valid=false; break;}
                    plugin->getParameters()[ia]->setValueNotifyingHost(float(a));
                }
                if(!check(a,b,true)) {valid=false; break;}
                const int latency=plugin->getLatencySamples();
                const double amp=std::pow(10.0,dB/20.0);
                double ss[2]{},cc[2]{},power[2]{},dc[2]{};
                for(int start=0;start<count && valid;start+=block) {
                    if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
                    audio.clear(); midi.clear();
                    for(int i=0;i<block;++i) {
                        const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*hz*(start+i)/sr));
                        for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                    }
                    plugin->processBlock(audio,midi);
                    if(plugin->getLatencySamples()!=latency) {valid=false; break;}
                    for(int i=0;i<block;++i) {
                        const int n=start+i;
                        const double angle=juce::MathConstants<double>::twoPi*hz*n/sr;
                        for(int c=0;c<outputs;++c) {
                            const double y=audio.getSample(c,i);
                            if(!std::isfinite(y)) {valid=false; continue;}
                            if(n<count-window) continue;
                            ss[c]+=y*std::sin(angle); cc[c]+=y*std::cos(angle);
                            power[c]+=y*y; dc[c]+=y;
                        }
                    }
                }
                if(!valid || !check(a,b,true) || latency<0) {valid=false; break;}
                for(int c=0;c<outputs;++c) {
                    const double fundamental=2*std::hypot(ss[c],cc[c])/window;
                    const double ms=power[c]/window, mean=dc[c]/window, fp=fundamental*fundamental/2;
                    auto* row=new juce::DynamicObject();
                    row->setProperty("a",a); row->setProperty("b",b); row->setProperty("repeat",repeat);
                    row->setProperty("frequency_hz",hz); row->setProperty("input_peak_dbfs",dB);
                    row->setProperty("output_channel",c); row->setProperty("latency_samples",latency);
                    row->setProperty("fundamental_gain_db",fundamental>1e-12?juce::var(20*std::log10(fundamental/amp)):juce::var());
                    row->setProperty("thdn_percent",fundamental>1e-12?juce::var(100*std::sqrt(std::max(0.0,ms-mean*mean-fp)/fp)):juce::var());
                    rows.add(juce::var(row));
                }
            }
        }
        restore();
        if(!valid || !check(0,0,false)) {info.setText("Interaction stopped: linked control, invalid signal, latency/layout change or state mismatch. No new report written."); return;}
        auto* root=new juce::DynamicObject();
        root->setProperty("schema_version",1);
        juce::PluginDescription desc; plugin->fillInPluginDescription(desc);
        root->setProperty("plugin_identifier",desc.createIdentifierString());
        root->setProperty("plugin_version",desc.version);
        root->setProperty("sample_rate",sr);
        root->setProperty("output_channels",outputs);
        root->setProperty("parameter_a_index",ia); root->setProperty("parameter_b_index",ib);
        root->setProperty("parameter_a_id",ids[ia]); root->setProperty("parameter_b_id",ids[ib]);
        juce::Array<juce::var> base;
        for(float v:baseline) base.add(juce::var(double(v)));
        root->setProperty("baseline_normalized",juce::var(base));
        root->setProperty("rows",juce::var(rows));
        const bool ok=file.replaceWithText(juce::JSON::toString(juce::var(root)));
        info.setText(juce::String(ok?"Interaction saved: ":"Cannot write interaction: ")+file.getFullPathName());
    }
    void captureAllParameters(const juce::File& parent) {
        if(!plugin || !parent.isDirectory()) return;
        std::vector<int> indices;
        auto& params=plugin->getParameters();
        for(int i=0;i<params.size();++i)
            if(params[i]->isAutomatable() && !params[i]->isMetaParameter()) indices.push_back(i);
        if(indices.empty()) {info.setText("No eligible parameters."); return;}
        // Separate directory for every run; never overwrite another capture.
        const auto folder=parent.getNonexistentChildFile("Silver-parameter-map","",true);
        if(folder.createDirectory().failed()) {info.setText("Cannot create batch folder."); return;}
        if(!exportParameters(folder.getChildFile("parameters.json"))) return;
        juce::Array<juce::var> planned, completed;
        for(int index:indices) planned.add(juce::var(index));
        juce::PluginDescription desc; plugin->fillInPluginDescription(desc);
        const int sr=rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        const auto manifest=[&](const juce::String& status, int failedIndex) {
            auto* root=new juce::DynamicObject();
            root->setProperty("schema_version",1);
            root->setProperty("plugin_identifier",desc.createIdentifierString());
            root->setProperty("plugin_version",desc.version);
            root->setProperty("sample_rate",sr);
            root->setProperty("status",status);
            root->setProperty("planned_indices",juce::var(planned));
            root->setProperty("completed",juce::var(completed));
            root->setProperty("failed_index",failedIndex);
            return folder.getChildFile("manifest.json").replaceWithText(juce::JSON::toString(juce::var(root)));
        };
        if(!manifest("in_progress",-1)) {info.setText("Cannot write batch manifest."); return;}
        for(int index:indices) {
            const auto name=juce::String("parameter-")+juce::String(index)+".json";
            if(!captureParameter(folder.getChildFile(name),index)) {
                const auto detail=info.getText();
                const bool recorded=manifest("incomplete",index);
                info.setText("Batch stopped at parameter "+juce::String(index)+": "+detail+"\n"+folder.getFullPathName()+(recorded?"":"\nManifest update failed."));
                return;
            }
            auto* item=new juce::DynamicObject();
            item->setProperty("index",index); item->setProperty("file",name);
            completed.add(juce::var(item));
            if(!manifest("in_progress",-1)) {info.setText("Batch stopped: manifest update failed."); return;}
        }
        if(!manifest("complete",-1)) {info.setText("Captures saved, final manifest update failed."); return;}
        info.setText("Parameter batch completed: "+juce::String(static_cast<int>(indices.size()))+" controls.\n"+folder.getFullPathName());
    }
    void captureHistory(const juce::File& file) {
        if (!plugin) return;
        const int sr=rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {info.setText("Dynamic probe supports mono/stereo effects only."); return;}
        const int bin=sr/100, bins=600, length=6*sr;
        const double low=std::pow(10.0,-36.0/20.0), high=std::pow(10.0,-6.0/20.0);
        // Equal-RMS comparison: half-duty burst vs continuous sine, both at -18 dBFS RMS.
        const double continuous=std::sqrt(2.0)*std::pow(10.0,-18.0/20.0);
        const double burst=continuous*std::sqrt(2.0);
        const char* names[]={"quiet_history","loud_history","continuous","burst"};
        juce::MemoryBlock state; plugin->getStateInformation(state);
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        std::ostringstream csv; csv.imbue(std::locale::classic()); csv << std::setprecision(10);
        csv << "sample_rate,scenario,time_seconds,output_channel,reported_latency_samples,input_rms,output_rms,input_peak,output_peak\n";
        bool valid=true;
        int commonLatency=-1;
        for(int trial=0;trial<4 && valid;++trial) {
            plugin->releaseResources();
            if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
            const int latency=plugin->getLatencySamples();
            if(commonLatency<0) commonLatency=latency;
            if(latency<0 || latency>5*sr || latency!=commonLatency ||
               plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
            std::vector<double> dryPower(bins), dryPeak(bins), wetPower[2], wetPeak[2];
            for(int c=0;c<outputs;++c) {wetPower[c].resize(bins); wetPeak[c].resize(bins);}
            const int count=((length+latency+block-1)/block)*block;
            for(int start=0;start<count && valid;start+=block) {
                audio.clear(); midi.clear();
                for(int i=0;i<block;++i) {
                    const int n=start+i;
                    double amp=low;
                    if(trial==1 && n>=sr && n<3*sr) amp=high;
                    if(trial>=2 && n>=sr && n<5*sr)
                        amp=trial==2 ? continuous : ((n/bin)%2==0 ? burst : 0.0);
                    const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*1000.0*n/sr));
                    if(n<length) {
                        dryPower[n/bin]+=double(x)*x;
                        dryPeak[n/bin]=std::max(dryPeak[n/bin],std::abs(double(x)));
                    }
                    for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                }
                plugin->processBlock(audio,midi);
                if(plugin->getLatencySamples()!=latency) {valid=false; break;}
                for(int i=0;i<block;++i) {
                    const int n=start+i-latency;
                    for(int c=0;c<outputs;++c) {
                        const double y=audio.getSample(c,i);
                        if(!std::isfinite(y)) {valid=false; continue;}
                        if(n>=0 && n<length) {
                            wetPower[c][n/bin]+=y*y;
                            wetPeak[c][n/bin]=std::max(wetPeak[c][n/bin],std::abs(y));
                        }
                    }
                }
            }
            if(!valid) break;
            for(int b=0;b<bins;++b)
                for(int c=0;c<outputs;++c)
                    csv << sr << ',' << names[trial] << ',' << (b+.5)/100.0 << ',' << c << ',' << latency << ',' << std::sqrt(dryPower[b]/bin) << ',' << std::sqrt(wetPower[c][b]/bin) << ',' << dryPeak[b] << ',' << wetPeak[c][b] << '\n';
        }
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->prepareToPlay(sr,block); plugin->reset();
        if(!valid) {info.setText("Dynamic probe aborted: invalid samples, latency or layout."); return;}
        if(!file.replaceWithText(juce::String(csv.str()))) {info.setText("Cannot write dynamic probe CSV"); return;}
        info.setText("Dynamic probe saved: "+file.getFullPathName()+"\nFour 6-second scenarios, 10 ms windows.\nQuiet/loud history and equal-RMS continuous/burst comparison.\nAnalyze with Python/dynamic_probe.py.");
    }
    void captureDynamics(const juce::File& file) {
        if (!plugin) return;
        const int sr=rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {info.setText("Dynamic step supports mono/stereo effects only."); return;}
        juce::MemoryBlock state; plugin->getStateInformation(state);
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
        const int latency=plugin->getLatencySamples();
        const int bin=sr/100, bins=800, length=8*sr;
        bool valid=latency>=0 && latency<=5*sr && plugin->getTotalNumInputChannels()==inputs && plugin->getTotalNumOutputChannels()==outputs;
        std::vector<double> powers[2];
        for(int c=0;c<outputs;++c) powers[c].resize(bins);
        const double low=std::pow(10.0,-36.0/20.0), high=std::pow(10.0,-6.0/20.0);
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        const int count=valid ? ((length+latency+block-1)/block)*block : 0;
        for(int start=0;start<count && valid;start+=block) {
            audio.clear(); midi.clear();
            for(int i=0;i<block;++i) {
                const int n=start+i;
                const double amp=n>=2*sr && n<4*sr ? high : low;
                const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*1000.0*n/sr));
                for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
            }
            plugin->processBlock(audio,midi);
            if(plugin->getLatencySamples()!=latency) {valid=false; break;}
            for(int i=0;i<block;++i) {
                const int aligned=start+i-latency;
                for(int c=0;c<outputs;++c) {
                    const double y=audio.getSample(c,i);
                    if(!std::isfinite(y)) {valid=false; continue;}
                    if(aligned>=0 && aligned<length) powers[c][aligned/bin]+=y*y;
                }
            }
        }
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->prepareToPlay(sr,block); plugin->reset();
        if(!valid) {info.setText("Dynamic test aborted: invalid output, latency or channel layout."); return;}
        std::ostringstream csv; csv.imbue(std::locale::classic()); csv << std::setprecision(10);
        csv << "sample_rate,time_seconds,output_channel,reported_latency_samples,input_peak_dbfs,input_rms_dbfs,output_rms_dbfs,gain_db\n";
        const auto db=[](double a){return 20.0*std::log10(juce::jmax(1e-15,a));};
        for(int b=0;b<bins;++b) {
            const double peak=b>=200 && b<400 ? -6.0 : -36.0;
            const double inRms=peak-10.0*std::log10(2.0);
            for(int c=0;c<outputs;++c) {
                const double outRms=db(std::sqrt(powers[c][b]/bin));
                csv << sr << ',' << (b+0.5)/100.0 << ',' << c << ',' << latency << ',' << peak << ',' << inRms << ',' << outRms << ',' << outRms-inRms << '\n';
            }
        }
        if(!file.replaceWithText(juce::String(csv.str()))) {info.setText("Cannot write dynamics CSV"); return;}
        info.setText("Dynamic step saved: "+file.getFullPathName()+"\n1 kHz: -36 / -6 / -36 dBFS peak; 2 / 2 / 4 seconds.\n10 ms RMS windows, reported-latency alignment, per-channel gain.");
    }
    void captureSpectral(const juce::File& file) {
        if (!plugin) return;
        const int sr = rate.getSelectedId()==2 ? 44100 : rate.getSelectedId()==3 ? 96000 : 48000;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {
            info.setText("Frequency sweep supports mono/stereo effects only."); return;
        }
        constexpr int frequencies[]={20,50,100,200,500,1000,2000,5000,10000,15000,18000,20000};
        constexpr int levels[]={-36,-18,-6};
        const int window=sr/2, count=((sr*2+block-1)/block)*block, begin=count-window;
        juce::MemoryBlock state; plugin->getStateInformation(state);
        std::ostringstream csv; csv.imbue(std::locale::classic()); csv << std::setprecision(10);
        csv << "sample_rate,frequency_hz,input_peak_dbfs,output_channel,latency_samples,output_rms_dbfs,fundamental_gain_db,thd_inband_percent,highest_inband_harmonic,folded_candidates_count,folded_candidates_percent,folded_candidate_frequencies_hz\n";
        const auto db=[](double a){return 20.0*std::log10(juce::jmax(1e-15,a));};
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        bool valid=true;
        for(int hz:frequencies) {
            if(!valid) break;
            std::vector<int> bins{hz};
            int highest=1;
            for(int h=2;h<=15 && 2*h*hz<sr;++h) { bins.push_back(h*hz); highest=h; }
            const auto directCount=bins.size();
            // Only distinct folded harmonic frequencies, excluding DC, Nyquist and direct harmonics.
            for(int h=highest+1;h<=15;++h) {
                const int wrapped=(h*hz)%sr;
                const int folded=std::min(wrapped,sr-wrapped);
                if(folded>0 && 2*folded<sr && std::find(bins.begin(),bins.end(),folded)==bins.end()) bins.push_back(folded);
            }
            for(int dB:levels) {
                if(!valid) break;
                plugin->releaseResources();
                if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
                plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
                if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) {valid=false; break;}
                const double amp=std::pow(10.0,dB/20.0);
                std::vector<double> ss[2], cc[2];
                for(int c=0;c<outputs;++c) {ss[c].resize(bins.size()); cc[c].resize(bins.size());}
                double power[2]{};
                for(int start=0;start<count && valid;start+=block) {
                    audio.clear(); midi.clear();
                    for(int i=0;i<block;++i) {
                        const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*hz*(start+i)/sr));
                        for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                    }
                    plugin->processBlock(audio,midi);
                    for(int i=0;i<block;++i) {
                        for(int c=0;c<outputs;++c) if(!std::isfinite(audio.getSample(c,i))) valid=false;
                        if(start+i<begin || !valid) continue;
                        for(int c=0;c<outputs;++c) {const double y=audio.getSample(c,i); power[c]+=y*y;}
                        for(size_t b=0;b<bins.size();++b) {
                            const double angle=juce::MathConstants<double>::twoPi*bins[b]*(start+i)/sr;
                            const double sn=std::sin(angle), cs=std::cos(angle);
                            for(int c=0;c<outputs;++c) {const double y=audio.getSample(c,i); ss[c][b]+=y*sn; cc[c][b]+=y*cs;}
                        }
                    }
                }
                if(!valid) break;
                for(int c=0;c<outputs;++c) {
                    const double fundamental=2*std::hypot(ss[c][0],cc[c][0])/window;
                    double harmonics=0, foldedPower=0;
                    for(size_t b=1;b<bins.size();++b) {
                        const double a=2*std::hypot(ss[c][b],cc[c][b])/window;
                        if(b<directCount) harmonics+=a*a; else foldedPower+=a*a;
                    }
                    csv << sr << ',' << hz << ',' << dB << ',' << c << ',' << plugin->getLatencySamples() << ',' << db(std::sqrt(power[c]/window)) << ',';
                    if(fundamental>1e-12) csv << db(fundamental/amp);
                    csv << ',';
                    if(fundamental>1e-12 && highest>1) csv << 100*std::sqrt(harmonics)/fundamental;
                    csv << ',' << highest << ',' << bins.size()-directCount << ',';
                    if(fundamental>1e-12 && bins.size()>directCount) csv << 100*std::sqrt(foldedPower)/fundamental;
                    csv << ',';
                    for(size_t b=directCount;b<bins.size();++b) {if(b>directCount) csv << ';'; csv << bins[b];}
                    csv << '\n';
                }
            }
        }
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->prepareToPlay(sr,block); plugin->reset();
        if(!valid) {info.setText("Frequency sweep aborted: invalid samples or changed layout."); return;}
        if(!file.replaceWithText(juce::String(csv.str()))) {info.setText("Cannot write frequency CSV"); return;}
        info.setText("Frequency sweep saved: "+file.getFullPathName()+"\n36 frequency/level combinations, per-channel gain and in-band THD.\nFolded harmonic candidates are alias indicators, not proof of aliasing.");
    }
    void captureIMD(const juce::File& file) {
        if (!plugin) return;
        const double sr = rate.getSelectedId()==2 ? 44100.0 : rate.getSelectedId()==3 ? 96000.0 : 48000.0;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {
            info.setText("IMD supports mono/stereo effects only."); return;
        }
        juce::MemoryBlock state;
        plugin->getStateInformation(state);
        const auto db=[](double a){ return 20.0*std::log10(juce::jmax(1e-15,a)); };
        // CCIF-style equal-amplitude 19/20 kHz two-tone test.
        // 18/21 kHz are third-order products; 1 kHz is the difference product.
        constexpr double hz[]={19000,20000,1000,18000,21000};
        constexpr int nTones=5;
        const int count=static_cast<int>(std::ceil(sr*2.0/block))*block;
        const int window=static_cast<int>(sr/2.0), begin=count-window;
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        std::ostringstream csv;
        csv.imbue(std::locale::classic()); csv << std::setprecision(10);
        csv << "sample_rate,combined_peak_bound_dbfs,output_channel,latency_samples,f19_dbfs_peak,f20_dbfs_peak,difference_1k_dbc,imd_18k_dbc,imd_21k_dbc,selected_imd_percent\n";
        bool valid=true;
        for(int dB=-60;dB<=0 && valid;dB+=3) {
            plugin->releaseResources();
            if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
            if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) { valid=false; break; }
            const double amp=0.5*std::pow(10.0,dB/20.0);
            double ss[2][nTones]{}, cc[2][nTones]{};
            for(int start=0;start<count && valid;start+=block) {
                audio.clear(); midi.clear();
                for(int i=0;i<block;++i) {
                    const double t=(start+i)/sr;
                    const float x=static_cast<float>(amp*(std::sin(juce::MathConstants<double>::twoPi*hz[0]*t)+std::sin(juce::MathConstants<double>::twoPi*hz[1]*t)));
                    for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                }
                plugin->processBlock(audio,midi);
                for(int i=0;i<block;++i) {
                    const int n=start+i;
                    for(int c=0;c<outputs;++c) if(!std::isfinite(audio.getSample(c,i))) valid=false;
                    if(n<begin || !valid) continue;
                    for(int h=0;h<nTones;++h) {
                        const double a=juce::MathConstants<double>::twoPi*hz[h]*n/sr;
                        const double sn=std::sin(a), cs=std::cos(a);
                        for(int c=0;c<outputs;++c) {
                            const double y=audio.getSample(c,i);
                            ss[c][h]+=y*sn; cc[c][h]+=y*cs;
                        }
                    }
                }
            }
            if(!valid) break;
            for(int c=0;c<outputs;++c) {
                double a[nTones]{};
                for(int h=0;h<nTones;++h) a[h]=2.0*std::hypot(ss[c][h],cc[c][h])/window;
                const double ref=std::hypot(a[0],a[1]);
                csv << sr << ',' << dB << ',' << c << ',' << plugin->getLatencySamples() << ',' << db(a[0]) << ',' << db(a[1]);
                if(ref>1e-12 && a[0]>1e-12 && a[1]>1e-12) {
                    for(int h=2;h<nTones;++h) csv << ',' << db(a[h]/ref);
                    csv << ',' << 100*std::hypot(a[2],std::hypot(a[3],a[4]))/ref;
                } else csv << ",,,,";
                csv << '\n';
            }
        }
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->prepareToPlay(sr,block); plugin->reset();
        if(!valid) { info.setText("IMD aborted: invalid samples or changed channel layout."); return; }
        if(!file.replaceWithText(juce::String(csv.str()))) { info.setText("Cannot write IMD CSV"); return; }
        info.setText("IMD sweep saved: "+file.getFullPathName()+"\n21 levels, 19/20 kHz, equal-amplitude tones.\nProducts: 1, 18, 21 kHz. Reference: combined carrier RSS.");
    }
    void captureLevels(const juce::File& file) {
        if (!plugin) return;
        const double sr = rate.getSelectedId()==2 ? 44100.0 : rate.getSelectedId()==3 ? 96000.0 : 48000.0;
        constexpr int block=512;
        const int inputs=plugin->getTotalNumInputChannels(), outputs=plugin->getTotalNumOutputChannels();
        if(inputs<1 || inputs>2 || outputs<1 || outputs>2) {
            info.setText("Level sweep supports mono/stereo effects only."); return;
        }
        juce::MemoryBlock state;
        plugin->getStateInformation(state);
        std::ostringstream csv;
        csv.imbue(std::locale::classic()); csv << std::setprecision(10);
        csv << "sample_rate,input_peak_dbfs,output_channel,latency_samples,output_rms_dbfs,fundamental_gain_db,thd_h2_h15_percent,thdn_percent,dc";
        for(int h=2;h<=15;++h) csv << ",h" << h << "_dbc";
        csv << '\n';
        const auto db=[](double a){return 20.0*std::log10(juce::jmax(1e-15,a));};
        const int count=static_cast<int>(std::ceil(sr*2.0/block))*block;
        const int window=static_cast<int>(sr/2.0);
        const int begin=count-window;
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        bool valid=true;
        for(int dB=-60;dB<=0 && valid;++dB) {
            plugin->releaseResources();
            if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
            plugin->setNonRealtime(true); plugin->prepareToPlay(sr,block); plugin->reset();
            if(plugin->getTotalNumInputChannels()!=inputs || plugin->getTotalNumOutputChannels()!=outputs) { valid=false; break; }
            const double amp=std::pow(10.0,dB/20.0);
            double ss[2][15]{}, cc[2][15]{}, power[2]{}, dc[2]{};
            for(int start=0;start<count && valid;start+=block) {
                audio.clear(); midi.clear();
                for(int i=0;i<block;++i) {
                    const float x=static_cast<float>(amp*std::sin(juce::MathConstants<double>::twoPi*1000.0*(start+i)/sr));
                    for(int c=0;c<inputs;++c) audio.setSample(c,i,x);
                }
                plugin->processBlock(audio,midi);
                for(int i=0;i<block;++i) {
                    const int n=start+i;
                    for(int c=0;c<outputs;++c) if(!std::isfinite(audio.getSample(c,i))) valid=false;
                    if(n<begin || !valid) continue;
                    const double angle=juce::MathConstants<double>::twoPi*1000.0*n/sr;
                    double sinH[15], cosH[15];
                    for(int h=0;h<15;++h) { sinH[h]=std::sin((h+1)*angle); cosH[h]=std::cos((h+1)*angle); }
                    for(int c=0;c<outputs;++c) {
                        const double y=audio.getSample(c,i);
                        power[c]+=y*y; dc[c]+=y;
                        for(int h=0;h<15;++h) { ss[c][h]+=y*sinH[h]; cc[c][h]+=y*cosH[h]; }
                    }
                }
            }
            if(!valid) break;
            for(int c=0;c<outputs;++c) {
                double a[15]{};
                for(int h=0;h<15;++h) a[h]=2.0*std::hypot(ss[c][h],cc[c][h])/window;
                const double mean=dc[c]/window, ms=power[c]/window;
                csv << sr << ',' << dB << ',' << c << ',' << plugin->getLatencySamples() << ',' << db(std::sqrt(ms)) << ',';
                if(a[0]>1e-12) {
                    double distortion=0;
                    for(int h=1;h<15;++h) distortion+=a[h]*a[h];
                    const double fundPower=a[0]*a[0]/2;
                    const double residual=juce::jmax(0.0,ms-mean*mean-fundPower);
                    csv << db(a[0]/amp) << ',' << 100*std::sqrt(distortion)/a[0] << ',' << 100*std::sqrt(residual/fundPower) << ',' << mean;
                    for(int h=1;h<15;++h) csv << ',' << db(a[h]/a[0]);
                } else {
                    csv << ",,," << mean;
                    for(int h=1;h<15;++h) csv << ',';
                }
                csv << '\n';
            }
        }
        plugin->releaseResources();
        if(state.getSize()>0) plugin->setStateInformation(state.getData(),static_cast<int>(state.getSize()));
        plugin->prepareToPlay(sr,block); plugin->reset();
        if(!valid) { info.setText("Sweep aborted: invalid samples or changed channel layout. No CSV written."); return; }
        if(!file.replaceWithText(juce::String(csv.str()))) { info.setText("Cannot write sweep CSV"); return; }
        info.setText("Level sweep saved: "+file.getFullPathName()+"\n61 levels, 1 kHz, -60 to 0 dBFS peak\nPer-channel RMS, gain, THD and unweighted THD+N (DC removed).");
    }
    void capture(const juce::File& file) {
        if (!plugin) return;
        const double sr = rate.getSelectedId() == 2 ? 44100.0 : rate.getSelectedId() == 3 ? 96000.0 : 48000.0;
        constexpr int block = 512;
        const float amplitude = juce::Decibels::decibelsToGain(static_cast<float>(level.getValue()));
        const int inputs = plugin->getTotalNumInputChannels(), outputs = plugin->getTotalNumOutputChannels();
        if (inputs < 1 || outputs < 1 || inputs > 2 || outputs > 2) { info.setText("Capture supports mono/stereo effects only; disable auxiliary buses first."); return; }
        std::ofstream out(file.getFullPathName().toStdString());
        if (!out) { info.setText("Cannot open CSV"); return; }
        out.imbue(std::locale::classic()); out << std::setprecision(9);
        out << "sample,time_seconds";
        for (int c=0;c<inputs;++c) out << ",input_" << c;
        for (int c=0;c<outputs;++c) out << ",output_" << c;
        out << '\n';
        plugin->releaseResources();
        plugin->setNonRealtime(true);
        plugin->prepareToPlay(sr, block);
        plugin->reset();
        juce::AudioBuffer<float> audio(juce::jmax(inputs,outputs),block);
        juce::MidiBuffer midi;
        const int count = static_cast<int>(sr*2)/block*block;
        double phase=0, sumIn=0, sumOut=0;
        double sinSum[15]{}, cosSum[15]{};
        int measured=0; bool finite=true;
        const int periodWindow=static_cast<int>(sr/1000.0*500);
        const int measureStart=count-periodWindow;
        juce::Random random(12345);
        for(int start=0;start<count;start+=block) {
            audio.clear(); midi.clear();
            float dry[block]{};
            for(int i=0;i<block;++i) {
                const int n=start+i;
                const double t=n/sr;
                const double hz=signal.getSelectedId()==3 ? 20.0*std::pow(1000.0,t/2.0) : 1000.0;
                dry[i]=signal.getSelectedId()==2 ? (n==0 ? amplitude : 0.0f) : signal.getSelectedId()==4 ? (random.nextFloat()*2-1)*amplitude : static_cast<float>(amplitude*std::sin(phase));
                phase += juce::MathConstants<double>::twoPi*hz/sr;
                for(int c=0;c<inputs;++c) audio.setSample(c,i,dry[i]);
            }
            plugin->processBlock(audio,midi);
            for(int i=0;i<block;++i) {
                out << start+i << ',' << (start+i)/sr;
                for(int c=0;c<inputs;++c) out << ',' << dry[i];
                for(int c=0;c<outputs;++c) out << ',' << audio.getSample(c,i);
                out << '\n';
                sumIn += double(dry[i])*dry[i];
                const double y=audio.getSample(0,i);
                finite = finite && std::isfinite(y);
                sumOut += y*y;
                if(signal.getSelectedId()==1 && start+i>=measureStart) {
                    const double angle=juce::MathConstants<double>::twoPi*1000.0*(start+i)/sr;
                    for(int h=0;h<15;++h) {
                        sinSum[h]+=y*std::sin((h+1)*angle);
                        cosSum[h]+=y*std::cos((h+1)*angle);
                    }
                    ++measured;
                }
            }
        }
        out.flush();
        if (!finite) { info.setText("Invalid plugin output: NaN or infinity. Capture must not be used."); return; }
        juce::String harmonicReport;
        if(measured>0) {
            double amps[15]{};
            for(int h=0;h<15;++h) amps[h]=2.0*std::hypot(sinSum[h],cosSum[h])/measured;
            if(amps[0]>1e-12) {
                double distortion=0;
                for(int h=1;h<15;++h) {
                    distortion+=amps[h]*amps[h];
                    harmonicReport+="\nH"+juce::String(h+1)+": "+juce::String(20*std::log10(juce::jmax(1e-15,amps[h]/amps[0])),2)+" dBc";
                }
                harmonicReport="\nTHD H2-H15 (L): "+juce::String(100*std::sqrt(distortion)/amps[0],5)+"%"+harmonicReport;
            }
        }
        info.setText(juce::String(out.good() ? "Capture saved: " : "CSV write failed: ")+file.getFullPathName()+"\nSample rate: "+juce::String(sr)+"\nLatency samples: "+juce::String(plugin->getLatencySamples())+"\nInput RMS: "+juce::String(std::sqrt(sumIn/count),6)+"\nOutput RMS (L): "+juce::String(std::sqrt(sumOut/count),6)+harmonicReport);
    }
public:
    Host() {
        formats.addDefaultFormats();
        addAndMakeVisible(run); addAndMakeVisible(sweep); addAndMakeVisible(imd); addAndMakeVisible(spectral); addAndMakeVisible(dynamic); addAndMakeVisible(history); addAndMakeVisible(paramExport); addAndMakeVisible(paramSweep); addAndMakeVisible(paramBatch); addAndMakeVisible(parameter); addAndMakeVisible(parameterB); addAndMakeVisible(interaction); addAndMakeVisible(dataset); addAndMakeVisible(conditioned); addAndMakeVisible(dual);
        parameterB.setTextWhenNothingSelected("Select second parameter"); addAndMakeVisible(signal);
        parameter.setTextWhenNothingSelected("Select parameter"); addAndMakeVisible(rate);
        addAndMakeVisible(level); addAndMakeVisible(levelLabel);
        level.setRange(-60.0,0.0,0.1); level.setValue(-12.0); level.setSliderStyle(juce::Slider::LinearHorizontal); level.setTextBoxStyle(juce::Slider::TextBoxRight,false,65,24);
        signal.addItem("Sine 1 kHz",1); signal.addItem("Impulse",2); signal.addItem("Log sweep",3); signal.addItem("White noise",4); signal.setSelectedId(1);
        rate.addItem("48 kHz",1); rate.addItem("44.1 kHz",2); rate.addItem("96 kHz",3); rate.setSelectedId(1);
        run.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save measurement",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("measurement.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->capture(c.getResult().withFileExtension("csv")); });
        };
        sweep.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save level sweep",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("level-sweep.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureLevels(c.getResult().withFileExtension("csv")); });
        };
        imd.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save IMD sweep",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("imd-sweep.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureIMD(c.getResult().withFileExtension("csv")); });
        };
        spectral.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save frequency sweep",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("frequency-sweep.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureSpectral(c.getResult().withFileExtension("csv")); });
        };
        dynamic.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save dynamic step",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("dynamic-step.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureDynamics(c.getResult().withFileExtension("csv")); });
        };
        history.onClick=[this] {
            if (!plugin) { info.setText("Load a VST3 first"); return; }
            saveChooser=std::make_unique<juce::FileChooser>("Save dynamic probe",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("dynamic-probe.csv"),"*.csv");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) { if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureHistory(c.getResult().withFileExtension("csv")); });
        };
        paramExport.onClick=[this] {
            if(!plugin) {info.setText("Load a VST3 first"); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Export parameters",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("parameters.json"),"*.json");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c){if(safe!=nullptr && c.getResult()!=juce::File{}) safe->exportParameters(c.getResult().withFileExtension("json"));});
        };
        paramSweep.onClick=[this] {
            const int index=parameter.getSelectedId()-1;
            if(!plugin || index<0) {info.setText("Select an automatable parameter first"); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Save parameter sweep",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("parameter-sweep.json"),"*.json");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this),index](const juce::FileChooser& c){if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureParameter(c.getResult().withFileExtension("json"),index);});
        };
        paramBatch.onClick=[this] {
            if(!plugin) {info.setText("Load a VST3 first"); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Choose parent folder for parameter batch",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory));
            saveChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c){if(safe!=nullptr && c.getResult().isDirectory()) safe->captureAllParameters(c.getResult());});
        };
        interaction.onClick=[this] {
            const int a=parameter.getSelectedId()-1, b=parameterB.getSelectedId()-1;
            if(!plugin || a<0 || b<0 || a==b) {info.setText("Select two distinct parameters."); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Save interaction test",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("interaction.json"),"*.json");
            saveChooser->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                [safe=juce::Component::SafePointer<Host>(this),a,b](const juce::FileChooser& c){if(safe!=nullptr && c.getResult()!=juce::File{}) safe->captureInteraction(c.getResult().withFileExtension("json"),a,b);});
        };
        dataset.onClick=[this] {
            if(!plugin) {info.setText("Load a VST3 first"); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Choose dataset parent folder",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory));
            saveChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) {
                    if(safe!=nullptr && safe->plugin && c.getResult().isDirectory()) {
                        safe->startCapture(c.getResult());
                    }
                });
        };
        conditioned.onClick=[this] {
            const int selected=parameter.getSelectedId()-1;
            if(!plugin || selected<0) {info.setText("Select a continuous parameter first"); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Choose conditioned dataset parent folder",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory));
            saveChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [safe=juce::Component::SafePointer<Host>(this),selected](const juce::FileChooser& c) {
                    if(safe!=nullptr && safe->plugin && c.getResult().isDirectory()) {
                        safe->startCapture(c.getResult(),selected);
                    }
                });
        };
        dual.onClick=[this] {
            const int a=parameter.getSelectedId()-1,b=parameterB.getSelectedId()-1;
            if(!plugin || a<0 || b<0 || a==b) {info.setText("Select two distinct continuous controls."); return;}
            saveChooser=std::make_unique<juce::FileChooser>("Choose dual dataset parent folder",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory));
            saveChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [safe=juce::Component::SafePointer<Host>(this),a,b](const juce::FileChooser& c) {
                    if(safe!=nullptr && safe->plugin && c.getResult().isDirectory()) {
                        safe->startCapture(c.getResult(),a,b);
                    }
                });
        };
        for(auto* c:std::initializer_list<juce::Component*>{&trainModel,&cancelModel,&openModel,&pythonPath,&modelName,&modelCode,&cancelCapture}) addAndMakeVisible(c);
        const auto localPython=juce::File::getSpecialLocation(juce::File::currentExecutableFile).getSiblingFile(".venv").getChildFile("Scripts/python.exe");
        pythonPath.setText(localPython.existsAsFile()?localPython.getFullPathName():"python"); pythonPath.setTextToShowWhenEmpty("Python executable path",juce::Colours::grey);
        modelName.setText("Silver Model"); modelName.setTextToShowWhenEmpty("Original product name",juce::Colours::grey);
        modelCode.setTextToShowWhenEmpty("Unique code e.g. Sm01",juce::Colours::grey);
        cancelModel.setEnabled(false); openModel.setEnabled(false); cancelCapture.setEnabled(false);
        cancelCapture.onClick=[this] {stopCapture("Capture cancelled. Partial files retained.");};
        trainModel.onClick=[this] {
            if(modelProcess) return;
            saveChooser=std::make_unique<juce::FileChooser>("Choose dataset folder or its parent",juce::File::getSpecialLocation(juce::File::userDocumentsDirectory));
            saveChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories,
                [safe=juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) {
                    if(safe!=nullptr && c.getResult().isDirectory()) safe->startModel(c.getResult());
                });
        };
        cancelModel.onClick=[this] {
            if(modelProcess && modelProcess->kill()) finishModel(true);
        };
        openModel.onClick=[this] {if(modelOutput.isDirectory()) modelOutput.revealToUser();};
        addAndMakeVisible(open); addAndMakeVisible(info);
        info.setMultiLine(true); info.setReadOnly(true);
        open.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser>("Select VST3", juce::File("C:/Program Files/Common Files/VST3"), "*.vst3");
            chooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::canSelectDirectories,
                [safe = juce::Component::SafePointer<Host>(this)](const juce::FileChooser& c) {
                    if (safe != nullptr && c.getResult().exists()) safe->load(c.getResult());
                });
        };
        setSize(1000, 700);
    }
    ~Host() override { stopTimer(); if(captureProcess && captureProcess->kill() && captureProcess->waitForProcessToFinish(2000)) captureJob.getChildFile("state.bin").deleteFile(); if(modelProcess) modelProcess->kill(); editor.reset(); if (plugin) plugin->releaseResources(); }
    void load(const juce::File& file) {
        editor.reset(); if (plugin) plugin->releaseResources(); plugin.reset(); refreshParameters();
        juce::OwnedArray<juce::PluginDescription> types;
        for (auto* format : formats.getFormats())
            if (format->getName() == "VST3") format->findAllTypesForFile(types, file.getFullPathName());
        if (types.isEmpty()) { info.setText("No VST3 found"); return; }
        juce::String error;
        plugin = formats.createPluginInstance(*types[0], 48000.0, 512, error);
        if (!plugin) { info.setText(error); return; }
        plugin->prepareToPlay(48000.0, 512);
        juce::String report = plugin->getName() + "\nLatency: " + juce::String(plugin->getLatencySamples()) + " samples\n";
        for (auto* p : plugin->getParameters()) report += p->getName(128) + ": " + p->getCurrentValueAsText() + "\n";
        info.setText(report); refreshParameters();
        if (plugin->hasEditor()) { editor.reset(plugin->createEditorIfNeeded()); if (editor) addAndMakeVisible(*editor); }
        resized();
    }
    void resized() override {
        auto r = getLocalBounds().reduced(12);
        open.setBounds(r.removeFromTop(36)); r.removeFromTop(8);
        auto toolbar=r.removeFromTop(32);
        signal.setBounds(toolbar.removeFromLeft(160)); rate.setBounds(toolbar.removeFromLeft(120)); run.setBounds(toolbar.removeFromLeft(160)); levelLabel.setBounds(toolbar.removeFromLeft(85)); level.setBounds(toolbar.removeFromLeft(220)); sweep.setBounds(toolbar.removeFromLeft(140)); r.removeFromTop(4);
        auto second=r.removeFromTop(32); imd.setBounds(second.removeFromLeft(140)); spectral.setBounds(second.removeFromLeft(160)); dynamic.setBounds(second.removeFromLeft(160)); history.setBounds(second.removeFromLeft(160)); r.removeFromTop(4);
        auto third=r.removeFromTop(32); paramExport.setBounds(third.removeFromLeft(170)); parameter.setBounds(third.removeFromLeft(320)); paramSweep.setBounds(third.removeFromLeft(160)); paramBatch.setBounds(third.removeFromLeft(130)); r.removeFromTop(4);
        auto fourth=r.removeFromTop(32); parameterB.setBounds(fourth.removeFromLeft(320)); interaction.setBounds(fourth.removeFromLeft(170)); dataset.setBounds(fourth.removeFromLeft(170)); conditioned.setBounds(fourth.removeFromLeft(170)); r.removeFromTop(4);
        auto fifth=r.removeFromTop(32); dual.setBounds(fifth.removeFromLeft(170)); trainModel.setBounds(fifth.removeFromLeft(170)); cancelModel.setBounds(fifth.removeFromLeft(150)); openModel.setBounds(fifth.removeFromLeft(150)); cancelCapture.setBounds(fifth.removeFromLeft(150)); r.removeFromTop(4);
        auto sixth=r.removeFromTop(32); pythonPath.setBounds(sixth.removeFromLeft(350)); modelName.setBounds(sixth.removeFromLeft(300)); modelCode.setBounds(sixth.removeFromLeft(200)); r.removeFromTop(8);
        info.setBounds(r.removeFromLeft(r.getWidth()/3)); r.removeFromLeft(8);
        if (editor) editor->setTopLeftPosition(r.getX(), r.getY());
    }
};
class App final : public juce::JUCEApplication {
    class Window final : public juce::DocumentWindow {
    public:
        Window() : DocumentWindow("Silver VST3 Analyzer - Beta 3.1", juce::Colour(0xff202630), allButtons) {
            setUsingNativeTitleBar(true); setContentOwned(new Host(), true); setResizable(true,true); setResizeLimits(950,650,3000,2000); centreWithSize(1000,700); setVisible(true);
        }
        void closeButtonPressed() override { juce::JUCEApplication::getInstance()->systemRequestedQuit(); }
    };
    std::unique_ptr<Window> window;
public:
    const juce::String getApplicationName() override { return "Silver VST3 Analyzer"; }
    const juce::String getApplicationVersion() override { return "0.3.0-beta.2"; }
    void initialise(const juce::String&) override { window = std::make_unique<Window>(); }
    void shutdown() override { window.reset(); }
};
START_JUCE_APPLICATION(App)
