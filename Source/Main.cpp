#include <juce_audio_utils/juce_audio_utils.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
class Host final : public juce::Component {
    juce::AudioPluginFormatManager formats;
    std::unique_ptr<juce::AudioPluginInstance> plugin;
    std::unique_ptr<juce::AudioProcessorEditor> editor;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::TextButton open{"Open VST3"};
    juce::TextEditor info;
    juce::TextButton run{"Capture CSV"};
    juce::ComboBox signal, rate;
    juce::Slider level;
    juce::Label levelLabel{"levelLabel","Peak dBFS"};
    std::unique_ptr<juce::FileChooser> saveChooser;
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
        addAndMakeVisible(run); addAndMakeVisible(signal); addAndMakeVisible(rate);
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
    ~Host() override { editor.reset(); if (plugin) plugin->releaseResources(); }
    void load(const juce::File& file) {
        editor.reset(); if (plugin) plugin->releaseResources(); plugin.reset();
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
        info.setText(report);
        if (plugin->hasEditor()) { editor.reset(plugin->createEditorIfNeeded()); if (editor) addAndMakeVisible(*editor); }
        resized();
    }
    void resized() override {
        auto r = getLocalBounds().reduced(12);
        open.setBounds(r.removeFromTop(36)); r.removeFromTop(8);
        auto toolbar=r.removeFromTop(32);
        signal.setBounds(toolbar.removeFromLeft(160)); rate.setBounds(toolbar.removeFromLeft(120)); run.setBounds(toolbar.removeFromLeft(160)); levelLabel.setBounds(toolbar.removeFromLeft(85)); level.setBounds(toolbar.removeFromLeft(240)); r.removeFromTop(8);
        info.setBounds(r.removeFromLeft(r.getWidth()/3)); r.removeFromLeft(8);
        if (editor) editor->setTopLeftPosition(r.getX(), r.getY());
    }
};
class App final : public juce::JUCEApplication {
    class Window final : public juce::DocumentWindow {
    public:
        Window() : DocumentWindow("Silver VST3 Analyzer", juce::Colour(0xff202630), allButtons) {
            setUsingNativeTitleBar(true); setContentOwned(new Host(), true); setResizable(true,true); centreWithSize(1000,700); setVisible(true);
        }
        void closeButtonPressed() override { juce::JUCEApplication::getInstance()->systemRequestedQuit(); }
    };
    std::unique_ptr<Window> window;
public:
    const juce::String getApplicationName() override { return "Silver VST3 Analyzer"; }
    const juce::String getApplicationVersion() override { return "0.1.0"; }
    void initialise(const juce::String&) override { window = std::make_unique<Window>(); }
    void shutdown() override { window.reset(); }
};
START_JUCE_APPLICATION(App)
