#include <juce_audio_utils/juce_audio_utils.h>
class Host final : public juce::Component {
    juce::AudioPluginFormatManager formats;
    std::unique_ptr<juce::AudioPluginInstance> plugin;
    std::unique_ptr<juce::AudioProcessorEditor> editor;
    std::unique_ptr<juce::FileChooser> chooser;
    juce::TextButton open{"Open VST3"};
    juce::TextEditor info;
public:
    Host() {
        formats.addDefaultFormats();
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
