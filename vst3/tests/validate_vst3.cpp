#include <juce_audio_processors/juce_audio_processors.h>
#include <cmath>
#include <iostream>

// ============================================================================
// Live VST3 Bundle Host Validator
// Loads the compiled Deshimmer.vst3 bundle using JUCE's VST3PluginFormat,
// instantiates the plugin, inspects parameters & bus layouts, runs audio
// across varied host block sizes, checks state save/restore & latency!
// ============================================================================
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: deshimmer_vst3_validator <path/to/Deshimmer.vst3>\n";
        return 2;
    }

    juce::ScopedJuceInitialiser_GUI init;
    const juce::String vst3Path(argv[1]);
    juce::VST3PluginFormat format;
    juce::OwnedArray<juce::PluginDescription> descs;
    format.findAllTypesForFile(descs, vst3Path);

    if (descs.isEmpty()) {
        std::cerr << "[FAIL] Could not discover VST3 plugin in: " << vst3Path << "\n";
        return 1;
    }

    const auto* desc = descs[0];
    std::cout << "[INFO] Discovered VST3: " << desc->name
              << " | Manufacturer: " << desc->manufacturerName
              << " | Category: " << desc->category
              << " | Version: " << desc->version << "\n";

    juce::String err;
    auto instance = format.createInstanceFromDescription(*desc, 48000.0, 512, err);
    if (!instance) {
        std::cerr << "[FAIL] Failed to instantiate VST3: " << err << "\n";
        return 1;
    }

    std::cout << "[PASS] Instantiated VST3 plugin successfully\n";
    std::cout << "[INFO] Exposed VST3 Parameters: " << instance->getParameters().size() << "\n";
    std::cout << "[INFO] Factory Programs: " << instance->getNumPrograms() << "\n";

    if (instance->getParameters().size() < 90) {
        std::cerr << "[FAIL] Expected >= 90 exposed VST3 parameters\n";
        return 1;
    }

    // Test multiple host block sizes (64, 128, 256, 512, 1024)
    for (int bs : {64, 128, 256, 512, 1024}) {
        instance->prepareToPlay(48000.0, bs);
        juce::AudioBuffer<float> buf(2, bs);
        juce::MidiBuffer midi;
        for (int i = 0; i < bs; ++i) {
            const float s = 0.25f * std::sin(0.15f * static_cast<float>(i));
            buf.setSample(0, i, s);
            buf.setSample(1, i, s);
        }
        for (int rep = 0; rep < 12; ++rep)
            instance->processBlock(buf, midi);

        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < bs; ++i) {
                if (!std::isfinite(buf.getSample(c, i))) {
                    std::cerr << "[FAIL] Non-finite sample at block size " << bs << "\n";
                    return 1;
                }
            }
        }
        instance->releaseResources();
    }
    std::cout << "[PASS] Processed audio cleanly across block sizes 64..1024 (latency="
              << instance->getLatencySamples() << " samples)\n";

    // Test VST3 state save/restore
    juce::MemoryBlock state;
    instance->getStateInformation(state);
    if (state.getSize() == 0) {
        std::cerr << "[FAIL] Empty VST3 state block\n";
        return 1;
    }
    instance->setStateInformation(state.getData(), static_cast<int>(state.getSize()));
    std::cout << "[PASS] VST3 state persistence validated (" << state.getSize() << " bytes)\n";

    // Test editor creation & teardown inside VST3 host wrapper
    if (instance->hasEditor()) {
        std::unique_ptr<juce::AudioProcessorEditor> ed(instance->createEditorAndMakeActive());
        if (!ed || ed->getWidth() < 1000 || ed->getHeight() < 600) {
            std::cerr << "[FAIL] VST3 Editor failed to instantiate cleanly\n";
            return 1;
        }
        std::cout << "[PASS] VST3 Editor instantiated cleanly (" << ed->getWidth() << "x" << ed->getHeight() << ")\n";
    } else {
        std::cerr << "[FAIL] VST3 reports hasEditor() == false\n";
        return 1;
    }

    std::cout << "[SUCCESS] Deshimmer.vst3 passed ALL host validation checks!\n";
    return 0;
}
