#include "../src/PluginProcessor.h"
#include "../src/ui/PluginEditor.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <cmath>
#include <iostream>
#include <random>

using namespace deshimmer;

// ============================================================================
// Offscreen Visual QA Snapshot Renderer
// Feeds realistic musical + artifact-heavy stereo audio through the live DSP
// engine, then renders EVERY ONE of the 6 UI tabs to crisp PNGs for visual inspection!
// ============================================================================
class SnapshotApp : public juce::JUCEApplication {
public:
    const juce::String getApplicationName() override    { return "DeshimmerUISnapshot"; }
    const juce::String getApplicationVersion() override { return "1.0.0"; }

    void initialise(const juce::String& cmdLine) override {
        const juce::File outDir = cmdLine.trim().isNotEmpty()
            ? juce::File(cmdLine.trim())
            : juce::File::getCurrentWorkingDirectory().getChildFile("snapshots");
        outDir.createDirectory();

        DeshimmerAudioProcessor proc;
        proc.setCurrentProgram(19); // "20 - Complete AI-to-Master Chain" (rich active telemetry!)
        if (auto* p = proc.apvts().getParameter(ParamID::deqTimeFloor))
            p->setValueNotifyingHost(1.0f);
        if (auto* p = proc.apvts().getParameter(ParamID::deres))
            p->setValueNotifyingHost(p->convertTo0to1(0.75f));

        constexpr double sr = 48000.0;
        proc.prepareToPlay(sr, 512);

        // Feed 1.5 seconds of rich synthetic music + AI shimmer + 3.5 kHz whine + wandering partial
        constexpr int totalSamples = 48000 * 3 / 2;
        juce::AudioBuffer<float> audio(2, totalSamples);
        std::mt19937 rng(99);
        std::normal_distribution<float> noise(0.0f, 0.035f);
        double phase3 = 0.0;

        for (int i = 0; i < totalSamples; ++i) {
            const double t = static_cast<double>(i) / sr;
            const double wander = 16.0 * std::sin(2.0 * 3.14159265358979323846 * 2.0 * t);
            phase3 += 2.0 * 3.14159265358979323846 * (660.0 * std::exp2(wander / 1200.0)) / sr;

            // Bass + chord harmonics + transient pulse + 3.5 kHz whine + 6.2 kHz birdie
            const float envKick = std::exp(-static_cast<float>(std::fmod(t, 0.5)) * 12.0f);
            const float bass = 0.28f * envKick * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 75.0 * t));
            const float chord = 0.14f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 220.0 * t))
                              + 0.12f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 440.0 * t))
                              + 0.11f * std::sin(static_cast<float>(phase3))
                              + 0.10f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 880.0 * t))
                              + 0.08f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 1100.0 * t));
            const float whine = 0.16f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 3520.0 * t));
            const float birdie = 0.14f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 6150.0 * t));
            const float nL = noise(rng);
            const float nR = noise(rng);

            audio.setSample(0, i, bass + chord + whine + birdie + nL);
            audio.setSample(1, i, bass + chord * 0.92f + whine + birdie * 0.95f + nR);
        }

        juce::MidiBuffer midi;
        for (int pos = 0; pos < totalSamples; pos += 512) {
            const int n = std::min(512, totalSamples - pos);
            juce::AudioBuffer<float> block(2, n);
            block.copyFrom(0, 0, audio, 0, pos, n);
            block.copyFrom(1, 0, audio, 1, pos, n);
            proc.processBlock(block, midi);
        }

        // Instantiate Editor and snapshot all 6 tabs
        auto editor = std::make_unique<DeshimmerAudioProcessorEditor>(proc);
        editor->setSize(1280, 820);
        editor->resized();

        // Pump several telemetry refreshes so meter ballistics & mastering history populate cleanly
        for (int k = 0; k < 24; ++k)
            editor->refreshFromProcessor();

        const char* tabNames[6] = {
            "tab0_shimmer_denoise.png",
            "tab1_deres_expander.png",
            "tab2_phase_swish_hpss.png",
            "tab3_tonal_hf_resynth.png",
            "tab4_sound_goodizer.png",
            "tab5_mastering_output.png"
        };

        juce::PNGImageFormat pngFmt;
        for (int t = 0; t < 6; ++t) {
            editor->selectTab(t);
            editor->refreshFromProcessor();
            const auto img = editor->createComponentSnapshot(editor->getLocalBounds(), true, 1.5f);
            const auto file = outDir.getChildFile(tabNames[t]);
            file.deleteFile();
            if (auto stream = file.createOutputStream()) {
                pngFmt.writeImageToStream(img, *stream);
                std::cout << "Rendered " << file.getFullPathName() << " (" << img.getWidth() << "x" << img.getHeight() << ")\n";
            }
        }

        quit();
    }

    void shutdown() override {}
};

START_JUCE_APPLICATION(SnapshotApp)
