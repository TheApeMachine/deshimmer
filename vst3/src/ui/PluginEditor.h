#pragma once

#include "../PluginProcessor.h"
#include "ControlComponents.h"
#include "DeshimmerLookAndFeel.h"
#include "MeterStrip.h"
#include "ModulePanels.h"
#include "SpectrumDisplay.h"
#include "Theme.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <array>
#include <memory>

namespace deshimmer {

class DeshimmerAudioProcessorEditor : public juce::AudioProcessorEditor,
                                      private juce::Timer {
public:
    explicit DeshimmerAudioProcessorEditor(DeshimmerAudioProcessor& p);
    ~DeshimmerAudioProcessorEditor() override;

    void paint(juce::Graphics& g) override;
    void resized() override;

    // Public helper for programmatic tab selection (e.g. visual QA snapshots)
    void selectTab(int tabIndex);
    int activeTab() const noexcept { return activeTab_; }
    void refreshFromProcessor();

private:
    void timerCallback() override;
    void updateAuditionButtons(AuditionMode mode);
    void updateTabLeds(const EngineParams& p);
    void setTooltipText(const juce::String& text);
    void openPresetIoMenu();

    DeshimmerAudioProcessor& proc_;
    ui::DeshimmerLookAndFeel lnf_;

    // Top Command Bar controls
    juce::ComboBox presetBox_;
    juce::TextButton btnPresetIo_{"JSON"};
    juce::TextButton btnAB_{"A / B"};
    juce::TextButton btnCopyAB_{"A>B"};
    juce::TextButton btnAutoLearn_{"AUTO LEARN"};

    // Audition segmented bar (Output / Delta / Repair Diff / Bypass)
    juce::TextButton btnAudOut_{"OUT"};
    juce::TextButton btnAudDelta_{"DELTA"};
    juce::TextButton btnAudRep_{"REPAIR"};
    juce::TextButton btnAudByp_{"BYPASS"};

    // Global Mix & FFT Resolution
    juce::ComboBox fftBox_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> fftAttach_;
    std::unique_ptr<ui::StudioKnob> mixKnob_;

    // Center Visualizers
    ui::SpectrumDisplay spectrum_;
    ui::MeterStrip meters_;

    // 6 Module Tab Buttons
    std::array<std::unique_ptr<ui::ModuleTabButton>, 6> tabButtons_;
    int activeTab_ = 0;

    // 6 Module Decks
    std::unique_ptr<ui::ShimmerDenoisePanel> panelShimmer_;
    std::unique_ptr<ui::DeResExpanderPanel>  panelDeRes_;
    std::unique_ptr<ui::PhaseHpssPanel>      panelPhase_;
    std::unique_ptr<ui::TonalHfPanel>        panelTonal_;
    std::unique_ptr<ui::SoundGoodizerPanel>  panelGoodizer_;
    std::unique_ptr<ui::MasteringPanel>      panelMastering_;

    // Status & Tooltip Footer
    juce::String hoverTooltip_;
    juce::String statusMessage_;
    TelemetryFrame lastTelemetry_{};
    std::unique_ptr<juce::FileChooser> fileChooser_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DeshimmerAudioProcessorEditor)
};

} // namespace deshimmer
