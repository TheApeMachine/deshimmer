#include "PluginEditor.h"

namespace deshimmer {

DeshimmerAudioProcessorEditor::DeshimmerAudioProcessorEditor(DeshimmerAudioProcessor& p)
    : AudioProcessorEditor(&p),
      proc_(p),
      spectrum_(p.apvts()) {
    setLookAndFeel(&lnf_);

    // Smoothly resizable studio window (setSize called at end of constructor after all children exist!)
    setResizable(true, true);
    setResizeLimits(1120, 740, 1720, 1100);

    auto tipCb = [this](const juce::String& t) { setTooltipText(t); };

    // --- Preset Selector ---
    const auto& presets = getFactoryPresets();
    for (size_t i = 0; i < presets.size(); ++i)
        presetBox_.addItem(presets[i].name, static_cast<int>(i) + 1);
    presetBox_.setSelectedId(proc_.getCurrentProgram() + 1, juce::dontSendNotification);
    presetBox_.onChange = [this] {
        const int idx = presetBox_.getSelectedId() - 1;
        if (idx >= 0) {
            proc_.setCurrentProgram(idx);
            const auto& ps = getFactoryPresets();
            if (idx < static_cast<int>(ps.size()))
                statusMessage_ = ps[static_cast<size_t>(idx)].description;
            repaint();
        }
    };
    addAndMakeVisible(presetBox_);

    // JSON Import/Export button (compatible with Deshimmer ui_presets.json!)
    btnPresetIo_.onClick = [this] { openPresetIoMenu(); };
    addAndMakeVisible(btnPresetIo_);

    // A / B Compare
    btnAB_.setButtonText("SLOT A");
    btnAB_.setClickingTogglesState(false);
    btnAB_.onClick = [this] {
        proc_.toggleSlotAB();
        btnAB_.setButtonText(proc_.isSlotB() ? "SLOT B" : "SLOT A");
        btnAB_.setColour(juce::TextButton::buttonColourId,
                         proc_.isSlotB() ? ui::Theme::accentAmber.withAlpha(0.24f) : ui::Theme::bgCardRaised);
        btnAB_.setColour(juce::TextButton::textColourOffId,
                         proc_.isSlotB() ? ui::Theme::accentAmber : ui::Theme::textPrimary);
        btnCopyAB_.setButtonText(proc_.isSlotB() ? "B>A" : "A>B");
        statusMessage_ = proc_.isSlotB() ? "Switched to Compare Slot B" : "Switched to Compare Slot A";
        repaint();
    };
    addAndMakeVisible(btnAB_);

    btnCopyAB_.onClick = [this] {
        proc_.copyActiveSlotToOther();
        statusMessage_ = proc_.isSlotB() ? "Copied Slot B -> Slot A" : "Copied Slot A -> Slot B";
        repaint();
    };
    addAndMakeVisible(btnCopyAB_);

    // Real-Time AUTO LEARN Scene Analyzer trigger
    btnAutoLearn_.setColour(juce::TextButton::buttonColourId, ui::Theme::accentCyan.withAlpha(0.18f));
    btnAutoLearn_.setColour(juce::TextButton::textColourOffId, ui::Theme::accentCyan);
    btnAutoLearn_.onClick = [this] {
        proc_.triggerAutoLearn();
        statusMessage_ = "Auto-Learn listening... play 3.5 seconds of audio to auto-configure restoration & Goodizer.";
        repaint();
    };
    addAndMakeVisible(btnAutoLearn_);

    // Audition Segmented Buttons (OUT / DELTA / REPAIR / BYPASS)
    auto setupAud = [this](juce::TextButton& b, AuditionMode mode, juce::Colour onCol) {
        b.setClickingTogglesState(false);
        b.setColour(juce::TextButton::buttonOnColourId, onCol.withAlpha(0.28f));
        b.setColour(juce::TextButton::textColourOnId, onCol.brighter(0.2f));
        b.onClick = [this, mode] {
            if (auto* audParam = proc_.apvts().getParameter(ParamID::auditionMode))
                audParam->setValueNotifyingHost(audParam->convertTo0to1(static_cast<float>(mode)));
            updateAuditionButtons(mode);
        };
        addAndMakeVisible(b);
    };
    setupAud(btnAudOut_,   AuditionMode::Output,      ui::Theme::accentCyan);
    setupAud(btnAudDelta_, AuditionMode::DeltaTotal,  ui::Theme::accentCoral);
    setupAud(btnAudRep_,   AuditionMode::DeltaRepair, ui::Theme::accentAmber);
    setupAud(btnAudByp_,   AuditionMode::Bypass,      ui::Theme::textSecondary);

    // FFT Resolution selector
    fftBox_.addItem("1024 Fast",     1);
    fftBox_.addItem("2048 Balanced", 2);
    fftBox_.addItem("4096 Surgical", 3);
    addAndMakeVisible(fftBox_);
    fftAttach_ = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(
        proc_.apvts(), ParamID::fftMode, fftBox_);

    // Master Mix Knob in top bar (compact)
    mixKnob_ = std::make_unique<ui::StudioKnob>(
        proc_.apvts(), ParamID::mix, "MIX", ui::ValueFormat::Percent,
        ui::Theme::accentCyan,
        "Wet/Dry blend against exact latency-aligned dry audio (0% = bit-exact bypass).", tipCb);
    addAndMakeVisible(*mixKnob_);

    // Visualizers
    addAndMakeVisible(spectrum_);
    addAndMakeVisible(meters_);

    // 6 Color-Coded Studio Module Tabs
    struct TabSpec { const char* title; juce::Colour accent; };
    const std::array<TabSpec, 6> specs{{
        {"SHIMMER & DENOISE",  ui::Theme::accentCyan},
        {"DE-RES & EXPANDER",  ui::Theme::accentAmber},
        {"PHASE, SWISH & HPSS",ui::Theme::accentViolet},
        {"TONAL & HF RESYNTH", ui::Theme::accentIndigo},
        {"SOUND GOODIZER",     ui::Theme::accentEmerald},
        {"MASTERING & OUTPUT", ui::Theme::accentCoral},
    }};
    for (int i = 0; i < 6; ++i) {
        tabButtons_[static_cast<size_t>(i)] =
            std::make_unique<ui::ModuleTabButton>(specs[static_cast<size_t>(i)].title,
                                                  specs[static_cast<size_t>(i)].accent);
        tabButtons_[static_cast<size_t>(i)]->onClick = [this, i] { selectTab(i); };
        addAndMakeVisible(*tabButtons_[static_cast<size_t>(i)]);
    }

    // 6 Module Deck Panels
    panelShimmer_   = std::make_unique<ui::ShimmerDenoisePanel>(proc_.apvts(), tipCb);
    panelDeRes_     = std::make_unique<ui::DeResExpanderPanel>(proc_.apvts(), tipCb);
    panelPhase_     = std::make_unique<ui::PhaseHpssPanel>(proc_.apvts(), tipCb);
    panelTonal_     = std::make_unique<ui::TonalHfPanel>(proc_.apvts(), tipCb);
    panelGoodizer_  = std::make_unique<ui::SoundGoodizerPanel>(proc_.apvts(), tipCb);
    panelMastering_ = std::make_unique<ui::MasteringPanel>(proc_.apvts(), tipCb);

    addChildComponent(*panelShimmer_);
    addChildComponent(*panelDeRes_);
    addChildComponent(*panelPhase_);
    addChildComponent(*panelTonal_);
    addChildComponent(*panelGoodizer_);
    addChildComponent(*panelMastering_);

    selectTab(0);
    statusMessage_ = "Ready  |  Drag frequency handles directly on the spectrum or click AUTO LEARN while playing audio.";
    setSize(1280, 820);
    refreshFromProcessor();

    startTimerHz(60);
}

DeshimmerAudioProcessorEditor::~DeshimmerAudioProcessorEditor() {
    stopTimer();
    setLookAndFeel(nullptr);
}

void DeshimmerAudioProcessorEditor::selectTab(int tabIndex) {
    activeTab_ = juce::jlimit(0, 5, tabIndex);
    for (int i = 0; i < 6; ++i)
        tabButtons_[static_cast<size_t>(i)]->setSelected(i == activeTab_);

    panelShimmer_->setVisible(activeTab_ == 0);
    panelDeRes_->setVisible(activeTab_ == 1);
    panelPhase_->setVisible(activeTab_ == 2);
    panelTonal_->setVisible(activeTab_ == 3);
    panelGoodizer_->setVisible(activeTab_ == 4);
    panelMastering_->setVisible(activeTab_ == 5);

    spectrum_.setActiveTab(activeTab_);
    repaint();
}

void DeshimmerAudioProcessorEditor::updateAuditionButtons(AuditionMode mode) {
    btnAudOut_.setToggleState(mode == AuditionMode::Output, juce::dontSendNotification);
    btnAudDelta_.setToggleState(mode == AuditionMode::DeltaTotal, juce::dontSendNotification);
    btnAudRep_.setToggleState(mode == AuditionMode::DeltaRepair, juce::dontSendNotification);
    btnAudByp_.setToggleState(mode == AuditionMode::Bypass, juce::dontSendNotification);
}

void DeshimmerAudioProcessorEditor::updateTabLeds(const EngineParams& p) {
    tabButtons_[0]->setModuleActive(p.shimmerEnabled || p.denoise > 1.0e-3f || p.noiseResynth > 1.0e-3f);
    tabButtons_[1]->setModuleActive(p.deres > 1.0e-3f || p.expander);
    tabButtons_[2]->setModuleActive(p.swishRepair > 1.0e-3f || p.phaseBlur > 1.0e-3f || p.hfDecorrelate > 1.0e-3f || p.hpss);
    tabButtons_[3]->setModuleActive(p.tonalRepair > 1.0e-3f || p.hfResynth);
    tabButtons_[4]->setModuleActive(p.enhance && (p.tonalBalance > 1.0e-3f || p.transientPunch > 1.0e-3f ||
                                                  p.bassMono || p.bassTighten > 1.0e-3f ||
                                                  std::abs(p.stereoWidth - 1.0f) > 1.0e-3f ||
                                                  p.stereoSafeMono || p.harmonicEnhance > 1.0e-3f));
    tabButtons_[5]->setModuleActive(p.masterEnabled);
}

void DeshimmerAudioProcessorEditor::setTooltipText(const juce::String& text) {
    if (hoverTooltip_ != text) {
        hoverTooltip_ = text;
        repaint(0, getHeight() - 30, getWidth(), 30);
    }
}

void DeshimmerAudioProcessorEditor::refreshFromProcessor() {
    if (proc_.pollAndApplyAutoLearn()) {
        statusMessage_ = proc_.lastAutoLearnSummary();
        repaint();
    }

    const auto params = proc_.readParamsSnapshot();
    updateAuditionButtons(params.auditionMode);
    updateTabLeds(params);

    if (proc_.telemetry().readLatest(lastTelemetry_)) {
        spectrum_.updateTelemetry(lastTelemetry_, params);
        meters_.updateTelemetry(lastTelemetry_);
        panelTonal_->updateTelemetry(lastTelemetry_);
        panelMastering_->updateTelemetry(lastTelemetry_);

        if (lastTelemetry_.autoLearnActive) {
            const int pct = static_cast<int>(std::lround(lastTelemetry_.autoLearnProgress * 100.0f));
            btnAutoLearn_.setButtonText("LEARN " + juce::String(pct) + "%");
            btnAutoLearn_.setColour(juce::TextButton::buttonColourId, ui::Theme::accentAmber.withAlpha(0.28f));
            btnAutoLearn_.setColour(juce::TextButton::textColourOffId, ui::Theme::accentAmber);
        } else {
            btnAutoLearn_.setButtonText("AUTO LEARN");
            btnAutoLearn_.setColour(juce::TextButton::buttonColourId, ui::Theme::accentCyan.withAlpha(0.18f));
            btnAutoLearn_.setColour(juce::TextButton::textColourOffId, ui::Theme::accentCyan);
        }
    } else {
        spectrum_.updateTelemetry(lastTelemetry_, params);
    }
}

void DeshimmerAudioProcessorEditor::timerCallback() {
    refreshFromProcessor();
}

void DeshimmerAudioProcessorEditor::openPresetIoMenu() {
    juce::PopupMenu menu;
    menu.addItem(1, "Import Deshimmer JSON Preset...");
    menu.addItem(2, "Export Current Settings to JSON...");
    menu.addSeparator();
    menu.addItem(3, "Reset All Parameters to Factory Defaults");

    menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(btnPresetIo_),
                       [this](int result) {
        if (result == 1) {
            fileChooser_ = std::make_unique<juce::FileChooser>("Import Deshimmer Preset JSON", juce::File(), "*.json");
            fileChooser_->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                      [this](const juce::FileChooser& fc) {
                const auto f = fc.getResult();
                if (f.existsAsFile()) {
                    if (importJsonToApvts(proc_.apvts(), f.loadFileAsString()))
                        statusMessage_ = "Imported JSON preset: " + f.getFileName();
                    else
                        statusMessage_ = "Failed to parse preset JSON: " + f.getFileName();
                    repaint();
                }
            });
        } else if (result == 2) {
            fileChooser_ = std::make_unique<juce::FileChooser>("Export Deshimmer Preset JSON",
                                                               juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
                                                                   .getChildFile("deshimmer_preset.json"),
                                                               "*.json");
            fileChooser_->launchAsync(juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles,
                                      [this](const juce::FileChooser& fc) {
                const auto f = fc.getResult();
                if (f != juce::File()) {
                    const auto json = exportApvtsToJson(proc_.apvts(), f.getFileNameWithoutExtension(), "Exported from Deshimmer VST3");
                    if (f.replaceWithText(json))
                        statusMessage_ = "Saved preset JSON: " + f.getFileName();
                    repaint();
                }
            });
        } else if (result == 3) {
            resetParamsToDefaults(proc_.apvts());
            statusMessage_ = "Reset all parameters to factory defaults.";
            repaint();
        }
    });
}

void DeshimmerAudioProcessorEditor::paint(juce::Graphics& g) {
    // 1. Main Obsidian Chassis
    g.fillAll(ui::Theme::bgChassis);

    // 2. Top Command Bar surface
    auto topBar = getLocalBounds().removeFromTop(64);
    juce::ColourGradient hdrGrad(ui::Theme::bgHeader.brighter(0.05f), 0.0f, 0.0f,
                                 ui::Theme::bgHeader, 0.0f, 64.0f, false);
    g.setGradientFill(hdrGrad);
    g.fillRect(topBar);
    g.setColour(ui::Theme::borderSubtle);
    g.drawHorizontalLine(63, 0.0f, static_cast<float>(getWidth()));

    // Custom Brand Prism Logo & Title
    ui::Theme::drawPrismLogo(g, juce::Rectangle<float>(14.0f, 14.0f, 36.0f, 36.0f));

    g.setFont(ui::Theme::fontTitle(17.0f));
    g.setColour(ui::Theme::textPrimary);
    g.drawText("DESHIMMER", 58, 12, 130, 22, juce::Justification::centredLeft);

    g.setFont(ui::Theme::fontSection(8.5f));
    g.setColour(ui::Theme::accentCyan.withAlpha(0.85f));
    g.drawText("SPECTRAL RESTORATION ENGINE", 58, 34, 175, 14, juce::Justification::centredLeft);

    // 3. Bottom Status & Interactive Tooltip Footer
    auto footer = getLocalBounds().removeFromBottom(28);
    g.setColour(ui::Theme::bgHeader);
    g.fillRect(footer);
    g.setColour(ui::Theme::borderSubtle);
    g.drawHorizontalLine(footer.getY(), 0.0f, static_cast<float>(getWidth()));

    const juce::String leftMsg = hoverTooltip_.isNotEmpty() ? hoverTooltip_ : statusMessage_;
    g.setFont(ui::Theme::fontLabel(11.0f));
    g.setColour(hoverTooltip_.isNotEmpty() ? ui::Theme::accentCyan : ui::Theme::textSecondary);
    g.drawText(leftMsg, footer.reduced(12, 0).withTrimmedRight(260), juce::Justification::centredLeft, true);

    // Right side latency & engine telemetry readout
    const double sr = std::max(8000.0, lastTelemetry_.sampleRate);
    const double latMs = 1000.0 * static_cast<double>(lastTelemetry_.latencySamples) / sr;
    const juce::String rightMeta = juce::String(sr / 1000.0, 1) + " kHz  |  PDC "
                                 + juce::String(lastTelemetry_.latencySamples) + " smpl ("
                                 + juce::String(latMs, 1) + " ms)  |  VST3";
    g.setFont(ui::Theme::fontMono(10.0f));
    g.setColour(ui::Theme::textMuted);
    g.drawText(rightMeta, footer.reduced(12, 0), juce::Justification::centredRight, false);
}

void DeshimmerAudioProcessorEditor::resized() {
    if (!mixKnob_ || !panelShimmer_ || !panelMastering_)
        return;

    auto area = getLocalBounds();

    // --- 1. Top Command Bar (64 px) ---
    auto topBar = area.removeFromTop(64).reduced(12, 8);
    topBar.removeFromLeft(224); // logo & title area

    // Right-aligned Master MIX knob
    mixKnob_->setBounds(topBar.removeFromRight(62).expanded(0, 3));
    topBar.removeFromRight(10);

    // FFT resolution box
    fftBox_.setBounds(topBar.removeFromRight(116).withSizeKeepingCentre(116, 28));
    topBar.removeFromRight(10);

    // Audition segmented bar (OUT / DELTA / REPAIR / BYPASS)
    auto audGroup = topBar.removeFromRight(224).withSizeKeepingCentre(224, 28);
    const int aw = audGroup.getWidth() / 4;
    btnAudOut_.setBounds(audGroup.removeFromLeft(aw).reduced(1, 0));
    btnAudDelta_.setBounds(audGroup.removeFromLeft(aw).reduced(1, 0));
    btnAudRep_.setBounds(audGroup.removeFromLeft(aw).reduced(1, 0));
    btnAudByp_.setBounds(audGroup.reduced(1, 0));
    topBar.removeFromRight(10);

    // AUTO LEARN button
    btnAutoLearn_.setBounds(topBar.removeFromRight(98).withSizeKeepingCentre(98, 28));
    topBar.removeFromRight(8);

    // A/B & Copy buttons
    btnCopyAB_.setBounds(topBar.removeFromRight(42).withSizeKeepingCentre(42, 28));
    topBar.removeFromRight(4);
    btnAB_.setBounds(topBar.removeFromRight(62).withSizeKeepingCentre(62, 28));
    topBar.removeFromRight(8);

    // JSON I/O button
    btnPresetIo_.setBounds(topBar.removeFromRight(46).withSizeKeepingCentre(46, 28));
    topBar.removeFromRight(6);

    // Preset Dropdown fills remaining central bar
    presetBox_.setBounds(topBar.withSizeKeepingCentre(std::max(160, topBar.getWidth()), 28));

    // --- 2. Footer (28 px) ---
    area.removeFromBottom(28);

    // Main content margin
    area = area.reduced(10, 8);

    // --- 3. Hero Spectrum + Right Metering Strip (~40% of content height) ---
    const int vizH = juce::jlimit(250, 320, static_cast<int>(static_cast<float>(area.getHeight()) * 0.405f));
    auto vizArea = area.removeFromTop(vizH);
    meters_.setBounds(vizArea.removeFromRight(236));
    vizArea.removeFromRight(8);
    spectrum_.setBounds(vizArea);

    area.removeFromTop(8);

    // --- 4. Module Tab Bar (34 px) ---
    auto tabRow = area.removeFromTop(34);
    const int tabGap = 6;
    const int tabW = (tabRow.getWidth() - tabGap * 5) / 6;
    for (int i = 0; i < 6; ++i) {
        tabButtons_[static_cast<size_t>(i)]->setBounds(tabRow.removeFromLeft(tabW));
        if (i < 5) tabRow.removeFromLeft(tabGap);
    }

    area.removeFromTop(8);

    // --- 5. Active Module Deck ---
    panelShimmer_->setBounds(area);
    panelDeRes_->setBounds(area);
    panelPhase_->setBounds(area);
    panelTonal_->setBounds(area);
    panelGoodizer_->setBounds(area);
    panelMastering_->setBounds(area);
}

} // namespace deshimmer
