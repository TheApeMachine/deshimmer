#pragma once

#include "PluginParams.h"
#include "PluginPresets.h"
#include "Telemetry.h"
#include "dsp/DeshimmerEngine.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>

namespace deshimmer {

class DeshimmerAudioProcessor : public juce::AudioProcessor {
public:
    DeshimmerAudioProcessor();
    ~DeshimmerAudioProcessor() override = default;

    // AudioProcessor lifecycle
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    // Editor
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    // Metadata
    const juce::String getName() const override { return "Deshimmer"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override;

    // Programs / Factory Presets
    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram(int index) override;
    const juce::String getProgramName(int index) override;
    void changeProgramName(int index, const juce::String& newName) override;

    // State persistence (VST3 / AU / Standalone)
    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // Public API for Editor & Tests
    juce::AudioProcessorValueTreeState& apvts() noexcept { return apvts_; }
    const juce::AudioProcessorValueTreeState& apvts() const noexcept { return apvts_; }
    TelemetryBridge& telemetry() noexcept { return telemetry_; }
    const TelemetryBridge& telemetry() const noexcept { return telemetry_; }

    EngineParams readParamsSnapshot() const noexcept;

    // A/B Compare slots
    bool isSlotB() const noexcept { return isSlotB_; }
    void toggleSlotAB();
    void copyActiveSlotToOther();

    // Real-Time Auto-Learn Scene Analyzer trigger & message-thread polling
    void triggerAutoLearn() noexcept;
    bool pollAndApplyAutoLearn();
    juce::String lastAutoLearnSummary() const { return lastAutoLearnSummary_; }

    void resetAllState() noexcept { engine_.reset(); }

private:
    void cacheParamPointers();
    void applyAutoLearnResult(const dsp::AutoLearnResult& r);

    juce::AudioProcessorValueTreeState apvts_;
    dsp::DeshimmerEngine engine_;
    TelemetryBridge telemetry_;

    int currentProgram_ = 1; // "02 - Default Shimmer (Recommended Start)"
    double lastSampleRate_ = 48000.0;
    int lastBlockSize_ = 512;
    int lastReportedLatency_ = -1;
    FftMode activeFftMode_ = FftMode::Balanced2048;

    // A/B state trees
    juce::ValueTree slotAState_;
    juce::ValueTree slotBState_;
    bool isSlotB_ = false;

    std::atomic<bool> pendingAutoLearn_{false};
    juce::String lastAutoLearnSummary_;

    // Cached raw atomic parameter pointers (zero string lookup on audio thread!)
    struct ParamPtrs {
        std::atomic<float>* mix = nullptr;
        std::atomic<float>* auditionMode = nullptr;
        std::atomic<float>* fftMode = nullptr;
        std::atomic<float>* enhance = nullptr;
        std::atomic<float>* alignLr = nullptr;
        std::atomic<float>* balanceLr = nullptr;
        std::atomic<float>* dynamicCarver = nullptr;
        std::atomic<float>* carverSlope = nullptr;

        std::atomic<float>* temporalMasking = nullptr;
        std::atomic<float>* maskDecayMs = nullptr;
        std::atomic<float>* maskFlatGate = nullptr;
        std::atomic<float>* totalAttCapDb = nullptr;
        std::atomic<float>* nuclearMode = nullptr;
        std::atomic<float>* msProcess = nullptr;
        std::atomic<float>* msSideScale = nullptr;
        std::atomic<float>* fluxThrDb = nullptr;
        std::atomic<float>* fluxRangeDb = nullptr;

        std::atomic<float>* shimmerEnabled = nullptr;
        std::atomic<float>* startHz = nullptr;
        std::atomic<float>* endHz = nullptr;
        std::atomic<float>* edgeHz = nullptr;
        std::atomic<float>* flatStart = nullptr;
        std::atomic<float>* flatEnd = nullptr;
        std::atomic<float>* freqMedBins = nullptr;
        std::atomic<float>* thrDb = nullptr;
        std::atomic<float>* slope = nullptr;
        std::atomic<float>* densityLo = nullptr;
        std::atomic<float>* densityHi = nullptr;
        std::atomic<float>* magnitudeInpaint = nullptr;
        std::atomic<float>* noiseResynth = nullptr;

        std::atomic<float>* denoise = nullptr;
        std::atomic<float>* dnStartHz = nullptr;
        std::atomic<float>* dnEndHz = nullptr;
        std::atomic<float>* dnEdgeHz = nullptr;
        std::atomic<float>* dnFloorDb = nullptr;
        std::atomic<float>* dnPsdSmoothMs = nullptr;
        std::atomic<float>* dnMinwinMs = nullptr;
        std::atomic<float>* dnUpDbPerS = nullptr;
        std::atomic<float>* dnAttackMs = nullptr;
        std::atomic<float>* dnReleaseMs = nullptr;
        std::atomic<float>* dnFreqSmoothBins = nullptr;

        std::atomic<float>* deres = nullptr;
        std::atomic<float>* deqStartHz = nullptr;
        std::atomic<float>* deqEndHz = nullptr;
        std::atomic<float>* deqEdgeHz = nullptr;
        std::atomic<float>* deqFreqMedBins = nullptr;
        std::atomic<float>* deqThrDb = nullptr;
        std::atomic<float>* deqSlope = nullptr;
        std::atomic<float>* deqMaxAttDb = nullptr;
        std::atomic<float>* deqDensityLo = nullptr;
        std::atomic<float>* deqDensityHi = nullptr;
        std::atomic<float>* deqPersistMs = nullptr;
        std::atomic<float>* deqPersistThrDb = nullptr;
        std::atomic<float>* deqFreqSmoothBins = nullptr;
        std::atomic<float>* deqTonalBoostDb = nullptr;
        std::atomic<float>* deqInpaint = nullptr;
        std::atomic<float>* deqTimeFloor = nullptr;
        std::atomic<float>* deqFloorSmoothMs = nullptr;
        std::atomic<float>* deqFloorRiseDbPerS = nullptr;
        std::atomic<float>* deqFloorThrDb = nullptr;

        std::atomic<float>* expander = nullptr;
        std::atomic<float>* expStartHz = nullptr;
        std::atomic<float>* expEndHz = nullptr;
        std::atomic<float>* expThresholdDb = nullptr;
        std::atomic<float>* expRatio = nullptr;
        std::atomic<float>* expAttackMs = nullptr;
        std::atomic<float>* expReleaseMs = nullptr;

        std::atomic<float>* hpss = nullptr;
        std::atomic<float>* hpssStartHz = nullptr;
        std::atomic<float>* hpssEndHz = nullptr;
        std::atomic<float>* hpssTimeFrames = nullptr;
        std::atomic<float>* hpssFreqBins = nullptr;
        std::atomic<float>* hpssHarmonicOnly = nullptr;
        std::atomic<float>* hpssProtectPerc = nullptr;

        std::atomic<float>* phaseBlur = nullptr;
        std::atomic<float>* pbStartHz = nullptr;
        std::atomic<float>* pbEndHz = nullptr;
        std::atomic<float>* pbHarmonicOnly = nullptr;

        std::atomic<float>* swishRepair = nullptr;
        std::atomic<float>* swishStartHz = nullptr;
        std::atomic<float>* swishEndHz = nullptr;
        std::atomic<float>* swishTimeAmt = nullptr;
        std::atomic<float>* swishFreqAmt = nullptr;
        std::atomic<float>* swishTimeWin = nullptr;
        std::atomic<float>* swishFreqWin = nullptr;
        std::atomic<float>* swishTransProtect = nullptr;
        std::atomic<float>* swishHarmProtect = nullptr;

        std::atomic<float>* hfDecorrelate = nullptr;
        std::atomic<float>* hfDecStartHz = nullptr;
        std::atomic<float>* hfDecEndHz = nullptr;

        std::atomic<float>* tonalRepair = nullptr;
        std::atomic<float>* tonalMaxShiftCents = nullptr;

        std::atomic<float>* hfResynth = nullptr;
        std::atomic<float>* hfLpHz = nullptr;
        std::atomic<float>* hfSrcLoHz = nullptr;
        std::atomic<float>* hfSrcHiHz = nullptr;
        std::atomic<float>* hfDrive = nullptr;
        std::atomic<float>* hfHpHz = nullptr;
        std::atomic<float>* hfMix = nullptr;
        std::atomic<float>* hfTiltLpHz = nullptr;
        std::atomic<float>* hfConfidenceBlend = nullptr;

        std::atomic<float>* tonalBalance = nullptr;
        std::atomic<float>* tbLowDb = nullptr;
        std::atomic<float>* tbLowMidDb = nullptr;
        std::atomic<float>* tbMidDb = nullptr;
        std::atomic<float>* tbPresenceDb = nullptr;
        std::atomic<float>* tbAirDb = nullptr;

        std::atomic<float>* transientPunch = nullptr;
        std::atomic<float>* punchAttackBoostDb = nullptr;
        std::atomic<float>* punchLow = nullptr;
        std::atomic<float>* punchHigh = nullptr;

        std::atomic<float>* bassMono = nullptr;
        std::atomic<float>* bassMonoHz = nullptr;
        std::atomic<float>* bassTighten = nullptr;

        std::atomic<float>* stereoWidth = nullptr;
        std::atomic<float>* stereoSafeMono = nullptr;

        std::atomic<float>* harmonicEnhance = nullptr;
        std::atomic<float>* harmonicStartHz = nullptr;

        std::atomic<float>* masterEnabled = nullptr;
        std::atomic<float>* dcRemove = nullptr;
        std::atomic<float>* hpHz = nullptr;
        std::atomic<float>* autoLevel = nullptr;
        std::atomic<float>* targetLufs = nullptr;
        std::atomic<float>* normMaxGainDb = nullptr;
        std::atomic<float>* normMaxAttenDb = nullptr;
        std::atomic<float>* outputTrimDb = nullptr;
        std::atomic<float>* ceilingDbtp = nullptr;
        std::atomic<float>* limLookaheadMs = nullptr;
        std::atomic<float>* limReleaseMs = nullptr;
        std::atomic<float>* tpOs = nullptr;
    } ptrs_;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DeshimmerAudioProcessor)
};

} // namespace deshimmer
