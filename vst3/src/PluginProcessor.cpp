#include "PluginProcessor.h"
#ifndef DESHIMMER_HEADLESS_TEST
#include "ui/PluginEditor.h"
#endif

namespace deshimmer {

DeshimmerAudioProcessor::DeshimmerAudioProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      apvts_(*this, nullptr, "DESHIMMER_STATE", createParameterLayout()) {
    cacheParamPointers();
    slotAState_ = apvts_.copyState();
    slotBState_ = apvts_.copyState();
}

void DeshimmerAudioProcessor::cacheParamPointers() {
    auto get = [this](const char* id) { return apvts_.getRawParameterValue(id); };

    ptrs_.mix                = get(ParamID::mix);
    ptrs_.auditionMode       = get(ParamID::auditionMode);
    ptrs_.fftMode            = get(ParamID::fftMode);
    ptrs_.enhance            = get(ParamID::enhance);
    ptrs_.alignLr            = get(ParamID::alignLr);
    ptrs_.balanceLr          = get(ParamID::balanceLr);
    ptrs_.dynamicCarver      = get(ParamID::dynamicCarver);
    ptrs_.carverSlope        = get(ParamID::carverSlope);

    ptrs_.temporalMasking    = get(ParamID::temporalMasking);
    ptrs_.maskDecayMs        = get(ParamID::maskDecayMs);
    ptrs_.maskFlatGate       = get(ParamID::maskFlatGate);
    ptrs_.totalAttCapDb      = get(ParamID::totalAttCapDb);
    ptrs_.nuclearMode        = get(ParamID::nuclearMode);
    ptrs_.msProcess          = get(ParamID::msProcess);
    ptrs_.msSideScale        = get(ParamID::msSideScale);
    ptrs_.fluxThrDb          = get(ParamID::fluxThrDb);
    ptrs_.fluxRangeDb        = get(ParamID::fluxRangeDb);

    ptrs_.shimmerEnabled     = get(ParamID::shimmerEnabled);
    ptrs_.startHz            = get(ParamID::startHz);
    ptrs_.endHz              = get(ParamID::endHz);
    ptrs_.edgeHz             = get(ParamID::edgeHz);
    ptrs_.flatStart          = get(ParamID::flatStart);
    ptrs_.flatEnd            = get(ParamID::flatEnd);
    ptrs_.freqMedBins        = get(ParamID::freqMedBins);
    ptrs_.thrDb              = get(ParamID::thrDb);
    ptrs_.slope              = get(ParamID::slope);
    ptrs_.densityLo          = get(ParamID::densityLo);
    ptrs_.densityHi          = get(ParamID::densityHi);
    ptrs_.magnitudeInpaint   = get(ParamID::magnitudeInpaint);
    ptrs_.noiseResynth       = get(ParamID::noiseResynth);

    ptrs_.denoise            = get(ParamID::denoise);
    ptrs_.dnStartHz          = get(ParamID::dnStartHz);
    ptrs_.dnEndHz            = get(ParamID::dnEndHz);
    ptrs_.dnEdgeHz           = get(ParamID::dnEdgeHz);
    ptrs_.dnFloorDb          = get(ParamID::dnFloorDb);
    ptrs_.dnPsdSmoothMs      = get(ParamID::dnPsdSmoothMs);
    ptrs_.dnMinwinMs         = get(ParamID::dnMinwinMs);
    ptrs_.dnUpDbPerS         = get(ParamID::dnUpDbPerS);
    ptrs_.dnAttackMs         = get(ParamID::dnAttackMs);
    ptrs_.dnReleaseMs        = get(ParamID::dnReleaseMs);
    ptrs_.dnFreqSmoothBins   = get(ParamID::dnFreqSmoothBins);

    ptrs_.deres              = get(ParamID::deres);
    ptrs_.deqStartHz         = get(ParamID::deqStartHz);
    ptrs_.deqEndHz           = get(ParamID::deqEndHz);
    ptrs_.deqEdgeHz          = get(ParamID::deqEdgeHz);
    ptrs_.deqFreqMedBins     = get(ParamID::deqFreqMedBins);
    ptrs_.deqThrDb           = get(ParamID::deqThrDb);
    ptrs_.deqSlope           = get(ParamID::deqSlope);
    ptrs_.deqMaxAttDb        = get(ParamID::deqMaxAttDb);
    ptrs_.deqDensityLo       = get(ParamID::deqDensityLo);
    ptrs_.deqDensityHi       = get(ParamID::deqDensityHi);
    ptrs_.deqPersistMs       = get(ParamID::deqPersistMs);
    ptrs_.deqPersistThrDb    = get(ParamID::deqPersistThrDb);
    ptrs_.deqFreqSmoothBins  = get(ParamID::deqFreqSmoothBins);
    ptrs_.deqTonalBoostDb    = get(ParamID::deqTonalBoostDb);
    ptrs_.deqInpaint         = get(ParamID::deqInpaint);
    ptrs_.deqTimeFloor       = get(ParamID::deqTimeFloor);
    ptrs_.deqFloorSmoothMs   = get(ParamID::deqFloorSmoothMs);
    ptrs_.deqFloorRiseDbPerS = get(ParamID::deqFloorRiseDbPerS);
    ptrs_.deqFloorThrDb      = get(ParamID::deqFloorThrDb);

    ptrs_.expander           = get(ParamID::expander);
    ptrs_.expStartHz         = get(ParamID::expStartHz);
    ptrs_.expEndHz           = get(ParamID::expEndHz);
    ptrs_.expThresholdDb     = get(ParamID::expThresholdDb);
    ptrs_.expRatio           = get(ParamID::expRatio);
    ptrs_.expAttackMs        = get(ParamID::expAttackMs);
    ptrs_.expReleaseMs       = get(ParamID::expReleaseMs);

    ptrs_.hpss               = get(ParamID::hpss);
    ptrs_.hpssStartHz        = get(ParamID::hpssStartHz);
    ptrs_.hpssEndHz          = get(ParamID::hpssEndHz);
    ptrs_.hpssTimeFrames     = get(ParamID::hpssTimeFrames);
    ptrs_.hpssFreqBins       = get(ParamID::hpssFreqBins);
    ptrs_.hpssHarmonicOnly   = get(ParamID::hpssHarmonicOnly);
    ptrs_.hpssProtectPerc    = get(ParamID::hpssProtectPerc);

    ptrs_.phaseBlur          = get(ParamID::phaseBlur);
    ptrs_.pbStartHz          = get(ParamID::pbStartHz);
    ptrs_.pbEndHz            = get(ParamID::pbEndHz);
    ptrs_.pbHarmonicOnly     = get(ParamID::pbHarmonicOnly);

    ptrs_.swishRepair        = get(ParamID::swishRepair);
    ptrs_.swishStartHz       = get(ParamID::swishStartHz);
    ptrs_.swishEndHz         = get(ParamID::swishEndHz);
    ptrs_.swishTimeAmt       = get(ParamID::swishTimeAmt);
    ptrs_.swishFreqAmt       = get(ParamID::swishFreqAmt);
    ptrs_.swishTimeWin       = get(ParamID::swishTimeWin);
    ptrs_.swishFreqWin       = get(ParamID::swishFreqWin);
    ptrs_.swishTransProtect  = get(ParamID::swishTransProtect);
    ptrs_.swishHarmProtect   = get(ParamID::swishHarmProtect);

    ptrs_.hfDecorrelate      = get(ParamID::hfDecorrelate);
    ptrs_.hfDecStartHz       = get(ParamID::hfDecStartHz);
    ptrs_.hfDecEndHz         = get(ParamID::hfDecEndHz);

    ptrs_.tonalRepair        = get(ParamID::tonalRepair);
    ptrs_.tonalMaxShiftCents = get(ParamID::tonalMaxShiftCents);

    ptrs_.hfResynth          = get(ParamID::hfResynth);
    ptrs_.hfLpHz             = get(ParamID::hfLpHz);
    ptrs_.hfSrcLoHz          = get(ParamID::hfSrcLoHz);
    ptrs_.hfSrcHiHz          = get(ParamID::hfSrcHiHz);
    ptrs_.hfDrive            = get(ParamID::hfDrive);
    ptrs_.hfHpHz             = get(ParamID::hfHpHz);
    ptrs_.hfMix              = get(ParamID::hfMix);
    ptrs_.hfTiltLpHz         = get(ParamID::hfTiltLpHz);
    ptrs_.hfConfidenceBlend  = get(ParamID::hfConfidenceBlend);

    ptrs_.tonalBalance       = get(ParamID::tonalBalance);
    ptrs_.tbLowDb            = get(ParamID::tbLowDb);
    ptrs_.tbLowMidDb         = get(ParamID::tbLowMidDb);
    ptrs_.tbMidDb            = get(ParamID::tbMidDb);
    ptrs_.tbPresenceDb       = get(ParamID::tbPresenceDb);
    ptrs_.tbAirDb            = get(ParamID::tbAirDb);

    ptrs_.transientPunch     = get(ParamID::transientPunch);
    ptrs_.punchAttackBoostDb = get(ParamID::punchAttackBoostDb);
    ptrs_.punchLow           = get(ParamID::punchLow);
    ptrs_.punchHigh          = get(ParamID::punchHigh);

    ptrs_.bassMono           = get(ParamID::bassMono);
    ptrs_.bassMonoHz         = get(ParamID::bassMonoHz);
    ptrs_.bassTighten        = get(ParamID::bassTighten);

    ptrs_.stereoWidth        = get(ParamID::stereoWidth);
    ptrs_.stereoSafeMono     = get(ParamID::stereoSafeMono);

    ptrs_.harmonicEnhance    = get(ParamID::harmonicEnhance);
    ptrs_.harmonicStartHz    = get(ParamID::harmonicStartHz);

    ptrs_.masterEnabled      = get(ParamID::masterEnabled);
    ptrs_.dcRemove           = get(ParamID::dcRemove);
    ptrs_.hpHz               = get(ParamID::hpHz);
    ptrs_.autoLevel          = get(ParamID::autoLevel);
    ptrs_.targetLufs         = get(ParamID::targetLufs);
    ptrs_.normMaxGainDb      = get(ParamID::normMaxGainDb);
    ptrs_.normMaxAttenDb     = get(ParamID::normMaxAttenDb);
    ptrs_.outputTrimDb       = get(ParamID::outputTrimDb);
    ptrs_.ceilingDbtp        = get(ParamID::ceilingDbtp);
    ptrs_.limLookaheadMs     = get(ParamID::limLookaheadMs);
    ptrs_.limReleaseMs       = get(ParamID::limReleaseMs);
    ptrs_.tpOs               = get(ParamID::tpOs);
}

EngineParams DeshimmerAudioProcessor::readParamsSnapshot() const noexcept {
    auto loadF = [](const std::atomic<float>* p, float def) noexcept {
        return p ? p->load(std::memory_order_relaxed) : def;
    };
    auto loadB = [](const std::atomic<float>* p, bool def) noexcept {
        return p ? (p->load(std::memory_order_relaxed) >= 0.5f) : def;
    };
    auto loadI = [](const std::atomic<float>* p, int def) noexcept {
        return p ? static_cast<int>(std::lround(p->load(std::memory_order_relaxed))) : def;
    };

    EngineParams e{};
    e.mix                = loadF(ptrs_.mix, 1.0f);
    e.auditionMode       = static_cast<AuditionMode>(std::clamp(loadI(ptrs_.auditionMode, 0), 0, 3));
    e.fftMode            = static_cast<FftMode>(std::clamp(loadI(ptrs_.fftMode, 1), 0, 2));
    e.enhance            = loadB(ptrs_.enhance, true);
    e.alignLr            = loadB(ptrs_.alignLr, true);
    e.balanceLr          = loadB(ptrs_.balanceLr, true);
    e.dynamicCarver      = loadB(ptrs_.dynamicCarver, true);
    e.carverSlope        = loadF(ptrs_.carverSlope, -3.5f);

    e.temporalMasking    = loadB(ptrs_.temporalMasking, true);
    e.maskDecayMs        = loadF(ptrs_.maskDecayMs, 15.0f);
    e.maskFlatGate       = loadB(ptrs_.maskFlatGate, true);
    e.totalAttCapDb      = loadF(ptrs_.totalAttCapDb, 12.0f);
    e.nuclearMode        = loadB(ptrs_.nuclearMode, false);
    e.msProcess          = loadB(ptrs_.msProcess, false);
    e.msSideScale        = loadF(ptrs_.msSideScale, 0.35f);
    e.fluxThrDb          = loadF(ptrs_.fluxThrDb, 6.0f);
    e.fluxRangeDb        = loadF(ptrs_.fluxRangeDb, 8.0f);

    e.shimmerEnabled     = loadB(ptrs_.shimmerEnabled, true);
    e.startHz            = loadF(ptrs_.startHz, 5100.0f);
    e.endHz              = std::max(e.startHz + 100.0f, loadF(ptrs_.endHz, 7200.0f));
    e.edgeHz             = loadF(ptrs_.edgeHz, 200.0f);
    e.flatStart          = loadF(ptrs_.flatStart, 0.25f);
    e.flatEnd            = std::max(e.flatStart + 0.02f, loadF(ptrs_.flatEnd, 0.70f));
    e.freqMedBins        = loadI(ptrs_.freqMedBins, 9);
    e.thrDb              = loadF(ptrs_.thrDb, 8.0f);
    e.slope              = loadF(ptrs_.slope, 0.6f);
    e.densityLo          = loadF(ptrs_.densityLo, 0.02f);
    e.densityHi          = std::max(e.densityLo + 0.01f, loadF(ptrs_.densityHi, 0.15f));
    e.magnitudeInpaint   = loadB(ptrs_.magnitudeInpaint, true);
    e.noiseResynth       = loadF(ptrs_.noiseResynth, 0.0f);

    e.denoise            = loadF(ptrs_.denoise, 0.0f);
    e.dnStartHz          = loadF(ptrs_.dnStartHz, 120.0f);
    e.dnEndHz            = std::max(e.dnStartHz + 100.0f, loadF(ptrs_.dnEndHz, 16000.0f));
    e.dnEdgeHz           = loadF(ptrs_.dnEdgeHz, 200.0f);
    e.dnFloorDb          = loadF(ptrs_.dnFloorDb, -18.0f);
    e.dnPsdSmoothMs      = loadF(ptrs_.dnPsdSmoothMs, 50.0f);
    e.dnMinwinMs         = loadF(ptrs_.dnMinwinMs, 400.0f);
    e.dnUpDbPerS         = loadF(ptrs_.dnUpDbPerS, 3.0f);
    e.dnAttackMs         = loadF(ptrs_.dnAttackMs, 5.0f);
    e.dnReleaseMs        = loadF(ptrs_.dnReleaseMs, 120.0f);
    e.dnFreqSmoothBins   = loadI(ptrs_.dnFreqSmoothBins, 3);

    e.deres              = loadF(ptrs_.deres, 0.0f);
    e.deqStartHz         = loadF(ptrs_.deqStartHz, 180.0f);
    e.deqEndHz           = std::max(e.deqStartHz + 100.0f, loadF(ptrs_.deqEndHz, 12000.0f));
    e.deqEdgeHz          = loadF(ptrs_.deqEdgeHz, 150.0f);
    e.deqFreqMedBins     = loadI(ptrs_.deqFreqMedBins, 31);
    e.deqThrDb           = loadF(ptrs_.deqThrDb, 6.0f);
    e.deqSlope           = loadF(ptrs_.deqSlope, 0.7f);
    e.deqMaxAttDb        = loadF(ptrs_.deqMaxAttDb, 8.0f);
    e.deqDensityLo       = loadF(ptrs_.deqDensityLo, 0.03f);
    e.deqDensityHi       = std::max(e.deqDensityLo + 0.01f, loadF(ptrs_.deqDensityHi, 0.20f));
    e.deqPersistMs       = loadF(ptrs_.deqPersistMs, 600.0f);
    e.deqPersistThrDb    = loadF(ptrs_.deqPersistThrDb, 2.5f);
    e.deqFreqSmoothBins  = loadI(ptrs_.deqFreqSmoothBins, 5);
    e.deqTonalBoostDb    = loadF(ptrs_.deqTonalBoostDb, 6.0f);
    e.deqInpaint         = loadB(ptrs_.deqInpaint, true);
    e.deqTimeFloor       = loadB(ptrs_.deqTimeFloor, false);
    e.deqFloorSmoothMs   = loadF(ptrs_.deqFloorSmoothMs, 80.0f);
    e.deqFloorRiseDbPerS = loadF(ptrs_.deqFloorRiseDbPerS, 1.0f);
    e.deqFloorThrDb      = loadF(ptrs_.deqFloorThrDb, 3.0f);

    e.expander           = loadB(ptrs_.expander, false);
    e.expStartHz         = loadF(ptrs_.expStartHz, 3000.0f);
    e.expEndHz           = std::max(e.expStartHz + 100.0f, loadF(ptrs_.expEndHz, 8000.0f));
    e.expThresholdDb     = loadF(ptrs_.expThresholdDb, -45.0f);
    e.expRatio           = loadF(ptrs_.expRatio, 2.0f);
    e.expAttackMs        = loadF(ptrs_.expAttackMs, 10.0f);
    e.expReleaseMs       = loadF(ptrs_.expReleaseMs, 150.0f);

    e.hpss               = loadB(ptrs_.hpss, false);
    e.hpssStartHz        = loadF(ptrs_.hpssStartHz, 3000.0f);
    e.hpssEndHz          = std::max(e.hpssStartHz + 100.0f, loadF(ptrs_.hpssEndHz, 8000.0f));
    e.hpssTimeFrames     = loadI(ptrs_.hpssTimeFrames, 15);
    e.hpssFreqBins       = loadI(ptrs_.hpssFreqBins, 17);
    e.hpssHarmonicOnly   = loadB(ptrs_.hpssHarmonicOnly, true);
    e.hpssProtectPerc    = loadF(ptrs_.hpssProtectPerc, 0.0f);

    e.phaseBlur          = loadF(ptrs_.phaseBlur, 0.0f);
    e.pbStartHz          = loadF(ptrs_.pbStartHz, 3000.0f);
    e.pbEndHz            = std::max(e.pbStartHz + 100.0f, loadF(ptrs_.pbEndHz, 8000.0f));
    e.pbHarmonicOnly     = loadB(ptrs_.pbHarmonicOnly, true);

    e.swishRepair        = loadF(ptrs_.swishRepair, 0.0f);
    e.swishStartHz       = loadF(ptrs_.swishStartHz, 3500.0f);
    e.swishEndHz         = std::max(e.swishStartHz + 100.0f, loadF(ptrs_.swishEndHz, 14000.0f));
    e.swishTimeAmt       = loadF(ptrs_.swishTimeAmt, 0.55f);
    e.swishFreqAmt       = loadF(ptrs_.swishFreqAmt, 0.30f);
    e.swishTimeWin       = loadI(ptrs_.swishTimeWin, 7);
    e.swishFreqWin       = loadI(ptrs_.swishFreqWin, 5);
    e.swishTransProtect  = loadF(ptrs_.swishTransProtect, 0.85f);
    e.swishHarmProtect   = loadF(ptrs_.swishHarmProtect, 0.45f);

    e.hfDecorrelate      = loadF(ptrs_.hfDecorrelate, 0.0f);
    e.hfDecStartHz       = loadF(ptrs_.hfDecStartHz, 4500.0f);
    e.hfDecEndHz         = std::max(e.hfDecStartHz + 100.0f, loadF(ptrs_.hfDecEndHz, 16000.0f));

    e.tonalRepair        = loadF(ptrs_.tonalRepair, 0.5f);
    e.tonalMaxShiftCents = loadF(ptrs_.tonalMaxShiftCents, 25.0f);

    e.hfResynth          = loadB(ptrs_.hfResynth, false);
    e.hfLpHz             = loadF(ptrs_.hfLpHz, 3000.0f);
    e.hfSrcLoHz          = loadF(ptrs_.hfSrcLoHz, 1000.0f);
    e.hfSrcHiHz          = std::max(e.hfSrcLoHz + 50.0f, loadF(ptrs_.hfSrcHiHz, 2000.0f));
    e.hfDrive            = loadF(ptrs_.hfDrive, 2.0f);
    e.hfHpHz             = loadF(ptrs_.hfHpHz, 3000.0f);
    e.hfMix              = loadF(ptrs_.hfMix, 0.35f);
    e.hfTiltLpHz         = loadF(ptrs_.hfTiltLpHz, 12000.0f);
    e.hfConfidenceBlend  = loadB(ptrs_.hfConfidenceBlend, true);

    e.tonalBalance       = loadF(ptrs_.tonalBalance, 0.0f);
    e.tbLowDb            = loadF(ptrs_.tbLowDb, 0.0f);
    e.tbLowMidDb         = loadF(ptrs_.tbLowMidDb, 0.0f);
    e.tbMidDb            = loadF(ptrs_.tbMidDb, 0.0f);
    e.tbPresenceDb       = loadF(ptrs_.tbPresenceDb, 0.0f);
    e.tbAirDb            = loadF(ptrs_.tbAirDb, 0.0f);

    e.transientPunch     = loadF(ptrs_.transientPunch, 0.0f);
    e.punchAttackBoostDb = loadF(ptrs_.punchAttackBoostDb, 2.0f);
    e.punchLow           = loadF(ptrs_.punchLow, 0.5f);
    e.punchHigh          = loadF(ptrs_.punchHigh, 0.5f);

    e.bassMono           = loadB(ptrs_.bassMono, false);
    e.bassMonoHz         = loadF(ptrs_.bassMonoHz, 120.0f);
    e.bassTighten        = loadF(ptrs_.bassTighten, 0.0f);

    e.stereoWidth        = loadF(ptrs_.stereoWidth, 1.0f);
    e.stereoSafeMono     = loadB(ptrs_.stereoSafeMono, false);

    e.harmonicEnhance    = loadF(ptrs_.harmonicEnhance, 0.0f);
    e.harmonicStartHz    = loadF(ptrs_.harmonicStartHz, 3500.0f);

    e.masterEnabled      = loadB(ptrs_.masterEnabled, false);
    e.dcRemove           = loadB(ptrs_.dcRemove, true);
    e.hpHz               = loadF(ptrs_.hpHz, 20.0f);
    e.autoLevel          = loadB(ptrs_.autoLevel, false);
    e.targetLufs         = loadF(ptrs_.targetLufs, -14.0f);
    e.normMaxGainDb      = loadF(ptrs_.normMaxGainDb, 12.0f);
    e.normMaxAttenDb     = loadF(ptrs_.normMaxAttenDb, 24.0f);
    e.outputTrimDb       = loadF(ptrs_.outputTrimDb, 0.0f);
    e.ceilingDbtp        = loadF(ptrs_.ceilingDbtp, -1.0f);
    e.limLookaheadMs     = loadF(ptrs_.limLookaheadMs, 5.0f);
    e.limReleaseMs       = loadF(ptrs_.limReleaseMs, 100.0f);
    const int osChoice   = loadI(ptrs_.tpOs, 2);
    e.tpOs               = (osChoice == 0) ? 1 : (osChoice == 1 ? 2 : 4);

    return e;
}

void DeshimmerAudioProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    lastSampleRate_ = sampleRate;
    lastBlockSize_ = samplesPerBlock;
    const auto p = readParamsSnapshot();
    activeFftMode_ = p.fftMode;
    engine_.prepare(sampleRate, samplesPerBlock, activeFftMode_);

    const int lat = engine_.totalLatencySamples(p);
    lastReportedLatency_ = lat;
    setLatencySamples(lat);
}

void DeshimmerAudioProcessor::releaseResources() {
    engine_.reset();
}

bool DeshimmerAudioProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto& mainIn = layouts.getMainInputChannelSet();
    const auto& mainOut = layouts.getMainOutputChannelSet();
    if (mainIn != mainOut)
        return false;
    return (mainOut == juce::AudioChannelSet::mono() || mainOut == juce::AudioChannelSet::stereo());
}

void DeshimmerAudioProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ignoreUnused(midiMessages);
    juce::ScopedNoDenormals noDenormals;

    const int numIn = getTotalNumInputChannels();
    const int numOut = getTotalNumOutputChannels();
    for (int ch = numIn; ch < numOut; ++ch)
        buffer.clear(ch, 0, buffer.getNumSamples());

    const auto params = readParamsSnapshot();

    // Handle FFT resolution switch safely
    if (params.fftMode != activeFftMode_) {
        activeFftMode_ = params.fftMode;
        engine_.configureFft(activeFftMode_);
    }

    // Handle pending Auto-Learn trigger from UI
    if (pendingAutoLearn_.exchange(false, std::memory_order_acq_rel))
        engine_.startAutoLearn();

    // Keep DAW Plugin Delay Compensation exact
    const int lat = engine_.totalLatencySamples(params);
    if (lat != lastReportedLatency_) {
        lastReportedLatency_ = lat;
        setLatencySamples(lat);
    }

    engine_.processBlock(buffer.getArrayOfWritePointers(),
                         std::min(numIn, numOut),
                         buffer.getNumSamples(),
                         params,
                         &telemetry_);
}

double DeshimmerAudioProcessor::getTailLengthSeconds() const {
    return static_cast<double>(std::max(0, lastReportedLatency_)) / std::max(8000.0, lastSampleRate_);
}

bool DeshimmerAudioProcessor::hasEditor() const {
#ifdef DESHIMMER_HEADLESS_TEST
    return false;
#else
    return true;
#endif
}

juce::AudioProcessorEditor* DeshimmerAudioProcessor::createEditor() {
#ifdef DESHIMMER_HEADLESS_TEST
    return nullptr;
#else
    return new DeshimmerAudioProcessorEditor(*this);
#endif
}

int DeshimmerAudioProcessor::getNumPrograms() {
    return static_cast<int>(getFactoryPresets().size());
}

int DeshimmerAudioProcessor::getCurrentProgram() {
    return currentProgram_;
}

void DeshimmerAudioProcessor::setCurrentProgram(int index) {
    const auto& presets = getFactoryPresets();
    if (index < 0 || index >= static_cast<int>(presets.size()))
        return;
    currentProgram_ = index;
    applyPresetToApvts(apvts_, presets[static_cast<size_t>(index)]);
}

const juce::String DeshimmerAudioProcessor::getProgramName(int index) {
    const auto& presets = getFactoryPresets();
    if (index >= 0 && index < static_cast<int>(presets.size()))
        return presets[static_cast<size_t>(index)].name;
    return {};
}

void DeshimmerAudioProcessor::changeProgramName(int index, const juce::String& newName) {
    juce::ignoreUnused(index, newName);
}

void DeshimmerAudioProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto state = apvts_.copyState();
    state.setProperty("currentProgram", currentProgram_, nullptr);
    if (auto xml = state.createXml())
        copyXmlToBinary(*xml, destData);
}

void DeshimmerAudioProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (auto xml = getXmlFromBinary(data, sizeInBytes)) {
        if (xml->hasTagName(apvts_.state.getType())) {
            auto tree = juce::ValueTree::fromXml(*xml);
            currentProgram_ = static_cast<int>(tree.getProperty("currentProgram", 1));
            apvts_.replaceState(tree);
        }
    }
}

void DeshimmerAudioProcessor::toggleSlotAB() {
    if (!isSlotB_) {
        slotAState_ = apvts_.copyState();
        isSlotB_ = true;
        if (slotBState_.isValid())
            apvts_.replaceState(slotBState_.createCopy());
    } else {
        slotBState_ = apvts_.copyState();
        isSlotB_ = false;
        if (slotAState_.isValid())
            apvts_.replaceState(slotAState_.createCopy());
    }
}

void DeshimmerAudioProcessor::copyActiveSlotToOther() {
    if (!isSlotB_)
        slotBState_ = apvts_.copyState();
    else
        slotAState_ = apvts_.copyState();
}

void DeshimmerAudioProcessor::triggerAutoLearn() noexcept {
    pendingAutoLearn_.store(true, std::memory_order_release);
}

bool DeshimmerAudioProcessor::pollAndApplyAutoLearn() {
    dsp::AutoLearnResult res{};
    if (!engine_.consumeAutoLearnResult(res) || !res.valid)
        return false;
    applyAutoLearnResult(res);
    return true;
}

void DeshimmerAudioProcessor::applyAutoLearnResult(const dsp::AutoLearnResult& r) {
    auto setParam = [this](const char* id, float rawVal) {
        if (auto* p = apvts_.getParameter(id))
            p->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, p->convertTo0to1(rawVal)));
    };

    setParam(ParamID::mix, 1.0f);
    setParam(ParamID::shimmerEnabled, 1.0f);
    setParam(ParamID::startHz, r.startHz);
    setParam(ParamID::endHz, r.endHz);
    setParam(ParamID::edgeHz, r.edgeHz);
    setParam(ParamID::flatStart, r.flatStart);
    setParam(ParamID::flatEnd, r.flatEnd);
    setParam(ParamID::thrDb, r.thrDb);
    setParam(ParamID::slope, r.slope);
    setParam(ParamID::denoise, r.denoise);
    setParam(ParamID::dnFloorDb, r.dnFloorDb);
    setParam(ParamID::deres, r.deres);
    setParam(ParamID::deqThrDb, r.deqThrDb);
    setParam(ParamID::swishStartHz, r.swishStartHz);
    setParam(ParamID::swishEndHz, r.swishEndHz);
    setParam(ParamID::swishRepair, r.swishRepair);
    setParam(ParamID::hfDecorrelate, r.hfDecorrelate);
    setParam(ParamID::tonalRepair, r.tonalRepair);
    setParam(ParamID::tonalBalance, r.tonalBalance);
    setParam(ParamID::tbLowMidDb, r.tbLowMidDb);
    setParam(ParamID::tbAirDb, r.tbAirDb);
    setParam(ParamID::transientPunch, r.transientPunch);
    setParam(ParamID::punchAttackBoostDb, r.punchAttackBoostDb);
    setParam(ParamID::punchLow, r.punchLow);
    setParam(ParamID::punchHigh, r.punchHigh);
    setParam(ParamID::bassMono, r.bassMono ? 1.0f : 0.0f);
    setParam(ParamID::bassMonoHz, r.bassMonoHz);
    setParam(ParamID::bassTighten, r.bassTighten);
    setParam(ParamID::stereoWidth, r.stereoWidth);
    setParam(ParamID::stereoSafeMono, r.stereoSafeMono ? 1.0f : 0.0f);

    lastAutoLearnSummary_ =
        "Learned band " + juce::String(r.startHz / 1000.0f, 1) + "-" + juce::String(r.endHz / 1000.0f, 1) + " kHz"
        + "  |  Whines: " + juce::String(r.numDetectedWhines)
        + "  |  Crest: " + juce::String(r.crestFactorDb, 1) + " dB"
        + "  |  Corr: " + juce::String(r.phaseCorrelation, 2);
}

} // namespace deshimmer

#ifndef DESHIMMER_HEADLESS_TEST
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new deshimmer::DeshimmerAudioProcessor();
}
#endif
