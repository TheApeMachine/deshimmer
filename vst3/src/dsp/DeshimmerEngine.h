#pragma once

#include "../PluginParams.h"
#include "../Telemetry.h"
#include "AutoLearn.h"
#include "CausalHpss.h"
#include "DspUtils.h"
#include "HfResynth.h"
#include "MasteringChain.h"
#include "Psychoacoustic.h"
#include "SpatialProcessor.h"
#include "SpectralStages.h"
#include "TonalRepairRT.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Master Real-Time Streaming Deshimmer Engine
// Exact COLA 75%-overlap Hann WOLA (latency = n_fft) + HF Resynth +
// Real-Time Tonal Self-Consistency (latency = 512) +
// Sample-Accurate Dry PDC Delay Line + Delivery Mastering (lookahead) +
// Lock-Free 60fps UI Telemetry & Real-Time Auto-Learn Scene Analyzer!
// ============================================================================
class DeshimmerEngine {
public:
    static constexpr int kMaxFftSize = 4096;
    static constexpr int kMaxNumBins = kMaxFftSize / 2 + 1;

    DeshimmerEngine() = default;

    void prepare(double sampleRate, int maxBlockSize, FftMode fftMode = FftMode::Balanced2048) {
        juce::ignoreUnused(maxBlockSize);
        sr_ = std::max(8000.0, sampleRate);
        configureFft(fftMode);

        // Prepare dry delay lines large enough for 4096 + 512 + 20ms @ 192kHz
        const int maxDryDelay = kMaxFftSize + TonalRepairRT::kLatencySamples + static_cast<int>(sr_ * 0.03) + 256;
        dryDelayL_.prepare(maxDryDelay);
        dryDelayR_.prepare(maxDryDelay);

        aligner_.prepare(sr_, 3.0f);
        hfResynth_.prepare(sr_);
        tonalRepair_.prepare(sr_);
        mastering_.prepare(sr_);

        // Precompute log-spaced telemetry frequency mapping (20 Hz .. 20 kHz, 256 points)
        const float fLo = 20.0f;
        const float fHi = std::min(20000.0f, static_cast<float>(0.5 * sr_));
        for (int i = 0; i < TelemetryFrame::kSpectrumPoints; ++i) {
            const float norm = static_cast<float>(i) / static_cast<float>(TelemetryFrame::kSpectrumPoints - 1);
            telFreqHz_[static_cast<size_t>(i)] = fLo * std::pow(fHi / fLo, norm);
        }

        // Smoothers for UI spectrum display
        specAlpha_ = frameCoeff(hop_, sr_, 55.0f);
        preSpecSm_.fill(-96.0f);
        postSpecSm_.fill(-96.0f);
        deltaSpecSm_.fill(-96.0f);
        maskSpecSm_.fill(-96.0f);
        grSpecSm_.fill(0.0f);

        reset();
    }

    void configureFft(FftMode mode) {
        fftMode_ = mode;
        switch (mode) {
            case FftMode::Fast1024:     fftOrder_ = 10; break;
            case FftMode::Surgical4096: fftOrder_ = 12; break;
            case FftMode::Balanced2048:
            default:                    fftOrder_ = 11; break;
        }
        nFft_ = 1 << fftOrder_;
        hop_ = nFft_ / 4; // 75% overlap -> exact COLA
        numBins_ = nFft_ / 2 + 1;

        fft_ = std::make_unique<juce::dsp::FFT>(fftOrder_);

        // Exact sqrt-periodic-Hann analysis & synthesis windows:
        // sum_{m=0..3} w[n + m*N/4] == 2.0 exactly for every sample n!
        win_.resize(static_cast<size_t>(nFft_));
        for (int n = 0; n < nFft_; ++n) {
            const float hann = 0.5f - 0.5f * std::cos(kTwoPi * static_cast<float>(n) / static_cast<float>(nFft_));
            win_[static_cast<size_t>(n)] = std::sqrt(std::max(0.0f, hann));
        }

        olaSize_ = nFft_ * 2;
        inRingL_.assign(static_cast<size_t>(nFft_), 0.0f);
        inRingR_.assign(static_cast<size_t>(nFft_), 0.0f);
        outRingL_.assign(static_cast<size_t>(olaSize_), 0.0f);
        outRingR_.assign(static_cast<size_t>(olaSize_), 0.0f);
        fftBufL_.assign(static_cast<size_t>(nFft_ * 2), 0.0f);
        fftBufR_.assign(static_cast<size_t>(nFft_ * 2), 0.0f);

        freqs_.resize(static_cast<size_t>(numBins_));
        const double df = sr_ / static_cast<double>(nFft_);
        for (int k = 0; k < numBins_; ++k)
            freqs_[static_cast<size_t>(k)] = static_cast<float>(k * df);

        zL_.assign(static_cast<size_t>(numBins_), {0.0f, 0.0f});
        zR_.assign(static_cast<size_t>(numBins_), {0.0f, 0.0f});
        zOrigL_.assign(static_cast<size_t>(numBins_), {0.0f, 0.0f});
        zOrigR_.assign(static_cast<size_t>(numBins_), {0.0f, 0.0f});
        magL_.assign(static_cast<size_t>(numBins_), 0.0f);
        magR_.assign(static_cast<size_t>(numBins_), 0.0f);
        magMono_.assign(static_cast<size_t>(numBins_), 0.0f);
        psd_.assign(static_cast<size_t>(numBins_), 0.0f);
        maskPsd_.assign(static_cast<size_t>(numBins_), 0.0f);
        gTotal_.assign(static_cast<size_t>(numBins_), 1.0f);
        eqCurveDb_.assign(static_cast<size_t>(numBins_), 0.0f);
        carverGain_.assign(static_cast<size_t>(numBins_), 1.0f);

        psycho_.prepare(numBins_, sr_, hop_);
        balancer_.prepare(numBins_, sr_, hop_);
        carver_.prepare(numBins_, freqs_);
        hpss_.prepare(numBins_);
        denoiseStage_.prepare(numBins_);
        deresStage_.prepare(numBins_);
        shimmerStage_.prepare(numBins_);
        noiseResynthStage_.prepare(numBins_);
        swishStage_.prepare(numBins_);
        lowEndStage_.prepare(numBins_, sr_, hop_);
        harmonicStage_.prepare(numBins_);
        autoLearn_.prepare(numBins_, sr_, hop_, freqs_);

        specAlpha_ = frameCoeff(hop_, sr_, 55.0f);
        resetStreamingBuffers();
    }

    void reset() noexcept {
        resetStreamingBuffers();
        dryDelayL_.reset();
        dryDelayR_.reset();
        aligner_.reset();
        hfResynth_.reset();
        tonalRepair_.reset();
        mastering_.reset();
        autoLearn_.reset();
        rng_.reseed(0xDE54144EULL);
    }

    void resetStreamingBuffers() noexcept {
        std::fill(inRingL_.begin(), inRingL_.end(), 0.0f);
        std::fill(inRingR_.begin(), inRingR_.end(), 0.0f);
        std::fill(outRingL_.begin(), outRingL_.end(), 0.0f);
        std::fill(outRingR_.begin(), outRingR_.end(), 0.0f);

        inWrite_ = 0;
        hopCnt_ = 0;
        // Exact COLA phase: outWrite starts at +hop_, outRead starts at 0 -> exact nFft_ latency!
        outWrite_ = hop_;
        outRead_ = 0;

        psycho_.reset();
        balancer_.reset();
        hpss_.reset();
        expanderStage_.reset();
        denoiseStage_.reset();
        deresStage_.reset();
        swishStage_.reset();
        lowEndStage_.reset();

        prevBandDb_ = -100.0f;
        hasPrevBandDb_ = false;
        curArtifactConf_ = 0.0f;
        lastFlatness_ = 0.0f;
        lastFlux_ = 0.0f;
        lastSpectralGrDb_ = 0.0f;
        lastNumWhines_ = 0;
        corrLrEma_ = 1.0f;
        subSideRatioEma_ = 0.0f;
    }

    int totalLatencySamples(const EngineParams& p) const noexcept {
        const bool effMaster = p.masterEnabled && (p.auditionMode != AuditionMode::DeltaRepair);
        EngineParams pCopy = p;
        pCopy.masterEnabled = effMaster;
        return nFft_ + tonalRepair_.latencySamples() + mastering_.lookaheadSamples(pCopy);
    }

    int stftLatencySamples() const noexcept { return nFft_; }
    FftMode fftMode() const noexcept { return fftMode_; }
    double sampleRate() const noexcept { return sr_; }

    void startAutoLearn() noexcept { autoLearn_.startCapture(); }
    bool consumeAutoLearnResult(AutoLearnResult& out) noexcept { return autoLearn_.consumeResult(out); }
    bool isAutoLearnActive() const noexcept { return autoLearn_.isActive(); }

    // ========================================================================
    // Main Real-Time Audio Block Processor (zero allocations, stereo or mono)
    // ========================================================================
    void processBlock(float* const* channelData,
                      int numChannels,
                      int numSamples,
                      const EngineParams& rawParams,
                      TelemetryBridge* telemetry = nullptr) noexcept {
        if (numChannels <= 0 || numSamples <= 0)
            return;

        // Apply Repair-Only Diff overrides when requested (matches docs/processing.md)
        EngineParams p = rawParams;
        const bool isRepairDiff = (p.auditionMode == AuditionMode::DeltaRepair);
        if (isRepairDiff) {
            p.enhance = false;
            p.alignLr = false;
            p.balanceLr = false;
            p.dynamicCarver = false;
            p.masterEnabled = false;
        }

        const bool isStereo = (numChannels >= 2);
        const int effCh = isStereo ? 2 : 1;
        const int preMasterLatency = nFft_ + tonalRepair_.latencySamples();
        const int limLa = mastering_.lookaheadSamples(p);
        const int totalLatency = preMasterLatency + limLa;

        hfResynth_.updateCoeffs(p);
        mastering_.beginBlock(p);

        float inPkL = 0.0f, inPkR = 0.0f;
        double inSqL = 0.0, inSqR = 0.0;
        float outPkL = 0.0f, outPkR = 0.0f;
        double outSqL = 0.0, outSqR = 0.0;
        double corrLR = 0.0, corrLL = 0.0, corrRR = 0.0;

        float* chL = channelData[0];
        float* chR = isStereo ? channelData[1] : nullptr;

        const bool fullBypass = (p.auditionMode == AuditionMode::Bypass) || (p.mix <= 1.0e-6f && !p.masterEnabled);

        for (int i = 0; i < numSamples; ++i) {
            const float rawL = sanitize(chL[i]);
            const float rawR = isStereo ? sanitize(chR[i]) : rawL;

            // Input metering
            inPkL = std::max(inPkL, std::abs(rawL));
            inPkR = std::max(inPkR, std::abs(rawR));
            inSqL += static_cast<double>(rawL) * rawL;
            inSqR += static_cast<double>(rawR) * rawR;

            // Always push dry into PDC delay line so switching mix/bypass/delta is seamless!
            dryDelayL_.push(rawL);
            if (isStereo) dryDelayR_.push(rawR);

            // Feed Auto-Learn time-domain stats
            autoLearn_.feedTimeSample(rawL, rawR, effCh);

            // Stage 0: L/R Micro-Delay Alignment (Time Domain, when enhance & alignLr enabled)
            float xL = rawL;
            float xR = rawR;
            if (isStereo)
                aligner_.processSample(xL, xR, p.enhance && p.alignLr && !fullBypass);

            // Push into STFT input ring buffer
            inRingL_[static_cast<size_t>(inWrite_)] = xL;
            if (isStereo) inRingR_[static_cast<size_t>(inWrite_)] = xR;
            inWrite_ = (inWrite_ + 1) % nFft_;

            ++hopCnt_;
            if (hopCnt_ >= hop_) {
                hopCnt_ = 0;
                processStftFrame(effCh, p, fullBypass);
            }

            // Read synthesized WOLA sample & zero slot for future overlap-add
            float wetL = outRingL_[static_cast<size_t>(outRead_)];
            outRingL_[static_cast<size_t>(outRead_)] = 0.0f;
            float wetR = wetL;
            if (isStereo) {
                wetR = outRingR_[static_cast<size_t>(outRead_)];
                outRingR_[static_cast<size_t>(outRead_)] = 0.0f;
            }
            outRead_ = (outRead_ + 1) % olaSize_;

            // Post-STFT 1: HF Resynthesis (Time Domain)
            if (!fullBypass)
                hfResynth_.processSample(wetL, wetR, effCh, p, curArtifactConf_);

            // Post-STFT 2: Real-Time Tonal Self-Consistency Repair (exact 512-sample latency)
            const float tonalAmt = fullBypass ? 0.0f : p.tonalRepair;
            tonalRepair_.processSample(wetL, wetR, effCh, tonalAmt, p.tonalMaxShiftCents);

            // Pre-Mastering Wet/Dry blend against exact latency-aligned Dry!
            const float dryPreL = dryDelayL_.read(preMasterLatency);
            const float dryPreR = isStereo ? dryDelayR_.read(preMasterLatency) : dryPreL;

            const float mixVal = (p.auditionMode == AuditionMode::Bypass) ? 0.0f : clampf(p.mix, 0.0f, 1.0f);
            float sigL = mixVal * wetL + (1.0f - mixVal) * dryPreL;
            float sigR = mixVal * wetR + (1.0f - mixVal) * dryPreR;

            // Post-Mix Delivery Mastering (DC, HPF, BS.1770 LUFS Auto-Level, 4x True-Peak Limiter)
            if (p.auditionMode != AuditionMode::Bypass)
                mastering_.processSample(sigL, sigR, effCh, p, limLa);
            else
                mastering_.processSample(sigL, sigR, effCh, EngineParams{}, 0); // metering only

            // Final Output / Forensic Delta / Bypass selection
            const float dryTotalL = dryDelayL_.read(totalLatency);
            const float dryTotalR = isStereo ? dryDelayR_.read(totalLatency) : dryTotalL;

            float outL = sigL;
            float outR = sigR;
            if (p.auditionMode == AuditionMode::Bypass) {
                outL = dryTotalL;
                outR = dryTotalR;
            } else if (p.auditionMode == AuditionMode::DeltaTotal || p.auditionMode == AuditionMode::DeltaRepair) {
                outL = dryTotalL - sigL;
                outR = dryTotalR - sigR;
            }

            outL = sanitize(outL);
            outR = sanitize(outR);
            chL[i] = outL;
            if (isStereo) chR[i] = outR;

            // Output metering & stereo correlation
            outPkL = std::max(outPkL, std::abs(outL));
            outPkR = std::max(outPkR, std::abs(outR));
            outSqL += static_cast<double>(outL) * outL;
            outSqR += static_cast<double>(outR) * outR;
            if (isStereo) {
                corrLR += static_cast<double>(outL) * outR;
                corrLL += static_cast<double>(outL) * outL;
                corrRR += static_cast<double>(outR) * outR;
            }
        }

        // Update block correlation EMA
        if (isStereo && corrLL > 1.0e-10 && corrRR > 1.0e-10) {
            const float blockCorr = clampf(static_cast<float>(corrLR / std::sqrt(corrLL * corrRR)), -1.0f, 1.0f);
            corrLrEma_ = 0.85f * corrLrEma_ + 0.15f * blockCorr;
        }

        // Publish lock-free UI telemetry snapshot
        if (telemetry != nullptr) {
            auto& tf = telemetry->beginWrite();
            tf.preSpecDb = preSpecSm_;
            tf.postSpecDb = postSpecSm_;
            tf.deltaSpecDb = deltaSpecSm_;
            tf.maskSpecDb = maskSpecSm_;
            tf.gainRedDb = grSpecSm_;
            tf.eqCurveDb = eqSpecCur_;

            tf.numWhines = lastNumWhines_;
            tf.whineFreqHz = lastWhineFreqHz_;
            tf.whineDepthDb = lastWhineDepthDb_;

            const auto& ts = tonalRepair_.stats();
            tf.numPartials = ts.trackedPartials;
            tf.numFamilies = ts.families;
            tf.changedPartials = ts.changedPartials;
            tf.medianDisagreementCents = ts.medianDisagreementCents;
            tf.partialFreqHz = ts.partialFreqHz;
            tf.partialShiftCents = ts.partialShiftCents;

            const float invN = 1.0f / static_cast<float>(numSamples);
            tf.inPeakL = inPkL;
            tf.inPeakR = inPkR;
            tf.inRmsL = static_cast<float>(std::sqrt(inSqL * invN));
            tf.inRmsR = static_cast<float>(std::sqrt(inSqR * invN));
            tf.outPeakL = outPkL;
            tf.outPeakR = outPkR;
            tf.outRmsL = static_cast<float>(std::sqrt(outSqL * invN));
            tf.outRmsR = static_cast<float>(std::sqrt(outSqR * invN));
            tf.truePeakDb = mastering_.blockTruePeakDb();

            tf.spectralGrDb = lastSpectralGrDb_;
            tf.limiterGrDb = mastering_.peakGrDb();
            tf.autoLevelGainDb = mastering_.autoLevelGainDb();
            tf.lufsMomentary = mastering_.momentaryLufs();
            tf.lufsShortTerm = mastering_.shortTermLufs();
            tf.lufsIntegrated = mastering_.integratedLufs();

            tf.phaseCorrelation = corrLrEma_;
            tf.subSideRatio = subSideRatioEma_;
            tf.detectedLrLagSamples = aligner_.detectedLagSamples();
            tf.spectralFlatness = lastFlatness_;
            tf.transientFlux = lastFlux_;
            tf.artifactConfidence = curArtifactConf_;

            tf.autoLearnActive = autoLearn_.isActive();
            tf.autoLearnProgress = autoLearn_.progress();

            tf.sampleRate = sr_;
            tf.latencySamples = totalLatency;
            telemetry->endWrite();
        }
    }

private:
    void processStftFrame(int numCh, const EngineParams& p, bool fullBypass) noexcept {
        // 1. Window & Forward Real FFT
        for (int n = 0; n < nFft_; ++n) {
            const int rIdx = (inWrite_ + n) % nFft_;
            const float w = win_[static_cast<size_t>(n)];
            fftBufL_[static_cast<size_t>(n)] = inRingL_[static_cast<size_t>(rIdx)] * w;
            if (numCh >= 2)
                fftBufR_[static_cast<size_t>(n)] = inRingR_[static_cast<size_t>(rIdx)] * w;
        }
        std::fill(fftBufL_.begin() + nFft_, fftBufL_.end(), 0.0f);
        fft_->performRealOnlyForwardTransform(fftBufL_.data(), true);
        if (numCh >= 2) {
            std::fill(fftBufR_.begin() + nFft_, fftBufR_.end(), 0.0f);
            fft_->performRealOnlyForwardTransform(fftBufR_.data(), true);
        }

        // Unpack bins (normalize by 1/N so STFT scale matches scipy.signal.stft / dBFS intuition)
        // Note: JUCE performRealOnlyInverseTransform multiplies by 1/N automatically; we keep raw
        // unnormalized complex bins for FFT/iFFT unity roundtrip, and scale by 2/sum(hann) for dBFS metrics!
        const float specNorm = 2.0f / (0.5f * static_cast<float>(nFft_)); // ~4/N -> 0 dBFS for full-scale sine!
        for (int k = 0; k < numBins_; ++k) {
            const std::complex<float> cL(fftBufL_[static_cast<size_t>(2 * k)], fftBufL_[static_cast<size_t>(2 * k + 1)]);
            zL_[static_cast<size_t>(k)] = cL;
            zOrigL_[static_cast<size_t>(k)] = cL;
            if (numCh >= 2) {
                const std::complex<float> cR(fftBufR_[static_cast<size_t>(2 * k)], fftBufR_[static_cast<size_t>(2 * k + 1)]);
                zR_[static_cast<size_t>(k)] = cR;
                zOrigR_[static_cast<size_t>(k)] = cR;
            } else {
                zR_[static_cast<size_t>(k)] = cL;
                zOrigR_[static_cast<size_t>(k)] = cL;
            }
        }

        // Step 2: Symmetric L/R Spectral Balancing (when enhance & balanceLr enabled)
        if (!fullBypass && numCh >= 2 && p.enhance && p.balanceLr) {
            balancer_.processFrame(zL_.data(), zR_.data(), true, 21);
            // Sync zOrig to post-balance (matches pipeline.py line 142 -> 205!)
            std::copy(zL_.begin(), zL_.end(), zOrigL_.begin());
            std::copy(zR_.begin(), zR_.end(), zOrigR_.begin());
        }

        // Compute scaled Mag, Mag_mono, PSD (normalized to dBFS so thresholds like -45 dB & ATH match Python scipy stft!)
        double sumLogP = 0.0;
        double sumP = 0.0;
        double subMidP = 0.0, subSideP = 0.0;

        for (int k = 0; k < numBins_; ++k) {
            const float mL = std::abs(zL_[static_cast<size_t>(k)]) * specNorm;
            const float mR = (numCh >= 2) ? (std::abs(zR_[static_cast<size_t>(k)]) * specNorm) : mL;
            const float mM = 0.5f * (mL + mR);
            const float pw = mM * mM + kEps;
            magL_[static_cast<size_t>(k)] = mL;
            magR_[static_cast<size_t>(k)] = mR;
            magMono_[static_cast<size_t>(k)] = mM;
            psd_[static_cast<size_t>(k)] = pw;
            sumLogP += std::log(static_cast<double>(pw));
            sumP += static_cast<double>(pw);

            if (numCh >= 2 && freqs_[static_cast<size_t>(k)] >= 20.0f && freqs_[static_cast<size_t>(k)] <= 120.0f) {
                const auto mid = 0.5f * (zL_[static_cast<size_t>(k)] + zR_[static_cast<size_t>(k)]);
                const auto side = 0.5f * (zL_[static_cast<size_t>(k)] - zR_[static_cast<size_t>(k)]);
                subMidP += static_cast<double>(std::norm(mid));
                subSideP += static_cast<double>(std::norm(side));
            }
        }
        if (numCh >= 2 && subMidP > 1.0e-12) {
            const float srRatio = static_cast<float>(std::sqrt(subSideP / subMidP));
            subSideRatioEma_ = 0.90f * subSideRatioEma_ + 0.10f * srRatio;
        }

        const double invBins = 1.0 / static_cast<double>(numBins_);
        const float flatFull = static_cast<float>(std::exp(sumLogP * invBins) / (sumP * invBins + kEps));
        const float bandDbFull = static_cast<float>(10.0 * std::log10(sumP * invBins + kEps));
        const float wNoiseFull = clampf((flatFull - p.flatStart) / std::max(1.0e-6f, p.flatEnd - p.flatStart), 0.0f, 1.0f);

        float flux = 0.0f;
        if (hasPrevBandDb_)
            flux = std::max(0.0f, bandDbFull - prevBandDb_);
        prevBandDb_ = bandDbFull;
        hasPrevBandDb_ = true;

        const float wTrans = clampf((flux - p.fluxThrDb) / std::max(1.0e-6f, p.fluxRangeDb), 0.0f, 1.0f);
        const float wNontrans = 1.0f - wTrans;

        lastFlatness_ = flatFull;
        lastFlux_ = flux;

        // Feed Auto-Learn STFT scene analyzer (on input spectrum!)
        autoLearn_.feedStftFrame(zL_.data(), zR_.data(), numCh, magMono_.data(), flatFull);

        // Compute Psychoacoustic Masking Threshold + Forward Temporal Decay
        psycho_.computeFrame(psd_.data(), maskPsd_.data(),
                             p.temporalMasking, p.maskDecayMs, p.maskFlatGate,
                             flatFull, p.flatStart, p.flatEnd);

        // Update Causal HPSS mask whenever HPSS, PhaseBlur (harm-only), or Swish Repair needs it
        const bool needHpss = !fullBypass && (p.hpss || (p.phaseBlur > 1.0e-6f && p.pbHarmonicOnly) || p.swishRepair > 1.0e-6f);
        hpss_.update(magMono_.data(), needHpss, p.hpssTimeFrames, p.hpssFreqBins);

        std::fill(gTotal_.begin(), gTotal_.end(), 1.0f);
        std::fill(eqCurveDb_.begin(), eqCurveDb_.end(), 0.0f);
        std::fill(carverGain_.begin(), carverGain_.end(), 1.0f);

        FrameContext ctx{};
        ctx.numBins = numBins_;
        ctx.numCh = numCh;
        ctx.nFft = nFft_;
        ctx.hop = hop_;
        ctx.sr = sr_;
        ctx.freqs = freqs_.data();
        ctx.zL = zL_.data();
        ctx.zR = zR_.data();
        ctx.zOrigL = zOrigL_.data();
        ctx.zOrigR = zOrigR_.data();
        ctx.magL = magL_.data();
        ctx.magR = magR_.data();
        ctx.magMono = magMono_.data();
        ctx.psd = psd_.data();
        ctx.maskPsd = maskPsd_.data();
        ctx.gTotal = gTotal_.data();
        ctx.eqCurveDb = eqCurveDb_.data();
        ctx.flatFull = flatFull;
        ctx.bandDbFull = bandDbFull;
        ctx.wNoiseFull = wNoiseFull;
        ctx.flux = flux;
        ctx.wTrans = wTrans;
        ctx.wNontrans = wNontrans;
        ctx.maxArtifactConf = 0.0f;
        ctx.hpss = &hpss_;
        ctx.rng = &rng_;

        if (!fullBypass) {
            // === Restoration Pipeline (Stages 1 - 10) ===
            expanderStage_.process(ctx, p);
            denoiseStage_.process(ctx, p);
            deresStage_.process(ctx, p);
            shimmerStage_.process(ctx, p);
            gainStage_.process(ctx, p);

            // Stage 6: Dynamic Spectral Carver
            if (p.enhance && p.dynamicCarver) {
                carver_.processFrame(zL_.data(), zR_.data(), numCh, p.carverSlope, carverGain_.data());
                for (int k = 0; k < numBins_; ++k)
                    eqCurveDb_[static_cast<size_t>(k)] += linToDb(carverGain_[static_cast<size_t>(k)], 1.0e-5f);
            }

            // Stages 7 - 10: Phase & Texture Repair
            noiseResynthStage_.process(ctx, p);
            phaseBlurStage_.process(ctx, p);
            swishStage_.process(ctx, p);
            decorrelateStage_.process(ctx, p);

            // === Sound Goodizer Musical Enhancement Pipeline (Stages 11 - 15) ===
            lowEndStage_.process(ctx, p);
            tonalBalanceStage_.process(ctx, p);
            transientPunchStage_.process(ctx, p);
            stereoTransStage_.process(ctx, p);
            harmonicStage_.process(ctx, p);
        }

        curArtifactConf_ = ctx.maxArtifactConf;
        lastNumWhines_ = ctx.numWhines;
        lastWhineFreqHz_ = ctx.whineFreqHz;
        lastWhineDepthDb_ = ctx.whineDepthDb;

        // Track peak spectral gain reduction for meter & update log-frequency UI spectrum curves
        float maxSpecGrDb = 0.0f;
        for (int k = 0; k < numBins_; ++k) {
            const float cut = -linToDb(std::max(gTotal_[static_cast<size_t>(k)], 1.0e-5f));
            if (cut > maxSpecGrDb) maxSpecGrDb = cut;
        }
        lastSpectralGrDb_ = 0.7f * lastSpectralGrDb_ + 0.3f * maxSpecGrDb;

        updateUiSpectrum(numCh, specNorm);

        // 2. Inverse Real FFT & Exact COLA Overlap-Add (synthesis window / 2.0)
        // Pack conjugate-symmetric half-spectrum for JUCE performRealOnlyInverseTransform
        auto synthesizeChannel = [&](const std::vector<std::complex<float>>& spec,
                                     std::vector<float>& fftBuf,
                                     std::vector<float>& outRing) noexcept {
            for (int k = 0; k < numBins_; ++k) {
                fftBuf[static_cast<size_t>(2 * k)]     = spec[static_cast<size_t>(k)].real();
                fftBuf[static_cast<size_t>(2 * k + 1)] = spec[static_cast<size_t>(k)].imag();
            }
            // Enforce purely real DC & Nyquist and populate conjugate-symmetric upper half
            fftBuf[1] = 0.0f;
            fftBuf[static_cast<size_t>(2 * (numBins_ - 1) + 1)] = 0.0f;
            for (int k = 1; k < nFft_ / 2; ++k) {
                const int mir = nFft_ - k;
                fftBuf[static_cast<size_t>(2 * mir)]     =  spec[static_cast<size_t>(k)].real();
                fftBuf[static_cast<size_t>(2 * mir + 1)] = -spec[static_cast<size_t>(k)].imag();
            }

            fft_->performRealOnlyInverseTransform(fftBuf.data());

            // Exact COLA synthesis scaling = 0.5 (because sum of 4 overlapping Hann windows == 2.0)
            for (int n = 0; n < nFft_; ++n) {
                const int wIdx = (outWrite_ + n) % olaSize_;
                outRing[static_cast<size_t>(wIdx)] += fftBuf[static_cast<size_t>(n)] * (win_[static_cast<size_t>(n)] * 0.5f);
            }
        };

        synthesizeChannel(zL_, fftBufL_, outRingL_);
        if (numCh >= 2)
            synthesizeChannel(zR_, fftBufR_, outRingR_);

        outWrite_ = (outWrite_ + hop_) % olaSize_;
    }

    void updateUiSpectrum(int numCh, float specNorm) noexcept {
        const float nyq = static_cast<float>(0.5 * sr_);
        const float df = nyq / static_cast<float>(std::max(1, numBins_ - 1));
        const float a = specAlpha_;
        const float b = 1.0f - a;

        for (int i = 0; i < TelemetryFrame::kSpectrumPoints; ++i) {
            const float fLo = (i == 0) ? 20.0f : 0.5f * (telFreqHz_[static_cast<size_t>(i - 1)] + telFreqHz_[static_cast<size_t>(i)]);
            const float fHi = (i == TelemetryFrame::kSpectrumPoints - 1) ? nyq
                              : 0.5f * (telFreqHz_[static_cast<size_t>(i)] + telFreqHz_[static_cast<size_t>(i + 1)]);
            const int k0 = std::clamp(static_cast<int>(std::floor(fLo / df)), 0, numBins_ - 1);
            const int k1 = std::clamp(static_cast<int>(std::ceil(fHi / df)), k0, numBins_ - 1);

            float prePeak = 0.0f, postPeak = 0.0f, deltaPeak = 0.0f, maskPeak = 0.0f;
            float minG = 1.0f;
            float eqSum = 0.0f;

            for (int k = k0; k <= k1; ++k) {
                const float oL = std::abs(zOrigL_[static_cast<size_t>(k)]) * specNorm;
                const float oR = (numCh >= 2) ? (std::abs(zOrigR_[static_cast<size_t>(k)]) * specNorm) : oL;
                const float oM = 0.5f * (oL + oR);

                const float pL = std::abs(zL_[static_cast<size_t>(k)]) * specNorm;
                const float pR = (numCh >= 2) ? (std::abs(zR_[static_cast<size_t>(k)]) * specNorm) : pL;
                const float pM = 0.5f * (pL + pR);

                const float dL = std::abs(zOrigL_[static_cast<size_t>(k)] - zL_[static_cast<size_t>(k)]) * specNorm;
                const float dR = (numCh >= 2) ? (std::abs(zOrigR_[static_cast<size_t>(k)] - zR_[static_cast<size_t>(k)]) * specNorm) : dL;
                const float dM = 0.5f * (dL + dR);

                prePeak = std::max(prePeak, oM);
                postPeak = std::max(postPeak, pM);
                deltaPeak = std::max(deltaPeak, dM);
                maskPeak = std::max(maskPeak, std::sqrt(maskPsd_[static_cast<size_t>(k)]));
                minG = std::min(minG, gTotal_[static_cast<size_t>(k)]);
                eqSum += eqCurveDb_[static_cast<size_t>(k)];
            }

            const float preDb = clampf(linToDb(prePeak, 1.0e-5f), -96.0f, 6.0f);
            const float postDb = clampf(linToDb(postPeak, 1.0e-5f), -96.0f, 6.0f);
            const float deltaDb = clampf(linToDb(deltaPeak, 1.0e-5f), -96.0f, 6.0f);
            const float maskDb = clampf(linToDb(maskPeak, 1.0e-5f), -96.0f, 6.0f);
            const float grDb = clampf(-linToDb(std::max(minG, 1.0e-4f)), 0.0f, 24.0f);
            const float eqDb = eqSum / static_cast<float>(k1 - k0 + 1);

            const size_t idx = static_cast<size_t>(i);
            preSpecSm_[idx]   = a * preSpecSm_[idx]   + b * preDb;
            postSpecSm_[idx]  = a * postSpecSm_[idx]  + b * postDb;
            deltaSpecSm_[idx] = a * deltaSpecSm_[idx] + b * deltaDb;
            maskSpecSm_[idx]  = a * maskSpecSm_[idx]  + b * maskDb;
            grSpecSm_[idx]    = (grDb > grSpecSm_[idx]) ? (0.4f * grSpecSm_[idx] + 0.6f * grDb)
                                                        : (0.88f * grSpecSm_[idx] + 0.12f * grDb);
            eqSpecCur_[idx]   = eqDb;
        }
    }

    double sr_ = 48000.0;
    FftMode fftMode_ = FftMode::Balanced2048;
    int fftOrder_ = 11;
    int nFft_ = 2048;
    int hop_ = 512;
    int numBins_ = 1025;
    int olaSize_ = 4096;

    std::unique_ptr<juce::dsp::FFT> fft_;
    std::vector<float> win_;
    std::vector<float> inRingL_, inRingR_;
    std::vector<float> outRingL_, outRingR_;
    std::vector<float> fftBufL_, fftBufR_;
    std::vector<float> freqs_;

    std::vector<std::complex<float>> zL_, zR_, zOrigL_, zOrigR_;
    std::vector<float> magL_, magR_, magMono_, psd_, maskPsd_, gTotal_, eqCurveDb_, carverGain_;

    int inWrite_ = 0;
    int hopCnt_ = 0;
    int outWrite_ = 512;
    int outRead_ = 0;

    DelayLine dryDelayL_, dryDelayR_;

    // Sub-engines
    LrDelayAligner aligner_;
    LrSpectralBalancer balancer_;
    DynamicSpectralCarver carver_;
    PsychoacousticEngine psycho_;
    CausalHpss hpss_;
    ExpanderStageRT expanderStage_;
    SmartDenoiseStageRT denoiseStage_;
    DeResonatorStageRT deresStage_;
    ShimmerStageRT shimmerStage_;
    GainApplicationStageRT gainStage_;
    NoiseResynthStageRT noiseResynthStage_;
    PhaseBlurStageRT phaseBlurStage_;
    SwishRepairStageRT swishStage_;
    HfDecorrelationStageRT decorrelateStage_;
    LowEndStageRT lowEndStage_;
    TonalBalanceStageRT tonalBalanceStage_;
    TransientPunchStageRT transientPunchStage_;
    StereoTranslationStageRT stereoTransStage_;
    HarmonicEnhanceStageRT harmonicStage_;
    HfResynthRT hfResynth_;
    TonalRepairRT tonalRepair_;
    MasteringChainRT mastering_;
    AutoLearnAnalyzer autoLearn_;
    FastRng rng_;

    // State & telemetry cache
    float prevBandDb_ = -100.0f;
    bool hasPrevBandDb_ = false;
    float curArtifactConf_ = 0.0f;
    float lastFlatness_ = 0.0f;
    float lastFlux_ = 0.0f;
    float lastSpectralGrDb_ = 0.0f;
    int lastNumWhines_ = 0;
    std::array<float, 16> lastWhineFreqHz_{};
    std::array<float, 16> lastWhineDepthDb_{};
    float corrLrEma_ = 1.0f;
    float subSideRatioEma_ = 0.0f;

    float specAlpha_ = 0.8f;
    std::array<float, TelemetryFrame::kSpectrumPoints> telFreqHz_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> preSpecSm_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> postSpecSm_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> deltaSpecSm_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> maskSpecSm_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> grSpecSm_{};
    std::array<float, TelemetryFrame::kSpectrumPoints> eqSpecCur_{};
};

} // namespace deshimmer::dsp
