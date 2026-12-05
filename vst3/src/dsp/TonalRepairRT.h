#pragma once

#include "../PluginParams.h"
#include "DspUtils.h"
#include <juce_dsp/juce_dsp.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Real-Time Tonal Self-Consistency Engine
// Causal streaming implementation of deshimmer/tonal/{tracking,harmonic_field,repair}.py:
//   1. Zero-padded Hann QIFFT (2048 window -> 4096 FFT, hop 512) with quadratic
//      log-magnitude peak interpolation & finite Hann-lobe fit validation (err <= 0.15)
//   2. One-to-one partial track continuation (max_step_cents <= 100) with per-channel
//      support verification & phase-advance frequency uncertainty estimation
//   3. Online Harmonic Field regression: candidate fundamental divisors, alternating
//      medians over causal sliding track history (log2(f) = offset_i + shared_motion[t]),
//      >= 75% stable core, >= 4 members, independent-voice peer protection & ambiguity guard
//   4. Continuous-phase Cubic Hermite sinusoidal residual replacement:
//      output += fade * amp * (cos(phase + delta) - cos(phase))
//      Added directly to a 1-hop lookahead buffer (exact 512-sample PDC latency,
//      zero heap allocations in audio callback!)
// ============================================================================
class TonalRepairRT {
public:
    static constexpr int kWinSize = 2048;
    static constexpr int kZeroPad = 2;
    static constexpr int kFftOrder = 12; // 2^12 = 4096
    static constexpr int kFftSize = 1 << kFftOrder;
    static constexpr int kNumBins = kFftSize / 2 + 1;
    static constexpr int kHop = 512;
    static constexpr int kLatencySamples = kHop; // Exact 1-hop lookahead for Hermite synthesis

    static constexpr int kMaxTracks = 48;
    static constexpr int kHistoryLen = 10;
    static constexpr int kMinTrackFrames = 4;
    static constexpr int kMinFamilyPartials = 4;
    static constexpr int kMaxPeaks = 64;

    struct Stats {
        int trackedPartials = 0;
        int families = 0;
        int changedPartials = 0;
        float medianDisagreementCents = 0.0f;
        int numDisplayPartials = 0;
        std::array<float, 16> partialFreqHz{};
        std::array<float, 16> partialShiftCents{};
    };

    TonalRepairRT() : fft_(kFftOrder) {
        initWindowAndDirichlet();
    }

    void prepare(double sr) {
        sr_ = sr;
        inRingL_.assign(kWinSize, 0.0f);
        inRingR_.assign(kWinSize, 0.0f);
        outDelayL_.assign(kHop * 4, 0.0f);
        outDelayR_.assign(kHop * 4, 0.0f);
        fftBufL_.assign(kFftSize * 2, 0.0f);
        fftBufR_.assign(kFftSize * 2, 0.0f);
        specL_.assign(kNumBins, {0.0f, 0.0f});
        specR_.assign(kNumBins, {0.0f, 0.0f});
        magPower_.assign(kNumBins, 0.0f);
        magDb_.assign(kNumBins, -140.0f);
        reset();
    }

    void reset() noexcept {
        std::fill(inRingL_.begin(), inRingL_.end(), 0.0f);
        std::fill(inRingR_.begin(), inRingR_.end(), 0.0f);
        std::fill(outDelayL_.begin(), outDelayL_.end(), 0.0f);
        std::fill(outDelayR_.begin(), outDelayR_.end(), 0.0f);
        inWrite_ = 0;
        hopCounter_ = 0;
        delayWrite_ = 0;
        delayRead_ = 0;
        frameCounter_ = 0;
        for (auto& tr : tracks_) tr.active = false;
        stats_ = Stats{};
    }

    int latencySamples() const noexcept { return kLatencySamples; }
    const Stats& stats() const noexcept { return stats_; }

    // Process one stereo sample pair with exact kHop latency.
    // Note: when amount <= 1e-6, still delays by exact kHop so dry alignment stays bit-exact!
    inline void processSample(float& l, float& r, int numCh, float amount, float maxShiftCents) noexcept {
        // Store incoming sample into analysis ring and 1-hop output synthesis buffer
        inRingL_[static_cast<size_t>(inWrite_)] = l;
        inRingR_[static_cast<size_t>(inWrite_)] = (numCh >= 2) ? r : l;
        inWrite_ = (inWrite_ + 1) % kWinSize;

        const int bufSize = kHop * 4;
        outDelayL_[static_cast<size_t>(delayWrite_)] = l;
        outDelayR_[static_cast<size_t>(delayWrite_)] = (numCh >= 2) ? r : l;
        delayWrite_ = (delayWrite_ + 1) % bufSize;

        ++hopCounter_;
        if (hopCounter_ >= kHop) {
            hopCounter_ = 0;
            // The hop that just finished sits right before delayWrite_ in outDelay
            const int hopStartIdx = (delayWrite_ - kHop + bufSize) % bufSize;
            if (amount > 1.0e-6f) {
                analyzeAndSynthesizeHop(hopStartIdx, numCh, clampf(amount, 0.0f, 1.0f),
                                        std::max(1.0f, maxShiftCents));
            } else {
                // Reset track states cleanly when disabled so re-enabling starts fresh
                for (auto& tr : tracks_) tr.active = false;
                stats_ = Stats{};
            }
        }

        // Read out the 1-hop delayed (and synthesized) sample
        const int readIdx = (delayWrite_ - 1 - kHop + bufSize) % bufSize;
        l = outDelayL_[static_cast<size_t>(readIdx)];
        if (numCh >= 2)
            r = outDelayR_[static_cast<size_t>(readIdx)];
    }

private:
    struct Peak {
        float freqHz = 0.0f;
        std::complex<float> coeffL{0.0f, 0.0f};
        std::complex<float> coeffR{0.0f, 0.0f};
        float power = 0.0f;
    };

    struct Track {
        bool active = false;
        int age = 0;          // total consecutive frames observed
        int histCount = 0;    // min(age, kHistoryLen)
        int histWrite = 0;    // circular index
        int chSupportAge[2]{0, 0};

        std::array<float, kHistoryLen> freqHist{};
        std::array<std::complex<float>, kHistoryLen> coeffLHist{};
        std::array<std::complex<float>, kHistoryLen> coeffRHist{};

        // Previous frame state for continuous Hermite synthesis across the hop
        float prevFreqHz = 0.0f;
        float prevDeltaFreqHz = 0.0f;
        double phaseDeltaAccum = 0.0; // continuous integrated phase correction (rad)
        float prevAmpL = 0.0f, prevAmpR = 0.0f;
        float prevPhiL = 0.0f, prevPhiR = 0.0f;
        bool hasPrevSynth = false;
        float fadeEnv = 0.0f;

        // Per-frame harmonic field assignment results
        float correctionCents = 0.0f;
        bool inFamily = false;
        bool ambiguous = false;
    };

    void initWindowAndDirichlet() {
        window_.resize(kWinSize);
        double wSum = 0.0;
        for (int n = 0; n < kWinSize; ++n) {
            // Periodic Hann window matching np.hanning(n_fft + 1)[:-1]
            const float w = 0.5f - 0.5f * std::cos(kTwoPi * static_cast<float>(n) / static_cast<float>(kWinSize));
            window_[static_cast<size_t>(n)] = w;
            wSum += w;
        }
        windowNorm_ = static_cast<float>(2.0 / wSum);

        // Precompute centering phase twist exp(+j * 2pi * k * (N/2) / M)
        // Since N/2 = 1024 and M = 4096, 2pi * k * 1024 / 4096 = pi/2 * k -> exact cyclic (1, j, -1, -j)!
    }

    // Exact finite centered periodic Hann lobe magnitude at fractional bin offset `delta`
    static inline float hannLobeMag(float delta) noexcept {
        auto dirichlet = [](float v) noexcept -> std::complex<float> {
            const float n = static_cast<float>(kWinSize);
            if (std::abs(v) < 1.0e-6f)
                return {1.0f, 0.0f};
            const float x = kPi * v;
            const float xN = x / n;
            const float ratio = (std::sin(x) / x) / (std::sin(xN) / xN);
            return {ratio * std::cos(xN), ratio * std::sin(xN)};
        };
        const auto d0 = dirichlet(delta);
        const auto dm = dirichlet(delta - 1.0f);
        const auto dp = dirichlet(delta + 1.0f);
        return std::abs(d0 + 0.5f * (dm + dp));
    }

    void extractPeaks(int numCh, std::array<Peak, kMaxPeaks>& outPeaks, int& outCount) noexcept {
        outCount = 0;
        // Fill zero-padded windowed FFT buffers from causal ring
        std::fill(fftBufL_.begin(), fftBufL_.end(), 0.0f);
        if (numCh >= 2) std::fill(fftBufR_.begin(), fftBufR_.end(), 0.0f);

        for (int n = 0; n < kWinSize; ++n) {
            const int rIdx = (inWrite_ + n) % kWinSize;
            const float w = window_[static_cast<size_t>(n)];
            fftBufL_[static_cast<size_t>(n)] = inRingL_[static_cast<size_t>(rIdx)] * w;
            if (numCh >= 2)
                fftBufR_[static_cast<size_t>(n)] = inRingR_[static_cast<size_t>(rIdx)] * w;
        }

        fft_.performRealOnlyForwardTransform(fftBufL_.data(), true);
        if (numCh >= 2)
            fft_.performRealOnlyForwardTransform(fftBufR_.data(), true);

        // Unpack + apply exact centering phase twist exp(+j * (pi/2) * k)
        // k % 4 == 0: (re, im), 1: (-im, re), 2: (-re, -im), 3: (im, -re)
        float maxMag = 0.0f;
        for (int k = 0; k < kNumBins; ++k) {
            auto twist = [k](float re, float im) noexcept -> std::complex<float> {
                switch (k & 3) {
                    case 0: return {re, im};
                    case 1: return {-im, re};
                    case 2: return {-re, -im};
                    default: return {im, -re};
                }
            };
            const auto zL = twist(fftBufL_[static_cast<size_t>(2 * k)], fftBufL_[static_cast<size_t>(2 * k + 1)]);
            specL_[static_cast<size_t>(k)] = zL;
            float pSum = std::norm(zL);
            if (numCh >= 2) {
                const auto zR = twist(fftBufR_[static_cast<size_t>(2 * k)], fftBufR_[static_cast<size_t>(2 * k + 1)]);
                specR_[static_cast<size_t>(k)] = zR;
                pSum = 0.5f * (pSum + std::norm(zR));
            } else {
                specR_[static_cast<size_t>(k)] = zL;
            }
            const float m = std::sqrt(pSum);
            magPower_[static_cast<size_t>(k)] = m;
            if (m > maxMag) maxMag = m;
        }

        const float floorLin = std::max(maxMag * dbToLin(-60.0f), 1.0e-12f);
        for (int k = 0; k < kNumBins; ++k)
            magDb_[static_cast<size_t>(k)] = 20.0f * std::log10(std::max(magPower_[static_cast<size_t>(k)], floorLin));

        constexpr int kLobeRad = 2 * kZeroPad; // +/- 4 bins
        constexpr float kPromDb = 12.0f;
        constexpr float kMaxLobeErr = 0.15f;
        const float minHz = 40.0f;
        const float maxHz = std::min(16000.0f, static_cast<float>(sr_ * 0.45));
        const float binHz = static_cast<float>(sr_) / static_cast<float>(kFftSize);

        // Scan local maxima with >= 12 dB local prominence
        for (int k = kLobeRad + 1; k < kNumBins - kLobeRad - 1; ++k) {
            const float dbK = magDb_[static_cast<size_t>(k)];
            if (dbK <= magDb_[static_cast<size_t>(k - 1)] || dbK < magDb_[static_cast<size_t>(k + 1)])
                continue;

            // Check prominence against local troughs within +/- 3*kLobeRad
            float minLeft = dbK, minRight = dbK;
            for (int d = 1; d <= kLobeRad * 3 && k - d >= 0; ++d)
                minLeft = std::min(minLeft, magDb_[static_cast<size_t>(k - d)]);
            for (int d = 1; d <= kLobeRad * 3 && k + d < kNumBins; ++d)
                minRight = std::min(minRight, magDb_[static_cast<size_t>(k + d)]);
            if (dbK - std::max(minLeft, minRight) < kPromDb)
                continue;

            // QIFFT quadratic log-magnitude peak interpolation
            const float dM = magDb_[static_cast<size_t>(k - 1)];
            const float dP = magDb_[static_cast<size_t>(k + 1)];
            const float curv = dM - 2.0f * dbK + dP;
            if (curv >= -1.0e-7f) continue;
            const float offset = clampf((dM - dP) / (2.0f * curv), -0.5f, 0.5f);
            const float freq = (static_cast<float>(k) + offset) * binHz;
            if (freq < minHz || freq > maxHz) continue;

            // Finite centered Hann lobe shape verification (matches tracking.py)
            std::array<float, 2 * kLobeRad + 1> tmpl{};
            float sumT2 = 0.0f;
            float dotObsT = 0.0f;
            float obsNorm2 = 0.0f;
            for (int j = -kLobeRad; j <= kLobeRad; ++j) {
                const float delta = (static_cast<float>(j) - offset) / static_cast<float>(kZeroPad);
                const float tv = hannLobeMag(delta);
                tmpl[static_cast<size_t>(j + kLobeRad)] = tv;
                sumT2 += tv * tv;
                const float ov = magPower_[static_cast<size_t>(k + j)];
                dotObsT += ov * tv;
                obsNorm2 += ov * ov;
            }
            const float amp = dotObsT / std::max(sumT2, kEps);
            if (amp <= floorLin) continue;

            float err2 = 0.0f;
            for (int j = -kLobeRad; j <= kLobeRad; ++j) {
                const float diff = magPower_[static_cast<size_t>(k + j)] - amp * tmpl[static_cast<size_t>(j + kLobeRad)];
                err2 += diff * diff;
            }
            const float relErr = std::sqrt(err2) / std::max(std::sqrt(obsNorm2), floorLin);
            if (relErr > kMaxLobeErr) continue;

            // Per-channel lobe confidence + complex coefficient interpolation
            auto channelCoeff = [&](const std::vector<std::complex<float>>& spec) noexcept -> std::complex<float> {
                float cDot = 0.0f, cNorm2 = 0.0f;
                for (int j = -kLobeRad; j <= kLobeRad; ++j) {
                    const float cv = std::abs(spec[static_cast<size_t>(k + j)]);
                    cDot += cv * tmpl[static_cast<size_t>(j + kLobeRad)];
                    cNorm2 += cv * cv;
                }
                const float cAmp = cDot / std::max(sumT2, kEps);
                float cErr2 = 0.0f;
                for (int j = -kLobeRad; j <= kLobeRad; ++j) {
                    const float diff = std::abs(spec[static_cast<size_t>(k + j)]) - cAmp * tmpl[static_cast<size_t>(j + kLobeRad)];
                    cErr2 += diff * diff;
                }
                const float cRelErr = std::sqrt(cErr2) / std::max(std::sqrt(cNorm2), floorLin);
                if (cRelErr > kMaxLobeErr || cAmp <= floorLin)
                    return {0.0f, 0.0f};

                const int nb = k + (offset >= 0.0f ? 1 : -1);
                const float aOff = std::abs(offset);
                const auto interpZ = (1.0f - aOff) * spec[static_cast<size_t>(k)] + aOff * spec[static_cast<size_t>(nb)];
                const float phi = std::arg(interpZ);
                return std::polar(cAmp * windowNorm_, phi);
            };

            const auto cL = channelCoeff(specL_);
            const auto cR = (numCh >= 2) ? channelCoeff(specR_) : cL;
            const float pwr = std::norm(cL) + (numCh >= 2 ? std::norm(cR) : 0.0f);
            if (pwr <= kEps) continue;

            Peak pk{freq, cL, cR, pwr};
            if (outCount < kMaxPeaks) {
                outPeaks[static_cast<size_t>(outCount++)] = pk;
            } else {
                // Keep strongest peaks
                int minIdx = 0;
                for (int i = 1; i < kMaxPeaks; ++i)
                    if (outPeaks[static_cast<size_t>(i)].power < outPeaks[static_cast<size_t>(minIdx)].power)
                        minIdx = i;
                if (pk.power > outPeaks[static_cast<size_t>(minIdx)].power)
                    outPeaks[static_cast<size_t>(minIdx)] = pk;
            }
        }
    }

    void updateTracks(const std::array<Peak, kMaxPeaks>& peaks, int numPeaks) noexcept {
        constexpr float kMaxStepCents = 100.0f;

        std::array<bool, kMaxTracks> trackMatched{};
        std::array<bool, kMaxPeaks> peakMatched{};

        // Greedy minimum-cost one-to-one assignment within 100 cents
        while (true) {
            float bestCost = kMaxStepCents;
            int bestT = -1, bestP = -1;
            for (int t = 0; t < kMaxTracks; ++t) {
                if (!tracks_[static_cast<size_t>(t)].active || trackMatched[static_cast<size_t>(t)])
                    continue;
                const float pred = tracks_[static_cast<size_t>(t)].prevFreqHz;
                for (int p = 0; p < numPeaks; ++p) {
                    if (peakMatched[static_cast<size_t>(p)]) continue;
                    const float cents = std::abs(1200.0f * std::log2(peaks[static_cast<size_t>(p)].freqHz / std::max(pred, 1.0f)));
                    if (cents < bestCost) {
                        bestCost = cents;
                        bestT = t;
                        bestP = p;
                    }
                }
            }
            if (bestT < 0) break;

            trackMatched[static_cast<size_t>(bestT)] = true;
            peakMatched[static_cast<size_t>(bestP)] = true;

            auto& tr = tracks_[static_cast<size_t>(bestT)];
            const auto& pk = peaks[static_cast<size_t>(bestP)];
            const int slot = tr.histWrite;
            tr.freqHist[static_cast<size_t>(slot)] = pk.freqHz;
            tr.coeffLHist[static_cast<size_t>(slot)] = pk.coeffL;
            tr.coeffRHist[static_cast<size_t>(slot)] = pk.coeffR;
            tr.histWrite = (tr.histWrite + 1) % kHistoryLen;
            tr.age++;
            tr.histCount = std::min(tr.histCount + 1, kHistoryLen);
            tr.chSupportAge[0] = (std::abs(pk.coeffL) > 0.0f) ? (tr.chSupportAge[0] + 1) : 0;
            tr.chSupportAge[1] = (std::abs(pk.coeffR) > 0.0f) ? (tr.chSupportAge[1] + 1) : 0;
        }

        // Retire unmatched tracks (no prediction across gaps, matches tracking.py)
        for (int t = 0; t < kMaxTracks; ++t) {
            if (tracks_[static_cast<size_t>(t)].active && !trackMatched[static_cast<size_t>(t)]) {
                tracks_[static_cast<size_t>(t)].active = false;
                tracks_[static_cast<size_t>(t)].hasPrevSynth = false;
            }
        }

        // Spawn new tracks for unmatched peaks
        for (int p = 0; p < numPeaks; ++p) {
            if (peakMatched[static_cast<size_t>(p)]) continue;
            int freeSlot = -1;
            for (int t = 0; t < kMaxTracks; ++t) {
                if (!tracks_[static_cast<size_t>(t)].active) {
                    freeSlot = t;
                    break;
                }
            }
            if (freeSlot < 0) break;

            auto& tr = tracks_[static_cast<size_t>(freeSlot)];
            const auto& pk = peaks[static_cast<size_t>(p)];
            tr.active = true;
            tr.age = 1;
            tr.histCount = 1;
            tr.histWrite = 1 % kHistoryLen;
            tr.freqHist[0] = pk.freqHz;
            tr.coeffLHist[0] = pk.coeffL;
            tr.coeffRHist[0] = pk.coeffR;
            tr.prevFreqHz = pk.freqHz;
            tr.prevDeltaFreqHz = 0.0f;
            tr.phaseDeltaAccum = 0.0;
            tr.hasPrevSynth = false;
            tr.fadeEnv = 0.0f;
            tr.chSupportAge[0] = (std::abs(pk.coeffL) > 0.0f) ? 1 : 0;
            tr.chSupportAge[1] = (std::abs(pk.coeffR) > 0.0f) ? 1 : 0;
            tr.correctionCents = 0.0f;
            tr.inFamily = false;
            tr.ambiguous = false;
        }
    }

    // Observed phase-advance vs frequency uncertainty in cents (tracking.py::uncertainty_cents)
    float trackUncertaintyCents(const Track& tr) const noexcept {
        const int n = tr.histCount;
        if (n < 2) return 2.0f;
        std::array<float, kHistoryLen> errs{};
        int cnt = 0;

        // Pick stronger channel
        float pL = 0.0f, pR = 0.0f;
        for (int i = 0; i < n; ++i) {
            const int idx = (tr.histWrite - n + i + kHistoryLen) % kHistoryLen;
            pL += std::norm(tr.coeffLHist[static_cast<size_t>(idx)]);
            pR += std::norm(tr.coeffRHist[static_cast<size_t>(idx)]);
        }
        const bool useL = (pL >= pR);

        for (int i = 1; i < n; ++i) {
            const int i0 = (tr.histWrite - n + i - 1 + kHistoryLen) % kHistoryLen;
            const int i1 = (tr.histWrite - n + i + kHistoryLen) % kHistoryLen;
            const float f0 = tr.freqHist[static_cast<size_t>(i0)];
            const float f1 = tr.freqHist[static_cast<size_t>(i1)];
            const float midF = 0.5f * (f0 + f1);
            const auto c0 = useL ? tr.coeffLHist[static_cast<size_t>(i0)] : tr.coeffRHist[static_cast<size_t>(i0)];
            const auto c1 = useL ? tr.coeffLHist[static_cast<size_t>(i1)] : tr.coeffRHist[static_cast<size_t>(i1)];
            const float adv = std::arg(c1 * std::conj(c0));
            const float expAdv = kTwoPi * midF * static_cast<float>(kHop) / static_cast<float>(sr_);
            const float errRad = std::arg(std::polar(1.0f, adv - expAdv));
            const float errHz = std::abs(errRad) * static_cast<float>(sr_) / (kTwoPi * static_cast<float>(kHop));
            errs[static_cast<size_t>(cnt++)] = 1200.0f * std::log2(1.0f + errHz / std::max(midF, 1.0f));
        }
        if (cnt == 0) return 2.0f;
        std::sort(errs.begin(), errs.begin() + cnt);
        const int idx95 = std::min(cnt - 1, static_cast<int>(std::floor(0.95f * static_cast<float>(cnt - 1))));
        return errs[static_cast<size_t>(idx95)];
    }

    // Online Harmonic Field Regression (exact port of harmonic_field.py over causal window)
    void fitHarmonicField(float amount, float maxShiftCents) noexcept {
        constexpr float kFamTolCents = 50.0f;
        constexpr float kConsistencyCents = 2.0f;
        constexpr float kStableFraction = 0.75f;
        constexpr int kFitIterations = 6;

        // Gather mature tracks (age >= 4)
        std::array<int, kMaxTracks> mature{};
        std::array<float, kMaxTracks> centers{};
        std::array<float, kMaxTracks> tolerances{};
        int nMat = 0;

        for (int t = 0; t < kMaxTracks; ++t) {
            auto& tr = tracks_[static_cast<size_t>(t)];
            tr.correctionCents = 0.0f;
            tr.inFamily = false;
            tr.ambiguous = false;
            if (!tr.active || tr.histCount < kMinTrackFrames) continue;

            std::array<float, kHistoryLen> fCopy{};
            for (int i = 0; i < tr.histCount; ++i) {
                const int idx = (tr.histWrite - tr.histCount + i + kHistoryLen) % kHistoryLen;
                fCopy[static_cast<size_t>(i)] = tr.freqHist[static_cast<size_t>(idx)];
            }
            centers[static_cast<size_t>(nMat)] = smallMedian<kHistoryLen>(fCopy.data(), tr.histCount);
            tolerances[static_cast<size_t>(nMat)] = std::max(kConsistencyCents, trackUncertaintyCents(tr));
            mature[static_cast<size_t>(nMat)] = t;
            ++nMat;
        }

        stats_.trackedPartials = nMat;
        stats_.families = 0;
        stats_.changedPartials = 0;
        stats_.medianDisagreementCents = 0.0f;
        stats_.numDisplayPartials = 0;

        if (nMat < kMinFamilyPartials)
            return;

        // 1. Connect stable peers (protects independent voices from being pulled into another voice)
        std::array<int, kMaxTracks> stablePeerCount{};
        for (int a = 0; a < nMat; ++a) {
            const auto& trA = tracks_[static_cast<size_t>(mature[static_cast<size_t>(a)])];
            for (int b = a + 1; b < nMat; ++b) {
                const auto& trB = tracks_[static_cast<size_t>(mature[static_cast<size_t>(b)])];
                const int len = std::min(trA.histCount, trB.histCount);
                if (len < kMinTrackFrames) continue;
                std::array<float, kHistoryLen> ratios{};
                for (int i = 0; i < len; ++i) {
                    const int iA = (trA.histWrite - len + i + kHistoryLen) % kHistoryLen;
                    const int iB = (trB.histWrite - len + i + kHistoryLen) % kHistoryLen;
                    ratios[static_cast<size_t>(i)] = 1200.0f * std::log2(trA.freqHist[static_cast<size_t>(iA)] /
                                                                         std::max(trB.freqHist[static_cast<size_t>(iB)], 1.0f));
                }
                const float medR = smallMedian<kHistoryLen>(ratios.data(), len);
                std::array<float, kHistoryLen> devs{};
                for (int i = 0; i < len; ++i) devs[static_cast<size_t>(i)] = std::abs(ratios[static_cast<size_t>(i)] - medR);
                std::sort(devs.begin(), devs.begin() + len);
                const float q95 = devs[static_cast<size_t>(std::min(len - 1, static_cast<int>(0.95f * static_cast<float>(len - 1))))];
                if (q95 <= kConsistencyCents) {
                    stablePeerCount[static_cast<size_t>(a)]++;
                    stablePeerCount[static_cast<size_t>(b)]++;
                }
            }
        }

        // 2. Propose and fit candidate families using anchor divisors (bounded for real-time speed)
        struct FamCandidate {
            int nMembers = 0;
            int stableCount = 0;
            float totalPower = 0.0f;
            std::array<int, kMaxTracks> matIdx{};
            std::array<float, kMaxTracks> latestDisagreeCents{};
            std::array<bool, kMaxTracks> isStable{};
        };
        std::array<FamCandidate, 24> candidates{};
        int nCand = 0;

        for (int anchor = 0; anchor < nMat && nCand < 24; ++anchor) {
            const float fAnchor = centers[static_cast<size_t>(anchor)];
            const int maxDiv = std::min(12, std::max(1, static_cast<int>(fAnchor / 40.0f)));
            for (int div = 1; div <= maxDiv && nCand < 24; ++div) {
                const float f0 = fAnchor / static_cast<float>(div);
                if (f0 < 40.0f || f0 > 4000.0f) continue;

                // Collect unique harmonic orders within family tolerance
                std::array<int, kMaxTracks> selMat{};
                std::array<int, kMaxTracks> selOrd{};
                int nSel = 0;
                for (int m = 0; m < nMat; ++m) {
                    const int ord = static_cast<int>(std::lround(centers[static_cast<size_t>(m)] / f0));
                    if (ord <= 0) continue;
                    const float err = std::abs(1200.0f * std::log2(centers[static_cast<size_t>(m)] / (static_cast<float>(ord) * f0)));
                    if (err <= kFamTolCents) {
                        selMat[static_cast<size_t>(nSel)] = m;
                        selOrd[static_cast<size_t>(nSel)] = ord;
                        ++nSel;
                    }
                }
                if (nSel < kMinFamilyPartials) continue;

                // Filter out duplicate orders (ambiguous)
                std::array<int, kMaxTracks> uniqueMat{};
                int nUniq = 0;
                for (int i = 0; i < nSel; ++i) {
                    int cnt = 0;
                    for (int j = 0; j < nSel; ++j)
                        if (selOrd[static_cast<size_t>(j)] == selOrd[static_cast<size_t>(i)]) ++cnt;
                    if (cnt == 1)
                        uniqueMat[static_cast<size_t>(nUniq++)] = selMat[static_cast<size_t>(i)];
                }
                if (nUniq < kMinFamilyPartials) continue;

                // Check common causal window length
                int winLen = kHistoryLen;
                for (int i = 0; i < nUniq; ++i)
                    winLen = std::min(winLen, tracks_[static_cast<size_t>(mature[static_cast<size_t>(uniqueMat[static_cast<size_t>(i)])])].histCount);
                if (winLen < kMinTrackFrames) continue;

                // Alternating-median regression: log2(f[r, t]) = offsets[r] + motion[t]
                float logF[kMaxTracks][kHistoryLen];
                float offsets[kMaxTracks];
                float motion[kHistoryLen];

                for (int r = 0; r < nUniq; ++r) {
                    const auto& tr = tracks_[static_cast<size_t>(mature[static_cast<size_t>(uniqueMat[static_cast<size_t>(r)])])];
                    for (int t = 0; t < winLen; ++t) {
                        const int idx = (tr.histWrite - winLen + t + kHistoryLen) % kHistoryLen;
                        logF[r][t] = std::log2(std::max(tr.freqHist[static_cast<size_t>(idx)], 1.0f));
                    }
                    offsets[r] = smallMedian<kHistoryLen>(logF[r], winLen);
                }

                std::array<float, kMaxTracks> colTmp{};
                std::array<float, kHistoryLen> rowTmp{};
                for (int it = 0; it < kFitIterations; ++it) {
                    for (int t = 0; t < winLen; ++t) {
                        for (int r = 0; r < nUniq; ++r)
                            colTmp[static_cast<size_t>(r)] = logF[r][t] - offsets[r];
                        motion[t] = smallMedian<kMaxTracks>(colTmp.data(), nUniq);
                    }
                    for (int r = 0; r < nUniq; ++r) {
                        for (int t = 0; t < winLen; ++t)
                            rowTmp[static_cast<size_t>(t)] = logF[r][t] - motion[t];
                        offsets[r] = smallMedian<kHistoryLen>(rowTmp.data(), winLen);
                    }
                }

                // Evaluate stable majority
                FamCandidate cand{};
                cand.nMembers = nUniq;
                int stableCnt = 0;
                bool blockedByPeerVoice = false;

                for (int r = 0; r < nUniq; ++r) {
                    const int mIdx = uniqueMat[static_cast<size_t>(r)];
                    cand.matIdx[static_cast<size_t>(r)] = mIdx;
                    std::array<float, kHistoryLen> errs{};
                    for (int t = 0; t < winLen; ++t)
                        errs[static_cast<size_t>(t)] = std::abs(1200.0f * (logF[r][t] - (offsets[r] + motion[t])));
                    std::sort(errs.begin(), errs.begin() + winLen);
                    const float q95 = errs[static_cast<size_t>(std::min(winLen - 1, static_cast<int>(0.95f * static_cast<float>(winLen - 1))))];
                    const bool isStab = (q95 <= tolerances[static_cast<size_t>(mIdx)]);
                    cand.isStable[static_cast<size_t>(r)] = isStab;
                    if (isStab) {
                        ++stableCnt;
                    } else if (stablePeerCount[static_cast<size_t>(mIdx)] >= kMinFamilyPartials - 1) {
                        blockedByPeerVoice = true;
                    }
                }

                if (blockedByPeerVoice) continue;
                if (static_cast<float>(stableCnt) / static_cast<float>(nUniq) < kStableFraction) continue;

                // Recompute shared motion from agreeing stable core ONLY (matches harmonic_field.py line 176)
                for (int t = 0; t < winLen; ++t) {
                    int sCnt = 0;
                    for (int r = 0; r < nUniq; ++r)
                        if (cand.isStable[static_cast<size_t>(r)])
                            colTmp[static_cast<size_t>(sCnt++)] = logF[r][t] - offsets[r];
                    motion[t] = smallMedian<kMaxTracks>(colTmp.data(), sCnt);
                }

                float totP = 0.0f;
                for (int r = 0; r < nUniq; ++r) {
                    const auto& tr = tracks_[static_cast<size_t>(mature[static_cast<size_t>(cand.matIdx[static_cast<size_t>(r)])])];
                    const int lastSlot = (tr.histWrite - 1 + kHistoryLen) % kHistoryLen;
                    totP += std::norm(tr.coeffLHist[static_cast<size_t>(lastSlot)])
                          + std::norm(tr.coeffRHist[static_cast<size_t>(lastSlot)]);
                    // Latest frame disagreement: observed - expected (in cents)
                    cand.latestDisagreeCents[static_cast<size_t>(r)] =
                        1200.0f * (logF[r][winLen - 1] - (offsets[r] + motion[winLen - 1]));
                }
                cand.stableCount = stableCnt;
                cand.totalPower = totP;

                // Skip duplicate member set
                bool dup = false;
                for (int c = 0; c < nCand; ++c) {
                    if (candidates[static_cast<size_t>(c)].nMembers == cand.nMembers) {
                        bool same = true;
                        for (int r = 0; r < cand.nMembers; ++r)
                            if (candidates[static_cast<size_t>(c)].matIdx[static_cast<size_t>(r)] != cand.matIdx[static_cast<size_t>(r)])
                                same = false;
                        if (same) { dup = true; break; }
                    }
                }
                if (!dup)
                    candidates[static_cast<size_t>(nCand++)] = cand;
            }
        }

        if (nCand == 0) return;

        // 3. Mark ambiguous partials claimed by disjoint stable cores
        std::array<bool, kMaxTracks> matAmbiguous{};
        for (int a = 0; a < nCand; ++a) {
            for (int b = a + 1; b < nCand; ++b) {
                for (int ra = 0; ra < candidates[static_cast<size_t>(a)].nMembers; ++ra) {
                    const int m = candidates[static_cast<size_t>(a)].matIdx[static_cast<size_t>(ra)];
                    bool inB = false;
                    for (int rb = 0; rb < candidates[static_cast<size_t>(b)].nMembers; ++rb)
                        if (candidates[static_cast<size_t>(b)].matIdx[static_cast<size_t>(rb)] == m) inB = true;
                    if (!inB) continue;

                    // Check if stable cores excluding m are disjoint
                    bool disjoint = true;
                    int coreA = 0, coreB = 0;
                    for (int ia = 0; ia < candidates[static_cast<size_t>(a)].nMembers; ++ia) {
                        const int ma = candidates[static_cast<size_t>(a)].matIdx[static_cast<size_t>(ia)];
                        if (ma == m || !candidates[static_cast<size_t>(a)].isStable[static_cast<size_t>(ia)]) continue;
                        ++coreA;
                        for (int ib = 0; ib < candidates[static_cast<size_t>(b)].nMembers; ++ib) {
                            const int mb = candidates[static_cast<size_t>(b)].matIdx[static_cast<size_t>(ib)];
                            if (mb == m || !candidates[static_cast<size_t>(b)].isStable[static_cast<size_t>(ib)]) continue;
                            if (ma == mb) disjoint = false;
                        }
                    }
                    for (int ib = 0; ib < candidates[static_cast<size_t>(b)].nMembers; ++ib) {
                        const int mb = candidates[static_cast<size_t>(b)].matIdx[static_cast<size_t>(ib)];
                        if (mb != m && candidates[static_cast<size_t>(b)].isStable[static_cast<size_t>(ib)]) ++coreB;
                    }
                    if (disjoint && coreA >= kMinFamilyPartials - 1 && coreB >= kMinFamilyPartials - 1)
                        matAmbiguous[static_cast<size_t>(m)] = true;
                }
            }
        }

        // 4. Sort families by (stableCount, totalPower) descending and select disjoint families
        std::sort(candidates.begin(), candidates.begin() + nCand,
                  [](const FamCandidate& x, const FamCandidate& y) {
                      if (x.stableCount != y.stableCount) return x.stableCount > y.stableCount;
                      return x.totalPower > y.totalPower;
                  });

        std::array<bool, kMaxTracks> assigned{};
        std::array<float, kMaxTracks> allDisagrees{};
        int nDisagrees = 0;

        for (int c = 0; c < nCand; ++c) {
            const auto& fam = candidates[static_cast<size_t>(c)];
            bool conflict = false;
            for (int r = 0; r < fam.nMembers; ++r)
                if (assigned[static_cast<size_t>(fam.matIdx[static_cast<size_t>(r)])]) { conflict = true; break; }
            if (conflict) continue;

            stats_.families++;
            for (int r = 0; r < fam.nMembers; ++r) {
                const int mIdx = fam.matIdx[static_cast<size_t>(r)];
                assigned[static_cast<size_t>(mIdx)] = true;
                auto& tr = tracks_[static_cast<size_t>(mature[static_cast<size_t>(mIdx)])];
                tr.inFamily = true;
                tr.ambiguous = matAmbiguous[static_cast<size_t>(mIdx)];
                if (tr.ambiguous) continue;

                const float err = fam.latestDisagreeCents[static_cast<size_t>(r)];
                if (nDisagrees < kMaxTracks)
                    allDisagrees[static_cast<size_t>(nDisagrees++)] = std::abs(err);

                const float tol = tolerances[static_cast<size_t>(mIdx)];
                const float excess = (err >= 0.0f ? 1.0f : -1.0f) * std::max(0.0f, std::abs(err) - tol);
                const float corr = amount * clampf(excess, -maxShiftCents, maxShiftCents);
                tr.correctionCents = corr;
                if (std::abs(corr) > 0.05f)
                    stats_.changedPartials++;

                if (stats_.numDisplayPartials < 16) {
                    const int lastSlot = (tr.histWrite - 1 + kHistoryLen) % kHistoryLen;
                    stats_.partialFreqHz[static_cast<size_t>(stats_.numDisplayPartials)] = tr.freqHist[static_cast<size_t>(lastSlot)];
                    stats_.partialShiftCents[static_cast<size_t>(stats_.numDisplayPartials)] = -corr;
                    stats_.numDisplayPartials++;
                }
            }
        }

        if (nDisagrees > 0)
            stats_.medianDisagreementCents = smallMedian<kMaxTracks>(allDisagrees.data(), nDisagrees);
    }

    // Continuous-Phase Cubic Hermite Sinusoidal Residual Synthesis across the current hop
    void analyzeAndSynthesizeHop(int hopStartIdx, int numCh, float amount, float maxShiftCents) noexcept {
        std::array<Peak, kMaxPeaks> peaks{};
        int numPeaks = 0;
        extractPeaks(numCh, peaks, numPeaks);
        updateTracks(peaks, numPeaks);
        fitHarmonicField(amount, maxShiftCents);

        const double dt = static_cast<double>(kHop) / sr_;
        const int bufSize = kHop * 4;

        for (int t = 0; t < kMaxTracks; ++t) {
            auto& tr = tracks_[static_cast<size_t>(t)];
            if (!tr.active) continue;

            const int lastSlot = (tr.histWrite - 1 + kHistoryLen) % kHistoryLen;
            const float f1 = tr.freqHist[static_cast<size_t>(lastSlot)];
            const auto c1L = tr.coeffLHist[static_cast<size_t>(lastSlot)];
            const auto c1R = tr.coeffRHist[static_cast<size_t>(lastSlot)];
            const float amp1L = std::abs(c1L);
            const float amp1R = std::abs(c1R);
            const float phi1L = std::arg(c1L);
            const float phi1R = std::arg(c1R);

            // Frequency shift matching repair.py: delta_freq = f * expm1(-correction * ln(2) / 1200)
            const float deltaFreq1 = (tr.inFamily && !tr.ambiguous && std::abs(tr.correctionCents) > 1.0e-3f)
                ? static_cast<float>(f1 * std::expm1(-static_cast<double>(tr.correctionCents) * std::log(2.0) / 1200.0))
                : 0.0f;

            if (tr.hasPrevSynth && tr.histCount >= kMinTrackFrames) {
                const bool activeCorrection = (std::abs(deltaFreq1) > 1.0e-3f || std::abs(tr.prevDeltaFreqHz) > 1.0e-3f);
                const float targetFade = activeCorrection ? 1.0f : 0.0f;

                if (activeCorrection || tr.fadeEnv > 1.0e-4f) {
                    const double w0 = kTwoPi * static_cast<double>(tr.prevFreqHz);
                    const double w1 = kTwoPi * static_cast<double>(f1);
                    const double dw0 = kTwoPi * static_cast<double>(tr.prevDeltaFreqHz);
                    const double dw1 = kTwoPi * static_cast<double>(deltaFreq1);

                    // Trapezoidal phase-delta integration matching repair.py
                    const double dPhi0 = tr.phaseDeltaAccum;
                    const double dPhi1 = dPhi0 + 0.5 * (dw0 + dw1) * dt;
                    tr.phaseDeltaAccum = std::fmod(dPhi1, static_cast<double>(kTwoPi));

                    // Cubic Hermite interpolation helper for phase across [0, dt]
                    auto hermiteEval = [&](double p0, double p1, double m0, double m1, double u) noexcept -> double {
                        const double u2 = u * u;
                        const double u3 = u2 * u;
                        const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
                        const double h10 = u3 - 2.0 * u2 + u;
                        const double h01 = -2.0 * u3 + 3.0 * u2;
                        const double h11 = u3 - u2;
                        return h00 * p0 + h10 * (dt * m0) + h01 * p1 + h11 * (dt * m1);
                    };

                    auto synthChannel = [&](std::vector<float>& outBuf, int ch,
                                            float a0, float a1, float p0, float p1) noexcept {
                        if (tr.chSupportAge[ch] < kMinTrackFrames || (a0 <= kEps && a1 <= kEps))
                            return;

                        // Unwrap p1 relative to p0 using expected frequency advance
                        const double expAdv = 0.5 * (w0 + w1) * dt;
                        const double resid = std::arg(std::polar(1.0, static_cast<double>(p1) - static_cast<double>(p0) - expAdv));
                        const double p1Unwrapped = static_cast<double>(p0) + expAdv + resid;

                        for (int n = 0; n < kHop; ++n) {
                            const double u = static_cast<double>(n) / static_cast<double>(kHop);
                            const float fade = tr.fadeEnv + (targetFade - tr.fadeEnv) * static_cast<float>(u);
                            const float amp = a0 + (a1 - a0) * static_cast<float>(u);
                            const double phase = hermiteEval(static_cast<double>(p0), p1Unwrapped, w0, w1, u);
                            const double delta = hermiteEval(dPhi0, dPhi1, dw0, dw1, u);
                            const float sampleDiff = fade * amp * static_cast<float>(std::cos(phase + delta) - std::cos(phase));
                            const int idx = (hopStartIdx + n) % bufSize;
                            outBuf[static_cast<size_t>(idx)] += sampleDiff;
                        }
                    };

                    synthChannel(outDelayL_, 0, tr.prevAmpL, amp1L, tr.prevPhiL, phi1L);
                    if (numCh >= 2)
                        synthChannel(outDelayR_, 1, tr.prevAmpR, amp1R, tr.prevPhiR, phi1R);

                    tr.fadeEnv = targetFade;
                }
            }

            tr.prevFreqHz = f1;
            tr.prevDeltaFreqHz = deltaFreq1;
            tr.prevAmpL = amp1L;
            tr.prevAmpR = amp1R;
            tr.prevPhiL = phi1L;
            tr.prevPhiR = phi1R;
            tr.hasPrevSynth = true;
        }
        ++frameCounter_;
    }

    juce::dsp::FFT fft_;
    double sr_ = 48000.0;
    float windowNorm_ = 1.0f;

    std::vector<float> window_;
    std::vector<float> inRingL_, inRingR_;
    std::vector<float> outDelayL_, outDelayR_;
    std::vector<float> fftBufL_, fftBufR_;
    std::vector<std::complex<float>> specL_, specR_;
    std::vector<float> magPower_, magDb_;

    std::array<Track, kMaxTracks> tracks_{};
    int inWrite_ = 0;
    int hopCounter_ = 0;
    int delayWrite_ = 0;
    int delayRead_ = 0;
    uint64_t frameCounter_ = 0;
    Stats stats_{};
};

} // namespace deshimmer::dsp
