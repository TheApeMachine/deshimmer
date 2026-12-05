#pragma once

#include "../PluginParams.h"
#include "DspUtils.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Real-Time Deterministic Scene Analyzer ("AUTO-LEARN")
// Live streaming port of deshimmer/autotune/analyzer.py!
// Captures ~3.5 seconds of live STFT frames and computes deterministic parameter
// suggestions for: Shimmer band/thr/slope, Flatness window, Smart Denoise,
// De-Resonator whines, Swish/Decorrelate, 5-band Tonal Balance, Transient Punch,
// Mono Bass, Bass Tighten, and Stereo Width / Safe Mono!
// ============================================================================
struct AutoLearnResult {
    bool valid = false;
    float startHz = 5100.0f;
    float endHz = 7200.0f;
    float edgeHz = 200.0f;
    float flatStart = 0.25f;
    float flatEnd = 0.70f;
    float thrDb = 8.0f;
    float slope = 0.6f;

    float denoise = 0.0f;
    float dnFloorDb = -18.0f;

    float deres = 0.0f;
    float deqThrDb = 6.0f;

    float swishRepair = 0.0f;
    float swishStartHz = 3500.0f;
    float swishEndHz = 14000.0f;
    float hfDecorrelate = 0.0f;

    float tonalRepair = 0.5f;

    float tonalBalance = 0.0f;
    float tbLowMidDb = 0.0f;
    float tbAirDb = 0.0f;

    float transientPunch = 0.0f;
    float punchAttackBoostDb = 2.0f;
    float punchLow = 0.5f;
    float punchHigh = 0.5f;

    bool bassMono = false;
    float bassMonoHz = 120.0f;
    float bassTighten = 0.0f;

    float stereoWidth = 1.0f;
    bool stereoSafeMono = false;

    // Diagnostic summary metrics
    int numDetectedWhines = 0;
    float crestFactorDb = 12.0f;
    float phaseCorrelation = 1.0f;
    float subSideRatio = 0.0f;
};

class AutoLearnAnalyzer {
public:
    static constexpr int kMaxScanZones = 120; // 3500..14000 Hz in 100 Hz steps

    void prepare(int numBins, double sr, int hop, const std::vector<float>& freqs) {
        numBins_ = numBins;
        sr_ = sr;
        hop_ = hop;
        freqs_ = freqs;
        targetFrames_ = std::max(64, static_cast<int>(std::lround(3.5 * sr / std::max(1, hop)))); // ~3.5 sec

        logSum_.assign(static_cast<size_t>(numBins), 0.0);
        logSqSum_.assign(static_cast<size_t>(numBins), 0.0);
        magMin_.assign(static_cast<size_t>(numBins), 1.0e30f);
        magMedAcc_.assign(static_cast<size_t>(numBins), 0.0);
        logCur_.assign(static_cast<size_t>(numBins), 0.0f);
        logMed_.assign(static_cast<size_t>(numBins), 0.0f);
        wMeanLog_.assign(static_cast<size_t>(numBins), 0.0f);
        wSmLog_.assign(static_cast<size_t>(numBins), 0.0f);
        wStdLog_.assign(static_cast<size_t>(numBins), 0.0f);
        wStdCopy_.assign(static_cast<size_t>(numBins), 0.0f);
        flatHistory_.reserve(static_cast<size_t>(targetFrames_ + 16));
        reset();
    }

    void reset() noexcept {
        active_ = false;
        framesCaptured_ = 0;
        resultReady_.store(false, std::memory_order_release);
    }

    void startCapture() noexcept {
        std::fill(logSum_.begin(), logSum_.end(), 0.0);
        std::fill(logSqSum_.begin(), logSqSum_.end(), 0.0);
        std::fill(magMin_.begin(), magMin_.end(), 1.0e30f);
        std::fill(magMedAcc_.begin(), magMedAcc_.end(), 0.0);
        zoneHits_.fill(0);
        zonePeakSum_.fill(0.0f);
        zonePeakCnt_.fill(0);
        bandPowSum_.fill(0.0);
        flatHistory_.clear();

        peakAbs_ = 0.0f;
        rmsSumSq_ = 0.0;
        rmsSamples_ = 0;
        corrLR_ = 0.0;
        corrLL_ = 0.0;
        corrRR_ = 0.0;
        subMidPow_ = 0.0;
        subSidePow_ = 0.0;
        boomPeakHits_ = 0;

        framesCaptured_ = 0;
        resultReady_.store(false, std::memory_order_release);
        active_ = true;
    }

    bool isActive() const noexcept { return active_; }

    float progress() const noexcept {
        if (!active_) return 0.0f;
        return clampf(static_cast<float>(framesCaptured_) / static_cast<float>(std::max(1, targetFrames_)), 0.0f, 1.0f);
    }

    inline void feedTimeSample(float l, float r, int numCh) noexcept {
        if (!active_) return;
        const float mono = (numCh >= 2) ? 0.5f * (l + r) : l;
        peakAbs_ = std::max(peakAbs_, std::abs(mono));
        rmsSumSq_ += static_cast<double>(mono) * mono;
        ++rmsSamples_;

        if (numCh >= 2) {
            corrLR_ += static_cast<double>(l) * r;
            corrLL_ += static_cast<double>(l) * l;
            corrRR_ += static_cast<double>(r) * r;
        }
    }

    void feedStftFrame(const std::complex<float>* zL,
                       const std::complex<float>* zR,
                       int numCh,
                       const float* magMono,
                       float flatFull) noexcept {
        if (!active_) return;

        // Ignore pure digital silence while waiting for playback
        float frameMax = 0.0f;
        for (int k = 0; k < numBins_; ++k)
            frameMax = std::max(frameMax, magMono[k]);
        if (frameMax < 1.0e-5f)
            return;

        // 1. Per-bin log-mag mean/variance (for stationary whine detection) & dynamic range
        for (int k = 0; k < numBins_; ++k) {
            const float m = magMono[k];
            const float lm = std::log(m + kEps);
            logCur_[static_cast<size_t>(k)] = lm;
            logSum_[static_cast<size_t>(k)] += static_cast<double>(lm);
            logSqSum_[static_cast<size_t>(k)] += static_cast<double>(lm) * lm;
            magMin_[static_cast<size_t>(k)] = std::min(magMin_[static_cast<size_t>(k)], m);
            magMedAcc_[static_cast<size_t>(k)] += static_cast<double>(m);
        }

        if (static_cast<int>(flatHistory_.size()) < targetFrames_ + 8)
            flatHistory_.push_back(flatFull);

        // 2. Shimmer zone scan (3500..14000 Hz, 300 Hz windows stepped by 100 Hz, k=9 median, thr=6 dB)
        medianFilter1D(logCur_.data(), logMed_.data(), numBins_, 9);
        const float nyq = freqs_.empty() ? 22050.0f : freqs_.back();
        const float df = nyq / static_cast<float>(std::max(1, numBins_ - 1));
        const float scanHi = std::min(14000.0f, nyq - 100.0f);

        for (int z = 0; z < kMaxScanZones; ++z) {
            const float c = 3650.0f + 100.0f * static_cast<float>(z);
            if (c + 150.0f > scanHi) break;
            const int k0 = std::max(1, static_cast<int>(std::ceil((c - 150.0f) / df)));
            const int k1 = std::min(numBins_ - 1, static_cast<int>(std::floor((c + 150.0f) / df)));
            if (k1 - k0 + 1 < 4) continue;

            bool anyHit = false;
            float maxRes = 0.0f;
            for (int k = k0; k <= k1; ++k) {
                const float rDb = (logCur_[static_cast<size_t>(k)] - logMed_[static_cast<size_t>(k)]) * k20OverLn10;
                if (rDb > 6.0f) {
                    anyHit = true;
                    maxRes = std::max(maxRes, rDb);
                }
            }
            if (anyHit) {
                zoneHits_[static_cast<size_t>(z)]++;
                zonePeakSum_[static_cast<size_t>(z)] += maxRes;
                zonePeakCnt_[static_cast<size_t>(z)]++;
            }
        }

        // 3. 5-band perceptual tonal balance energies
        constexpr float kBands[5][2] = {
            {40.0f, 250.0f}, {250.0f, 800.0f}, {800.0f, 2500.0f}, {2500.0f, 8000.0f}, {8000.0f, 20000.0f}
        };
        for (int b = 0; b < 5; ++b) {
            const int k0 = std::max(1, static_cast<int>(std::ceil(kBands[b][0] / df)));
            const int k1 = std::min(numBins_ - 1, static_cast<int>(std::floor(std::min(kBands[b][1], nyq - 50.0f) / df)));
            if (k1 >= k0) {
                double e = 0.0;
                for (int k = k0; k <= k1; ++k) e += static_cast<double>(magMono[k]) * magMono[k];
                bandPowSum_[static_cast<size_t>(b)] += e / static_cast<double>(k1 - k0 + 1);
            }
        }

        // 4. Sub-bass M/S ratio (20-120 Hz) & low-end boom peakiness (40-160 Hz)
        if (numCh >= 2) {
            const int s0 = std::max(1, static_cast<int>(std::ceil(20.0f / df)));
            const int s1 = std::min(numBins_ - 1, static_cast<int>(std::floor(120.0f / df)));
            for (int k = s0; k <= s1; ++k) {
                const auto mid = 0.5f * (zL[k] + zR[k]);
                const auto side = 0.5f * (zL[k] - zR[k]);
                subMidPow_ += static_cast<double>(std::norm(mid));
                subSidePow_ += static_cast<double>(std::norm(side));
            }
        }
        {
            const int b0 = std::max(1, static_cast<int>(std::ceil(40.0f / df)));
            const int b1 = std::min(numBins_ - 1, static_cast<int>(std::floor(160.0f / df)));
            if (b1 > b0 + 2) {
                float bMax = 0.0f;
                std::array<float, 32> bVals{};
                int bCnt = 0;
                for (int k = b0; k <= b1 && bCnt < 32; ++k) {
                    bVals[static_cast<size_t>(bCnt++)] = magMono[k];
                    bMax = std::max(bMax, magMono[k]);
                }
                const float bMed = smallMedian<32>(bVals.data(), bCnt);
                if (bMax / (bMed + kEps) > 4.5f)
                    ++boomPeakHits_;
            }
        }

        ++framesCaptured_;
        if (framesCaptured_ >= targetFrames_) {
            finalizeAnalysis();
            active_ = false;
            resultReady_.store(true, std::memory_order_release);
        }
    }

    bool consumeResult(AutoLearnResult& out) noexcept {
        if (!resultReady_.exchange(false, std::memory_order_acq_rel))
            return false;
        out = result_;
        return true;
    }

private:
    void finalizeAnalysis() noexcept {
        AutoLearnResult r{};
        r.valid = true;
        const float nyq = freqs_.empty() ? 22050.0f : freqs_.back();
        const float df = nyq / static_cast<float>(std::max(1, numBins_ - 1));
        const float invF = 1.0f / static_cast<float>(std::max(1, framesCaptured_));

        // 1. Shimmer band detection (exact logic of analyzer.py::_detect_shimmer_band)
        float maxDens = 0.0f;
        int bestZone = -1;
        std::array<float, kMaxScanZones> dens{};
        for (int z = 0; z < kMaxScanZones; ++z) {
            dens[static_cast<size_t>(z)] = static_cast<float>(zoneHits_[static_cast<size_t>(z)]) * invF;
            if (dens[static_cast<size_t>(z)] > maxDens) {
                maxDens = dens[static_cast<size_t>(z)];
                bestZone = z;
            }
        }

        float bandStrengthDb = 0.0f;
        if (maxDens > 0.02f && bestZone >= 0) {
            const float knee = std::max(0.05f, 0.5f * maxDens);
            int bestS = bestZone, bestE = bestZone, bestLen = 0;
            int curS = -1;
            for (int z = 0; z < kMaxScanZones; ++z) {
                if (dens[static_cast<size_t>(z)] >= knee) {
                    if (curS < 0) curS = z;
                } else if (curS >= 0) {
                    if (z - curS > bestLen) { bestLen = z - curS; bestS = curS; bestE = z - 1; }
                    curS = -1;
                }
            }
            if (curS >= 0 && kMaxScanZones - curS > bestLen) { bestS = curS; bestE = kMaxScanZones - 1; }

            const float cLo = 3650.0f + 100.0f * static_cast<float>(bestS);
            const float cHi = 3650.0f + 100.0f * static_cast<float>(bestE);
            r.startHz = std::max(500.0f, cLo - 350.0f);
            r.endHz = std::min(nyq - 50.0f, cHi + 350.0f);
            if (r.endHz - r.startHz < 600.0f)
                r.endHz = std::min(nyq - 50.0f, r.startHz + 900.0f);
            r.edgeHz = std::max(100.0f, 0.05f * (r.endHz - r.startHz));

            float pkSum = 0.0f;
            int pkCnt = 0;
            for (int z = bestS; z <= bestE; ++z) {
                pkSum += zonePeakSum_[static_cast<size_t>(z)];
                pkCnt += zonePeakCnt_[static_cast<size_t>(z)];
            }
            bandStrengthDb = (pkCnt > 0) ? (pkSum / static_cast<float>(pkCnt)) : 0.0f;
        }

        if (bandStrengthDb >= 9.0f) { r.thrDb = 6.5f; r.slope = 0.8f; }
        else { r.thrDb = 8.0f; r.slope = 0.6f; }

        // 2. Flatness p25 / p75
        float flatP25 = 0.25f, flatP75 = 0.70f;
        if (!flatHistory_.empty()) {
            std::sort(flatHistory_.begin(), flatHistory_.end());
            const size_t n = flatHistory_.size();
            flatP25 = flatHistory_[n / 4];
            flatP75 = flatHistory_[(3 * n) / 4];
        }
        r.flatStart = clampf(flatP25, 0.05f, 0.60f);
        r.flatEnd = clampf(std::max(flatP75, r.flatStart + 0.10f), 0.20f, 0.95f);

        // 3. Dynamic range -> Smart Denoise
        const int dn0 = std::max(1, static_cast<int>(std::ceil(120.0f / df)));
        const int dn1 = std::min(numBins_ - 1, static_cast<int>(std::floor(std::min(16000.0f, nyq - 100.0f) / df)));
        if (dn1 > dn0) {
            double floorAcc = 0.0, meanAcc = 0.0;
            for (int k = dn0; k <= dn1; ++k) {
                floorAcc += static_cast<double>(magMin_[static_cast<size_t>(k)]);
                meanAcc += magMedAcc_[static_cast<size_t>(k)] * invF;
            }
            const float floorDb = linToDb(static_cast<float>(floorAcc / (dn1 - dn0 + 1)));
            const float meanDb = linToDb(static_cast<float>(meanAcc / (dn1 - dn0 + 1)));
            const float dynRangeDb = meanDb - floorDb;
            r.denoise = (dynRangeDb < 25.0f) ? 0.25f : 0.0f;
        }

        // 4. Stationary whine detection (200..12000 Hz)
        const int w0 = std::max(1, static_cast<int>(std::ceil(200.0f / df)));
        const int w1 = std::min(numBins_ - 1, static_cast<int>(std::floor(std::min(12000.0f, nyq - 100.0f) / df)));
        const int wLen = w1 - w0 + 1;
        if (wLen >= 16) {
            for (int i = 0; i < wLen; ++i) {
                const int k = w0 + i;
                const double mu = logSum_[static_cast<size_t>(k)] * invF;
                const double var = std::max(0.0, logSqSum_[static_cast<size_t>(k)] * invF - mu * mu);
                wMeanLog_[static_cast<size_t>(i)] = static_cast<float>(mu);
                wStdLog_[static_cast<size_t>(i)] = static_cast<float>(std::sqrt(var));
                wStdCopy_[static_cast<size_t>(i)] = wStdLog_[static_cast<size_t>(i)];
            }
            uniformFilter1D(wMeanLog_.data(), wSmLog_.data(), wLen, 31);
            std::nth_element(wStdCopy_.begin(), wStdCopy_.begin() + wLen / 2, wStdCopy_.begin() + wLen);
            const float medStd = wStdCopy_[static_cast<size_t>(wLen / 2)] + kEps;

            int whines = 0;
            for (int i = 1; i < wLen - 1; ++i) {
                const float promDb = (wMeanLog_[static_cast<size_t>(i)] - wSmLog_[static_cast<size_t>(i)]) * k20OverLn10;
                const float stab = 1.0f / (1.0f + wStdLog_[static_cast<size_t>(i)] / medStd);
                const float score = promDb * stab;
                if (score > 3.0f) ++whines;
            }
            r.numDetectedWhines = whines;
            r.deres = (whines > 0) ? 0.40f : 0.0f;
        }

        // 5. Swish & Decorrelate for tonal AI content
        r.swishStartHz = std::max(2000.0f, r.startHz - 500.0f);
        r.swishEndHz = std::min(nyq - 100.0f, r.endHz + 500.0f);
        if (flatP75 < 0.12f) {
            r.swishRepair = 0.35f;
            r.hfDecorrelate = 0.20f;
        }

        // 6. 5-band Tonal Balance diagnosis
        std::array<float, 5> bDb{};
        for (int b = 0; b < 5; ++b)
            bDb[static_cast<size_t>(b)] = powToDb(static_cast<float>(bandPowSum_[static_cast<size_t>(b)] * invF));
        const float midRef = 0.5f * (bDb[0] + bDb[3]);
        const float lowMidDev = bDb[1] - midRef;
        const float airDev = bDb[4] - (bDb[3] - 4.0f);
        if (lowMidDev > 3.5f) {
            r.tonalBalance = 0.5f;
            r.tbLowMidDb = -clampf(lowMidDev * 0.35f, 0.5f, 2.0f);
        }
        if (airDev < -3.5f) {
            r.tonalBalance = 0.5f;
            r.tbAirDb = clampf(std::abs(airDev) * 0.35f, 0.5f, 2.0f);
        }

        // 7. Crest Factor -> Transient Punch
        const float rms = static_cast<float>(std::sqrt(rmsSumSq_ / static_cast<double>(std::max<uint64_t>(1, rmsSamples_)) + kEps));
        r.crestFactorDb = 20.0f * std::log10((peakAbs_ + kEps) / (rms + kEps));
        if (r.crestFactorDb < 9.0f) {
            r.transientPunch = 0.35f;
            r.punchAttackBoostDb = 2.0f;
            r.punchLow = 0.6f;
            r.punchHigh = 0.5f;
        }

        // 8. Stereo Correlation & Sub-Bass Side Leakage
        const float corr = static_cast<float>(corrLR_ / (std::sqrt(corrLL_ * corrRR_) + kEps));
        const float subRatio = static_cast<float>(std::sqrt((subSidePow_ + kEps) / (subMidPow_ + kEps)));
        r.phaseCorrelation = clampf(corr, -1.0f, 1.0f);
        r.subSideRatio = subRatio;

        r.bassMono = (subRatio > 0.22f);
        r.bassMonoHz = 120.0f;
        r.bassTighten = (static_cast<float>(boomPeakHits_) * invF > 0.35f) ? 0.25f : 0.0f;

        if (corr < 0.35f) {
            r.stereoSafeMono = true;
            r.stereoWidth = 1.0f;
        } else if (corr > 0.90f && subRatio < 0.10f) {
            r.stereoSafeMono = false;
            r.stereoWidth = 1.15f;
        } else {
            r.stereoSafeMono = false;
            r.stereoWidth = 1.0f;
        }

        result_ = r;
    }

    int numBins_ = 0;
    double sr_ = 48000.0;
    int hop_ = 512;
    int targetFrames_ = 250;
    int framesCaptured_ = 0;
    bool active_ = false;

    std::vector<float> freqs_;
    std::vector<double> logSum_, logSqSum_, magMedAcc_;
    std::vector<float> magMin_, logCur_, logMed_, flatHistory_;
    std::vector<float> wMeanLog_, wSmLog_, wStdLog_, wStdCopy_;

    std::array<int, kMaxScanZones> zoneHits_{};
    std::array<float, kMaxScanZones> zonePeakSum_{};
    std::array<int, kMaxScanZones> zonePeakCnt_{};
    std::array<double, 5> bandPowSum_{};

    float peakAbs_ = 0.0f;
    double rmsSumSq_ = 0.0;
    uint64_t rmsSamples_ = 0;
    double corrLR_ = 0.0, corrLL_ = 0.0, corrRR_ = 0.0;
    double subMidPow_ = 0.0, subSidePow_ = 0.0;
    int boomPeakHits_ = 0;

    AutoLearnResult result_{};
    std::atomic<bool> resultReady_{false};
};

} // namespace deshimmer::dsp
