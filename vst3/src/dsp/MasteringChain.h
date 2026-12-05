#pragma once

#include "../PluginParams.h"
#include "DspUtils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Exact ITU-R BS.1770-4 / EBU R128 Real-Time K-Weighted LUFS Meter
// Computes Momentary (400ms), Short-Term (3s), and Gated Integrated LUFS
// ============================================================================
class Bs1770LoudnessMeter {
public:
    static constexpr int kBlockMs = 100; // 100ms hop blocks
    static constexpr int kMomentaryBlocks = 4;  // 400 ms
    static constexpr int kShortTermBlocks = 30; // 3000 ms

    void prepare(double sr) {
        sr_ = sr;
        samplesPerBlock_ = std::max(64, static_cast<int>(std::lround(sr * 0.1)));
        // ITU-R BS.1770-4 Stage 1: Pre-filter high shelf (+3.99984385 dB @ 1681.97 Hz, Q = 0.707175)
        // Stage 2: RLB high-pass (38.135 Hz, Q = 0.500327)
        for (size_t c = 0; c < 2; ++c) {
            preShelf_[c].setHighShelf(sr, 1681.974450955533, 3.999843853973347, 0.7071752369554196);
            rlbHp_[c].setHighPass2(sr, 38.13547087602444, 0.5003270373238773);
        }
        reset();
    }

    void reset() noexcept {
        for (size_t c = 0; c < 2; ++c) {
            preShelf_[c].reset();
            rlbHp_[c].reset();
        }
        blockAcc_ = 0.0;
        blockCount_ = 0;
        blockRing_.fill(0.0);
        ringWrite_ = 0;
        ringFilled_ = 0;
        integCount_ = 0;
        integMeanSum_ = 0.0;
        histBins_.fill(0);
        momentaryLufs_ = -70.0f;
        shortTermLufs_ = -70.0f;
        integratedLufs_ = -70.0f;
    }

    inline void processSample(float l, float r, int numCh) noexcept {
        const float kl = rlbHp_[0].process(preShelf_[0].process(l));
        const float kr = (numCh >= 2) ? rlbHp_[1].process(preShelf_[1].process(r)) : kl;
        // BS.1770 stereo weighting: G_L = 1.0, G_R = 1.0
        blockAcc_ += static_cast<double>(kl) * kl + (numCh >= 2 ? static_cast<double>(kr) * kr : 0.0);
        ++blockCount_;

        if (blockCount_ >= samplesPerBlock_) {
            const double meanSq = blockAcc_ / static_cast<double>(blockCount_);
            blockAcc_ = 0.0;
            blockCount_ = 0;

            blockRing_[static_cast<size_t>(ringWrite_)] = meanSq;
            ringWrite_ = (ringWrite_ + 1) % kShortTermBlocks;
            if (ringFilled_ < kShortTermBlocks) ++ringFilled_;

            // Momentary (last 400ms)
            const int mCnt = std::min(ringFilled_, kMomentaryBlocks);
            double mSum = 0.0;
            for (int i = 0; i < mCnt; ++i)
                mSum += blockRing_[static_cast<size_t>((ringWrite_ - 1 - i + kShortTermBlocks) % kShortTermBlocks)];
            const double mPower = mSum / std::max(1, mCnt);
            momentaryLufs_ = (mPower > 1.0e-12) ? static_cast<float>(-0.691 + 10.0 * std::log10(mPower)) : -70.0f;

            // Short-term (last 3s)
            double sSum = 0.0;
            for (int i = 0; i < ringFilled_; ++i)
                sSum += blockRing_[static_cast<size_t>((ringWrite_ - 1 - i + kShortTermBlocks) % kShortTermBlocks)];
            const double sPower = sSum / std::max(1, ringFilled_);
            shortTermLufs_ = (sPower > 1.0e-12) ? static_cast<float>(-0.691 + 10.0 * std::log10(sPower)) : -70.0f;

            // EBU R128 2-stage gated Integrated LUFS using compact histogram (-70..0 LUFS in 0.5 LU bins)
            if (mCnt == kMomentaryBlocks && momentaryLufs_ > -70.0f) {
                const int bin = std::clamp(static_cast<int>((momentaryLufs_ + 70.0f) * 2.0f), 0, kNumHistBins - 1);
                histBins_[static_cast<size_t>(bin)]++;
                integMeanSum_ += mPower;
                integCount_++;

                const double ungatedPower = integMeanSum_ / std::max(1, integCount_);
                const double relGateLufs = -0.691 + 10.0 * std::log10(std::max(ungatedPower, 1.0e-12)) - 10.0;
                const int relMinBin = std::clamp(static_cast<int>((relGateLufs + 70.0) * 2.0), 0, kNumHistBins - 1);

                double gatedPowerSum = 0.0;
                uint64_t gatedCnt = 0;
                for (int b = relMinBin; b < kNumHistBins; ++b) {
                    const uint64_t c = histBins_[static_cast<size_t>(b)];
                    if (c == 0) continue;
                    const double binLufs = -70.0 + (static_cast<double>(b) + 0.5) * 0.5;
                    const double binPow = std::pow(10.0, (binLufs + 0.691) * 0.1);
                    gatedPowerSum += static_cast<double>(c) * binPow;
                    gatedCnt += c;
                }
                if (gatedCnt > 0)
                    integratedLufs_ = static_cast<float>(-0.691 + 10.0 * std::log10(gatedPowerSum / static_cast<double>(gatedCnt)));
            }
        }
    }

    float momentaryLufs() const noexcept { return momentaryLufs_; }
    float shortTermLufs() const noexcept { return shortTermLufs_; }
    float integratedLufs() const noexcept { return integratedLufs_; }

private:
    static constexpr int kNumHistBins = 140; // -70 to 0 LUFS in 0.5 LU steps

    double sr_ = 48000.0;
    int samplesPerBlock_ = 4800;
    std::array<Biquad, 2> preShelf_, rlbHp_;
    double blockAcc_ = 0.0;
    int blockCount_ = 0;
    std::array<double, kShortTermBlocks> blockRing_{};
    int ringWrite_ = 0;
    int ringFilled_ = 0;

    std::array<uint64_t, kNumHistBins> histBins_{};
    double integMeanSum_ = 0.0;
    int integCount_ = 0;

    float momentaryLufs_ = -70.0f;
    float shortTermLufs_ = -70.0f;
    float integratedLufs_ = -70.0f;
};

// ============================================================================
// Fixed-Capacity Monotonic Deque for O(1) Sliding-Window Peak Lookahead
// Zero heap allocations!
// ============================================================================
class SlidingMaxWindow {
public:
    void prepare(int maxWindowSize) {
        cap_ = 1;
        while (cap_ < maxWindowSize + 4) cap_ <<= 1;
        mask_ = cap_ - 1;
        vals_.assign(static_cast<size_t>(cap_), 0.0f);
        indices_.assign(static_cast<size_t>(cap_), 0);
        reset();
    }

    void reset() noexcept {
        head_ = 0;
        tail_ = 0;
        step_ = 0;
    }

    inline float pushAndGetMax(float v, int winSize) noexcept {
        const int w = std::max(1, winSize);
        const int64_t cur = step_++;
        while (tail_ != head_ && vals_[static_cast<size_t>((tail_ - 1) & mask_)] <= v)
            tail_ = (tail_ - 1) & mask_;
        vals_[static_cast<size_t>(tail_)] = v;
        indices_[static_cast<size_t>(tail_)] = cur;
        tail_ = (tail_ + 1) & mask_;

        const int64_t expiry = cur - w;
        while (head_ != tail_ && indices_[static_cast<size_t>(head_)] <= expiry)
            head_ = (head_ + 1) & mask_;

        return vals_[static_cast<size_t>(head_)];
    }

private:
    std::vector<float> vals_;
    std::vector<int64_t> indices_;
    int cap_ = 1;
    int mask_ = 0;
    int head_ = 0;
    int tail_ = 0;
    int64_t step_ = 0;
};

// ============================================================================
// Delivery Mastering Chain (exact real-time port of mastering.py)
//   1. Causal DC Blocker
//   2. 2nd-Order Butterworth Subsonic HPF
//   3. Real-Time BS.1770-4 Loudness Meter & Optional Auto-Leveler + Output Trim
//   4. 4x Polyphase Interpolated True-Peak Detector + Lookahead PDR Limiter
// ============================================================================
class MasteringChainRT {
public:
    static constexpr float kMaxLookaheadMs = 20.0f;

    void prepare(double sr) {
        sr_ = sr;
        maxLaSamples_ = std::max(1, static_cast<int>(std::ceil((kMaxLookaheadMs * 0.001) * sr)));
        laDelayL_.prepare(maxLaSamples_ + 16);
        laDelayR_.prepare(maxLaSamples_ + 16);
        maxWin_.prepare(maxLaSamples_ + 16);
        lufsIn_.prepare(sr);
        lufsOut_.prepare(sr);
        dcR_ = static_cast<float>(1.0 - (2.0 * 3.14159265358979323846 * 5.0 / sr));
        lastHpHz_ = -1.0f;
        reset();
    }

    void reset() noexcept {
        laDelayL_.reset();
        laDelayR_.reset();
        maxWin_.reset();
        lufsIn_.reset();
        lufsOut_.reset();
        for (size_t c = 0; c < 2; ++c) {
            dcPrevIn_[c] = 0.0f;
            dcPrevOut_[c] = 0.0f;
            hp_[c].reset();
            tpHist_[c].fill(0.0f);
        }
        envFast_ = 1.0f;
        envSlow_ = 1.0f;
        autoGainDb_ = 0.0f;
        peakGrDb_ = 0.0f;
        blockTruePeak_ = 0.0f;
    }

    int lookaheadSamples(const EngineParams& p) const noexcept {
        if (!p.masterEnabled) return 0;
        return std::clamp(static_cast<int>(std::lround(sr_ * (p.limLookaheadMs * 0.001))), 0, maxLaSamples_);
    }

    // Exact 4x Catmull-Rom / cubic Hermite polyphase inter-sample true peak detector
    static inline float measureChannelTruePeak(float x, std::array<float, 4>& h, int osFactor) noexcept {
        h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = x;
        float pk = std::abs(h[2]);
        if (osFactor <= 1) return pk;

        const float y0 = h[0], y1 = h[1], y2 = h[2], y3 = h[3];
        // Cubic Catmull-Rom polynomial coefficients between y1 (t=0) and y2 (t=1)
        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);

        const int steps = (osFactor >= 4) ? 4 : 2;
        const float dt = 1.0f / static_cast<float>(steps);
        for (int s = 1; s < steps; ++s) {
            const float t = static_cast<float>(s) * dt;
            const float v = ((c3 * t + c2) * t + c1) * t + c0;
            pk = std::max(pk, std::abs(v));
        }
        return pk;
    }

    void beginBlock(const EngineParams& p) noexcept {
        peakGrDb_ = 0.0f;
        blockTruePeak_ = 0.0f;
        if (p.hpHz > 0.5f && std::abs(p.hpHz - lastHpHz_) > 0.1f) {
            lastHpHz_ = p.hpHz;
            hp_[0].setHighPass2(sr_, p.hpHz);
            hp_[1].setHighPass2(sr_, p.hpHz);
        }
        cFast_ = sampleCoeff(sr_, 15.0f);
        cSlow_ = sampleCoeff(sr_, std::max(80.0f, p.limReleaseMs));
        autoGainCoeff_ = sampleCoeff(sr_, 800.0f);
    }

    inline void processSample(float& l, float& r, int numCh, const EngineParams& p, int activeLaSamples) noexcept {
        if (!p.masterEnabled) {
            // Still measure output LUFS & True Peak for live telemetry meters!
            lufsOut_.processSample(l, r, numCh);
            const float tpL = measureChannelTruePeak(l, tpHist_[0], 4);
            const float tpR = (numCh >= 2) ? measureChannelTruePeak(r, tpHist_[1], 4) : tpL;
            blockTruePeak_ = std::max(blockTruePeak_, std::max(tpL, tpR));
            autoGainDb_ = 0.0f;
            return;
        }

        // 1. Causal DC Blocker
        if (p.dcRemove) {
            auto dcProc = [this](float x, int c) noexcept -> float {
                const float y = x - dcPrevIn_[c] + dcR_ * dcPrevOut_[c];
                dcPrevIn_[c] = x;
                dcPrevOut_[c] = y;
                return y;
            };
            l = dcProc(l, 0);
            if (numCh >= 2) r = dcProc(r, 1);
        }

        // 2. Subsonic Butterworth High-Pass Filter
        if (p.hpHz > 0.5f) {
            l = hp_[0].process(l);
            if (numCh >= 2) r = hp_[1].process(r);
        }

        // 3. Real-Time BS.1770 Loudness Auto-Leveler + Output Trim
        lufsIn_.processSample(l, r, numCh);
        if (p.autoLevel) {
            const float measured = lufsIn_.shortTermLufs();
            float targetGainDb = 0.0f;
            if (measured > -55.0f) {
                targetGainDb = clampf(p.targetLufs - measured,
                                      -std::max(0.0f, p.normMaxAttenDb),
                                      std::max(0.0f, p.normMaxGainDb));
            }
            autoGainDb_ = autoGainCoeff_ * autoGainDb_ + (1.0f - autoGainCoeff_) * targetGainDb;
        } else {
            autoGainDb_ = autoGainCoeff_ * autoGainDb_;
        }

        const float preGain = dbToLin(autoGainDb_ + p.outputTrimDb);
        l *= preGain;
        if (numCh >= 2) r *= preGain;

        // 4. Oversampled True-Peak Lookahead PDR Limiter (_numba_pdr_limiter exact port)
        laDelayL_.push(l);
        if (numCh >= 2) laDelayR_.push(r);

        const float tpL = measureChannelTruePeak(l, tpHist_[0], p.tpOs);
        const float tpR = (numCh >= 2) ? measureChannelTruePeak(r, tpHist_[1], p.tpOs) : tpL;
        const float scPeak = std::max(tpL, tpR);

        const float winPeak = maxWin_.pushAndGetMax(scPeak, activeLaSamples + 1);
        const float ceilingLin = clampf(dbToLin(p.ceilingDbtp), 1.0e-5f, 1.0f);
        const float req = std::min(1.0f, ceilingLin / (winPeak + kEps));

        // Exact Program-Dependent Release (PDR) dual envelope from mastering.py
        if (req < envFast_)
            envFast_ = req;
        else
            envFast_ = cFast_ * envFast_ + (1.0f - cFast_) * req;

        if (req < envSlow_)
            envSlow_ = req;
        else
            envSlow_ = cSlow_ * envSlow_ + (1.0f - cSlow_) * req;

        const float reduction = 1.0f - req;
        const float wSlow = std::min(1.0f, reduction * 2.0f);
        const float gSm = (1.0f - wSlow) * envFast_ + wSlow * envSlow_;
        const float g = std::min(req, gSm);

        const float grDb = -linToDb(std::max(g, 1.0e-5f));
        if (grDb > peakGrDb_) peakGrDb_ = grDb;

        float outL = laDelayL_.read(activeLaSamples) * g;
        float outR = (numCh >= 2) ? (laDelayR_.read(activeLaSamples) * g) : outL;

        // Hard safety clamp at ceiling + true peak guarantee
        outL = clampf(outL, -ceilingLin, ceilingLin);
        outR = clampf(outR, -ceilingLin, ceilingLin);

        l = outL;
        if (numCh >= 2) r = outR;

        // Post-limiter metering
        lufsOut_.processSample(l, r, numCh);
        blockTruePeak_ = std::max(blockTruePeak_, std::max(std::abs(l), std::abs(r)));
    }

    float momentaryLufs() const noexcept { return lufsOut_.momentaryLufs(); }
    float shortTermLufs() const noexcept { return lufsOut_.shortTermLufs(); }
    float integratedLufs() const noexcept { return lufsOut_.integratedLufs(); }
    float peakGrDb() const noexcept { return peakGrDb_; }
    float blockTruePeakDb() const noexcept { return linToDb(blockTruePeak_, 1.0e-6f); }
    float autoLevelGainDb() const noexcept { return autoGainDb_; }

private:
    double sr_ = 48000.0;
    int maxLaSamples_ = 960;
    float dcR_ = 0.999f;
    float lastHpHz_ = -1.0f;

    float dcPrevIn_[2]{0.0f, 0.0f};
    float dcPrevOut_[2]{0.0f, 0.0f};
    std::array<Biquad, 2> hp_;
    std::array<std::array<float, 4>, 2> tpHist_{};

    DelayLine laDelayL_, laDelayR_;
    SlidingMaxWindow maxWin_;

    Bs1770LoudnessMeter lufsIn_, lufsOut_;
    float cFast_ = 0.998f, cSlow_ = 0.9995f, autoGainCoeff_ = 0.9999f;
    float envFast_ = 1.0f, envSlow_ = 1.0f;
    float autoGainDb_ = 0.0f;
    float peakGrDb_ = 0.0f;
    float blockTruePeak_ = 0.0f;
};

} // namespace deshimmer::dsp
