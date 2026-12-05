#pragma once

#include "DspUtils.h"
#include <array>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Real-Time Causal 2D-Median Harmonic-Percussive Separation (HPSS)
// Exact causal adaptation of deshimmer/core/hpss.py:
//   - Causal sliding temporal median across last `timeFrames` log-magnitude frames -> H
//   - Instantaneous frequency median across `freqBins` bins -> P
//   - Wiener soft mask: Mh = H_lin^2 / (H_lin^2 + P_lin^2 + eps)
//   - Zero audio latency, zero heap allocations in processFrame()
// ============================================================================
class CausalHpss {
public:
    static constexpr int kMaxTimeFrames = 31;

    void prepare(int numBins) {
        numBins_ = numBins;
        ring_.assign(static_cast<size_t>(kMaxTimeFrames * numBins), -27.6f);
        logCur_.assign(static_cast<size_t>(numBins), -27.6f);
        hLog_.assign(static_cast<size_t>(numBins), -27.6f);
        pLog_.assign(static_cast<size_t>(numBins), -27.6f);
        mh_.assign(static_cast<size_t>(numBins), 1.0f);
        reset();
    }

    void reset() noexcept {
        std::fill(ring_.begin(), ring_.end(), -27.6f);
        std::fill(mh_.begin(), mh_.end(), 1.0f);
        writeFrame_ = 0;
        framesFilled_ = 0;
    }

    // Push current frame's Mag_mono and compute harmonic soft mask Mh[0..numBins-1]
    void update(const float* magMono, bool needed, int timeFrames, int freqBins) noexcept {
        // Always record log-mag so enabling HPSS mid-stream has instant warm history
        float* dst = ring_.data() + static_cast<size_t>(writeFrame_ * numBins_);
        for (int k = 0; k < numBins_; ++k) {
            const float lm = std::log(magMono[k] + kEps);
            dst[k] = lm;
            logCur_[static_cast<size_t>(k)] = lm;
        }
        writeFrame_ = (writeFrame_ + 1) % kMaxTimeFrames;
        if (framesFilled_ < kMaxTimeFrames)
            ++framesFilled_;

        if (!needed) {
            std::fill(mh_.begin(), mh_.end(), 1.0f);
            return;
        }

        const int tf = std::clamp(timeFrames, 3, std::min(kMaxTimeFrames, std::max(3, framesFilled_)));
        const int ff = std::clamp(freqBins, 3, 61);

        // 1. Horizontal (temporal) median across the last `tf` frames
        std::array<float, kMaxTimeFrames> tBuf;
        for (int k = 0; k < numBins_; ++k) {
            for (int t = 0; t < tf; ++t) {
                const int frameIdx = (writeFrame_ - 1 - t + kMaxTimeFrames) % kMaxTimeFrames;
                tBuf[static_cast<size_t>(t)] = ring_[static_cast<size_t>(frameIdx * numBins_ + k)];
            }
            hLog_[static_cast<size_t>(k)] = smallMedian<kMaxTimeFrames>(tBuf.data(), tf);
        }

        // 2. Vertical (frequency) median across current frame
        medianFilter1D(logCur_.data(), pLog_.data(), numBins_, ff);

        // 3. Wiener harmonic mask
        for (int k = 0; k < numBins_; ++k) {
            const float hLin = std::exp(hLog_[static_cast<size_t>(k)]);
            const float pLin = std::exp(pLog_[static_cast<size_t>(k)]);
            const float h2 = hLin * hLin;
            const float p2 = pLin * pLin;
            mh_[static_cast<size_t>(k)] = h2 / (h2 + p2 + kEps);
        }
    }

    // Exact port of hpss.py::_hpss_depth_scale for a single bin
    inline float depthScale(int bin, bool hpssEnabled, bool harmonicOnly, float protectPercussive) const noexcept {
        if (!hpssEnabled)
            return 1.0f;
        const float mh = mh_[static_cast<size_t>(bin)];
        float scale = harmonicOnly ? mh : 1.0f;
        const float prot = clampf(protectPercussive, 0.0f, 1.0f);
        if (prot > 0.0f) {
            const float mp = 1.0f - mh;
            scale *= (1.0f - prot * mp);
        }
        return clampf(scale, 0.0f, 1.0f);
    }

    inline float harmonicMask(int bin) const noexcept {
        return mh_[static_cast<size_t>(bin)];
    }

    const float* harmonicMaskData() const noexcept { return mh_.data(); }

private:
    int numBins_ = 0;
    int writeFrame_ = 0;
    int framesFilled_ = 0;
    std::vector<float> ring_;
    std::vector<float> logCur_;
    std::vector<float> hLog_;
    std::vector<float> pLog_;
    std::vector<float> mh_;
};

} // namespace deshimmer::dsp
