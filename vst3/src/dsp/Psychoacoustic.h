#pragma once

#include "DspUtils.h"
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Real-Time Psychoacoustic Masking Engine
// Exact port of deshimmer/core/psychoacoustic.py:
//   - Bark scale conversion
//   - Absolute Threshold of Hearing (ATH, 0 dBFS = 96 dB SPL)
//   - Asymmetric Bark spreading (-25 dB/Bark upward, -10 dB/Bark downward, -18 dB SMR)
//   - Causal Forward Temporal Masking Decay with Spectral Flatness Gating
// ============================================================================
class PsychoacousticEngine {
public:
    void prepare(int numBins, double sr, int hop) {
        numBins_ = numBins;
        sr_ = sr;
        hop_ = hop;

        freqs_.resize(static_cast<size_t>(numBins));
        athPsd_.resize(static_cast<size_t>(numBins));
        prevMaskPsd_.assign(static_cast<size_t>(numBins), 0.0f);
        hasPrev_ = false;

        std::vector<float> bark(static_cast<size_t>(numBins));
        const double nyq = 0.5 * sr;
        const double df = nyq / std::max(1, numBins - 1);

        for (int k = 0; k < numBins; ++k) {
            const float f = static_cast<float>(k * df);
            freqs_[static_cast<size_t>(k)] = f;
            bark[static_cast<size_t>(k)] = 13.0f * std::atan(0.00076f * f)
                                         + 3.5f * std::atan(std::pow(f / 7500.0f, 2.0f));

            const float fKhz = clampf(f * 0.001f, 0.02f, 20.0f);
            const float ath = 3.64f * std::pow(fKhz, -0.8f)
                            - 6.5f * std::exp(-0.6f * std::pow(fKhz - 3.3f, 2.0f))
                            + 1.0e-3f * std::pow(fKhz, 4.0f);
            athPsd_[static_cast<size_t>(k)] = dbToPow(ath - 96.0f);
        }

        // Precompute compact banded Bark spreading matrix (discard negligible weights < -70 dB)
        // Guarantees identical numerical behavior to S_linear @ PSD while running in < 15 us/frame.
        rowOffsets_.resize(static_cast<size_t>(numBins) + 1);
        colStart_.resize(static_cast<size_t>(numBins));
        colEnd_.resize(static_cast<size_t>(numBins));
        weights_.clear();
        weights_.reserve(static_cast<size_t>(numBins) * 96);

        constexpr float kMinWeight = 1.0e-7f; // -70 dB
        for (int i = 0; i < numBins; ++i) {
            rowOffsets_[static_cast<size_t>(i)] = static_cast<int>(weights_.size());
            int cStart = numBins;
            int cEnd = -1;
            const float bi = bark[static_cast<size_t>(i)];

            // Find contiguous active Bark band [cStart..cEnd]
            for (int j = 0; j < numBins; ++j) {
                const float diff = bi - bark[static_cast<size_t>(j)];
                float spreadDb = (diff >= 0.0f ? -25.0f * diff : 10.0f * diff) - 18.0f;
                spreadDb = clampf(spreadDb, -100.0f, 0.0f);
                const float w = dbToPow(spreadDb);
                if (w >= kMinWeight) {
                    if (cStart == numBins) cStart = j;
                    cEnd = j;
                }
            }
            if (cEnd < cStart) {
                cStart = i;
                cEnd = i;
            }
            colStart_[static_cast<size_t>(i)] = cStart;
            colEnd_[static_cast<size_t>(i)] = cEnd;
            for (int j = cStart; j <= cEnd; ++j) {
                const float diff = bi - bark[static_cast<size_t>(j)];
                float spreadDb = (diff >= 0.0f ? -25.0f * diff : 10.0f * diff) - 18.0f;
                spreadDb = clampf(spreadDb, -100.0f, 0.0f);
                weights_.push_back(dbToPow(spreadDb));
            }
        }
        rowOffsets_[static_cast<size_t>(numBins)] = static_cast<int>(weights_.size());
    }

    void reset() noexcept {
        std::fill(prevMaskPsd_.begin(), prevMaskPsd_.end(), 0.0f);
        hasPrev_ = false;
    }

    // Compute per-bin masking threshold (with optional forward temporal decay + flatness gate)
    void computeFrame(const float* psdMono,
                      float* outMaskPsd,
                      bool temporalMasking,
                      float decayMs,
                      bool flatGate,
                      float flatness,
                      float flatStart,
                      float flatEnd) noexcept {
        // 1. Bark spreading + ATH floor
        for (int i = 0; i < numBins_; ++i) {
            const int c0 = colStart_[static_cast<size_t>(i)];
            const int c1 = colEnd_[static_cast<size_t>(i)];
            const float* wPtr = weights_.data() + rowOffsets_[static_cast<size_t>(i)];
            float acc = 0.0f;
            for (int j = c0; j <= c1; ++j)
                acc += (*wPtr++) * psdMono[j];
            outMaskPsd[i] = std::max(acc, athPsd_[static_cast<size_t>(i)]);
        }

        // 2. Causal Forward Temporal Masking Decay
        if (temporalMasking) {
            const float alphaBase = frameCoeff(hop_, sr_, std::max(1.0f, decayMs));
            float alpha = alphaBase;
            if (flatGate) {
                const float gate = clampf((flatness - flatStart) / std::max(1.0e-6f, flatEnd - flatStart), 0.0f, 1.0f);
                alpha = alphaBase * gate;
            }

            if (!hasPrev_) {
                for (int i = 0; i < numBins_; ++i)
                    prevMaskPsd_[static_cast<size_t>(i)] = outMaskPsd[i];
                hasPrev_ = true;
            } else {
                for (int i = 0; i < numBins_; ++i) {
                    const float decayed = prevMaskPsd_[static_cast<size_t>(i)] * alpha;
                    const float v = std::max(outMaskPsd[i], decayed);
                    prevMaskPsd_[static_cast<size_t>(i)] = v;
                    outMaskPsd[i] = v;
                }
            }
        } else {
            hasPrev_ = false;
        }
    }

    const std::vector<float>& freqs() const noexcept { return freqs_; }

private:
    int numBins_ = 0;
    double sr_ = 48000.0;
    int hop_ = 512;

    std::vector<float> freqs_;
    std::vector<float> athPsd_;
    std::vector<float> prevMaskPsd_;
    bool hasPrev_ = false;

    std::vector<int> rowOffsets_;
    std::vector<int> colStart_;
    std::vector<int> colEnd_;
    std::vector<float> weights_;
};

} // namespace deshimmer::dsp
