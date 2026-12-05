#pragma once

#include "DspUtils.h"
#include <complex>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Real-Time Spatial Conditioning Engine
// Exact causal adaptation of deshimmer/core/spatial.py:
//   1. Causal L/R Micro-Delay Alignment (bounded to +/- 3.0 ms with smooth crossfade)
//   2. Causal EMA Symmetric L/R Spectral Balancing (+/- 3 dB max, smoothed 21 bins)
//   3. Dynamic Spectral Carver (-3.5 dB/oct target curve, 1.5 dB thr, 20% ratio, -6 dB cap)
// ============================================================================

class LrDelayAligner {
public:
    void prepare(double sr, float maxDelayMs = 3.0f) {
        sr_ = sr;
        maxLag_ = std::max(1, static_cast<int>(std::ceil((maxDelayMs * 0.001) * sr)));
        delayL_.prepare(maxLag_ + 64);
        delayR_.prepare(maxLag_ + 64);

        // Analysis ring buffer (~120 ms) updated every ~100 ms
        analysisLen_ = std::max(512, static_cast<int>(sr * 0.12));
        updateInterval_ = std::max(512, static_cast<int>(sr * 0.15));
        ringL_.assign(static_cast<size_t>(analysisLen_), 0.0f);
        ringR_.assign(static_cast<size_t>(analysisLen_), 0.0f);
        reset();
    }

    void reset() noexcept {
        delayL_.reset();
        delayR_.reset();
        std::fill(ringL_.begin(), ringL_.end(), 0.0f);
        std::fill(ringR_.begin(), ringR_.end(), 0.0f);
        ringPos_ = 0;
        samplesSinceUpdate_ = 0;
        samplesCollected_ = 0;
        currentLag_ = 0;
        targetLag_ = 0;
        prevLag_ = 0;
        xfadeSamples_ = 0;
        xfadeLen_ = std::max(64, static_cast<int>(sr_ * 0.015)); // 15ms clickless crossfade
        smoothedLag_ = 0.0f;
    }

    // Process one stereo sample pair in place.
    // Note: delays the EARLIER channel by |lag| samples (identical to align_lr_delay).
    inline void processSample(float& l, float& r, bool enabled) noexcept {
        ringL_[static_cast<size_t>(ringPos_)] = l;
        ringR_[static_cast<size_t>(ringPos_)] = r;
        ringPos_ = (ringPos_ + 1) % analysisLen_;
        if (samplesCollected_ < analysisLen_)
            ++samplesCollected_;

        delayL_.push(l);
        delayR_.push(r);

        if (!enabled) {
            currentLag_ = 0;
            targetLag_ = 0;
            xfadeSamples_ = 0;
            return;
        }

        ++samplesSinceUpdate_;
        if (samplesSinceUpdate_ >= updateInterval_ && samplesCollected_ >= analysisLen_) {
            samplesSinceUpdate_ = 0;
            estimateLag();
        }

        auto applyLag = [&](int lag, float& outL, float& outR) noexcept {
            if (lag > 0) {
                // Positive lag means Left is late -> delay Right
                outL = delayL_.read(0);
                outR = delayR_.read(lag);
            } else if (lag < 0) {
                // Negative lag means Right is late -> delay Left
                outL = delayL_.read(-lag);
                outR = delayR_.read(0);
            } else {
                outL = delayL_.read(0);
                outR = delayR_.read(0);
            }
        };

        if (xfadeSamples_ > 0) {
            float oldL = 0.0f, oldR = 0.0f;
            float newL = 0.0f, newR = 0.0f;
            applyLag(prevLag_, oldL, oldR);
            applyLag(currentLag_, newL, newR);
            const float alpha = 1.0f - static_cast<float>(xfadeSamples_) / static_cast<float>(xfadeLen_);
            l = (1.0f - alpha) * oldL + alpha * newL;
            r = (1.0f - alpha) * oldR + alpha * newR;
            --xfadeSamples_;
        } else {
            applyLag(currentLag_, l, r);
        }
    }

    int detectedLagSamples() const noexcept { return currentLag_; }

private:
    void estimateLag() noexcept {
        // Compute normalized cross-correlation over [-maxLag_, +maxLag_]
        // Decimate by 2 inside the inner loop for very low CPU (< 0.1% core)
        constexpr int kStep = 2;
        double energyL = 0.0, energyR = 0.0;
        const int n = analysisLen_;

        for (int i = 0; i < n; i += kStep) {
            const float lv = ringL_[static_cast<size_t>(i)];
            const float rv = ringR_[static_cast<size_t>(i)];
            energyL += static_cast<double>(lv) * lv;
            energyR += static_cast<double>(rv) * rv;
        }

        const double norm = std::sqrt(energyL * energyR);
        if (norm < 1.0e-6)
            return; // Silence — keep current estimate

        // Zero-lag correlation baseline (avoid spurious shifts on wide stereo / silence)
        double zeroCorr = 0.0;
        for (int i = 0; i < n; i += kStep)
            zeroCorr += static_cast<double>(ringL_[static_cast<size_t>(i)]) * ringR_[static_cast<size_t>(i)];

        int bestLag = 0;
        double bestCorr = zeroCorr;

        // Only evaluate lag where correlation is genuinely stronger than 0-lag
        // Start from oldest sample in ring buffer (ringPos_) to stay contiguous in time
        const int usable = n - 2 * maxLag_;
        if (usable <= 64) return;

        for (int lag = -maxLag_; lag <= maxLag_; ++lag) {
            double c = 0.0;
            for (int k = 0; k < usable; k += kStep) {
                const int idxL = (ringPos_ + maxLag_ + k) % n;
                const int idxR = (ringPos_ + maxLag_ + k - lag) % n;
                c += static_cast<double>(ringL_[static_cast<size_t>(idxL)])
                   * static_cast<double>(ringR_[static_cast<size_t>(idxR)]);
            }
            if (c > bestCorr) {
                bestCorr = c;
                bestLag = lag;
            }
        }

        // Require clear correlation peak confidence (> 0.35 normalized and > 3% better than zero-lag)
        const double bestNorm = bestCorr / (norm * (static_cast<double>(usable) / n) + 1.0e-12);
        const double zeroNorm = zeroCorr / (norm + 1.0e-12);
        if (bestNorm < 0.35 || (bestLag != 0 && bestNorm < zeroNorm + 0.03))
            bestLag = 0;

        // Smooth slowly across updates so lag never chatters
        smoothedLag_ = 0.7f * smoothedLag_ + 0.3f * static_cast<float>(bestLag);
        const int quantizedLag = static_cast<int>(std::lround(smoothedLag_));
        if (quantizedLag != currentLag_) {
            prevLag_ = currentLag_;
            currentLag_ = std::clamp(quantizedLag, -maxLag_, maxLag_);
            xfadeSamples_ = xfadeLen_;
        }
    }

    double sr_ = 48000.0;
    int maxLag_ = 144;
    int analysisLen_ = 5760;
    int updateInterval_ = 7200;
    DelayLine delayL_, delayR_;
    std::vector<float> ringL_, ringR_;
    int ringPos_ = 0;
    int samplesSinceUpdate_ = 0;
    int samplesCollected_ = 0;
    int currentLag_ = 0;
    int targetLag_ = 0;
    int prevLag_ = 0;
    int xfadeSamples_ = 0;
    int xfadeLen_ = 720;
    float smoothedLag_ = 0.0f;
};

// ============================================================================
// Causal Symmetric L/R Spectral Balancer (STFT domain)
// Exact causal adaptation of spatial.py::balance_lr_spectrum
// ============================================================================
class LrSpectralBalancer {
public:
    void prepare(int numBins, double sr, int hop) {
        numBins_ = numBins;
        alpha_ = frameCoeff(hop, sr, 1500.0f); // 1.5s long-term average spectrum
        emaL_.assign(static_cast<size_t>(numBins), 0.0f);
        emaR_.assign(static_cast<size_t>(numBins), 0.0f);
        ratio_.assign(static_cast<size_t>(numBins), 1.0f);
        ratioSmooth_.assign(static_cast<size_t>(numBins), 1.0f);
        initialized_ = false;
    }

    void reset() noexcept {
        std::fill(emaL_.begin(), emaL_.end(), 0.0f);
        std::fill(emaR_.begin(), emaR_.end(), 0.0f);
        initialized_ = false;
    }

    void processFrame(std::complex<float>* zL, std::complex<float>* zR, bool enabled, int smoothBins = 21) noexcept {
        if (!enabled) return;

        if (!initialized_) {
            for (int k = 0; k < numBins_; ++k) {
                emaL_[static_cast<size_t>(k)] = std::abs(zL[k]);
                emaR_[static_cast<size_t>(k)] = std::abs(zR[k]);
            }
            initialized_ = true;
        } else {
            const float oneMinusA = 1.0f - alpha_;
            for (int k = 0; k < numBins_; ++k) {
                emaL_[static_cast<size_t>(k)] = alpha_ * emaL_[static_cast<size_t>(k)] + oneMinusA * std::abs(zL[k]);
                emaR_[static_cast<size_t>(k)] = alpha_ * emaR_[static_cast<size_t>(k)] + oneMinusA * std::abs(zR[k]);
            }
        }

        for (int k = 0; k < numBins_; ++k)
            ratio_[static_cast<size_t>(k)] = (emaL_[static_cast<size_t>(k)] + kEps) / (emaR_[static_cast<size_t>(k)] + kEps);

        uniformFilter1D(ratio_.data(), ratioSmooth_.data(), numBins_, smoothBins);

        const float minRatio = dbToLin(-3.0f);
        const float maxRatio = dbToLin(3.0f);

        for (int k = 0; k < numBins_; ++k) {
            const float r = clampf(ratioSmooth_[static_cast<size_t>(k)], minRatio, maxRatio);
            const float sq = std::sqrt(r);
            const float compL = 1.0f / sq;
            const float compR = sq;
            zL[k] *= compL;
            zR[k] *= compR;
        }
    }

private:
    int numBins_ = 0;
    float alpha_ = 0.99f;
    bool initialized_ = false;
    std::vector<float> emaL_, emaR_, ratio_, ratioSmooth_;
};

// ============================================================================
// Dynamic Spectral Carver (STFT domain)
// Exact port of spatial.py::dynamic_spectral_carver
// ============================================================================
class DynamicSpectralCarver {
public:
    void prepare(int numBins, const std::vector<float>& freqs) {
        numBins_ = numBins;
        freqs_ = freqs;
        targetLinear_.resize(static_cast<size_t>(numBins));
        magFrame_.resize(static_cast<size_t>(numBins));
        magSmooth_.resize(static_cast<size_t>(numBins));
        lastSlope_ = 999.0f;
        updateTarget(-3.5f);
    }

    void processFrame(std::complex<float>* zL,
                      std::complex<float>* zR,
                      int numCh,
                      float targetSlopeDbPerOct,
                      float* outCarveGain = nullptr) noexcept {
        if (std::abs(targetSlopeDbPerOct - lastSlope_) > 1.0e-3f)
            updateTarget(targetSlopeDbPerOct);

        float sumMag = 0.0f;
        for (int k = 0; k < numBins_; ++k) {
            const float m = (numCh >= 2) ? 0.5f * (std::abs(zL[k]) + std::abs(zR[k])) : std::abs(zL[k]);
            magFrame_[static_cast<size_t>(k)] = m;
            sumMag += m;
        }

        if (sumMag <= kEps) {
            if (outCarveGain)
                std::fill(outCarveGain, outCarveGain + numBins_, 1.0f);
            return;
        }

        uniformFilter1D(magFrame_.data(), magSmooth_.data(), numBins_, 31);

        const float scaleFactor = sumMag / std::max(targetSum_, kEps);
        const float carveThr = dbToLin(1.5f);

        for (int k = 0; k < numBins_; ++k) {
            const float frameTarget = targetLinear_[static_cast<size_t>(k)] * scaleFactor;
            const float excess = magSmooth_[static_cast<size_t>(k)] / (frameTarget + kEps);
            float g = 1.0f;
            if (excess > carveThr) {
                g = 1.0f - 0.20f * (1.0f - 1.0f / excess);
                g = clampf(g, 0.5f, 1.0f); // cap at -6 dB
                zL[k] *= g;
                if (numCh >= 2) zR[k] *= g;
            }
            if (outCarveGain) outCarveGain[k] = g;
        }
    }

private:
    void updateTarget(float slopeDbPerOct) noexcept {
        lastSlope_ = slopeDbPerOct;
        const float fMax = freqs_.empty() ? 22050.0f : freqs_.back();
        targetSum_ = 0.0f;
        for (int k = 0; k < numBins_; ++k) {
            const float fClamped = clampf(freqs_[static_cast<size_t>(k)], 100.0f, std::max(100.0f, fMax));
            const float oct = std::log2(fClamped / 100.0f);
            const float lin = dbToLin(slopeDbPerOct * oct);
            targetLinear_[static_cast<size_t>(k)] = lin;
            targetSum_ += lin;
        }
    }

    int numBins_ = 0;
    float lastSlope_ = -3.5f;
    float targetSum_ = 1.0f;
    std::vector<float> freqs_;
    std::vector<float> targetLinear_;
    std::vector<float> magFrame_;
    std::vector<float> magSmooth_;
};

} // namespace deshimmer::dsp
