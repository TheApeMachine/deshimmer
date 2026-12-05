#pragma once

#include "../PluginParams.h"
#include "DspUtils.h"
#include <array>
#include <cmath>

namespace deshimmer::dsp {

// ============================================================================
// Post-STFT Real-Time High-Frequency Harmonic Resynthesis (resynth.py)
//   - Linkwitz-Riley 4th-order (cascaded Butterworth2) LP at hf_lp_hz
//   - 2nd-order Butterworth BP [hf_src_lo_hz, hf_src_hi_hz] -> tanh(drive * src)
//   - LR4 HP at hf_hp_hz + 1st-order tilt LP at hf_tilt_lp_hz
//   - Sample-smoothed artifact confidence blending (exact dry HF when conf == 0)
// ============================================================================
class HfResynthRT {
public:
    void prepare(double sr) {
        sr_ = sr;
        confAlpha_ = sampleCoeff(sr, 12.0f);
        lastLp_ = lastHp_ = lastSrcLo_ = lastSrcHi_ = lastTilt_ = -1.0f;
        reset();
    }

    void reset() noexcept {
        for (size_t c = 0; c < 2; ++c) {
            lp1_[c].reset(); lp2_[c].reset();
            hp1_[c].reset(); hp2_[c].reset();
            srcHp_[c].reset(); srcLp_[c].reset();
            tiltLp_[c].reset();
        }
        confSm_ = 0.0f;
    }

    void updateCoeffs(const EngineParams& p) noexcept {
        const float nyq = static_cast<float>(0.5 * sr_);
        const float lp = clampf(p.hfLpHz, 20.0f, nyq - 100.0f);
        const float hp = clampf(p.hfHpHz, 20.0f, nyq - 100.0f);
        const float srcLo = clampf(p.hfSrcLoHz, 20.0f, nyq - 100.0f);
        const float srcHi = clampf(p.hfSrcHiHz, srcLo + 10.0f, nyq - 100.0f);
        const float tilt = clampf(p.hfTiltLpHz, hp + 50.0f, nyq - 50.0f);

        if (std::abs(lp - lastLp_) > 0.5f) {
            lastLp_ = lp;
            for (size_t c = 0; c < 2; ++c) {
                lp1_[c].setLowPass2(sr_, lp);
                lp2_[c].setLowPass2(sr_, lp);
            }
        }
        if (std::abs(hp - lastHp_) > 0.5f) {
            lastHp_ = hp;
            for (size_t c = 0; c < 2; ++c) {
                hp1_[c].setHighPass2(sr_, hp);
                hp2_[c].setHighPass2(sr_, hp);
            }
        }
        if (std::abs(srcLo - lastSrcLo_) > 0.5f || std::abs(srcHi - lastSrcHi_) > 0.5f) {
            lastSrcLo_ = srcLo;
            lastSrcHi_ = srcHi;
            for (size_t c = 0; c < 2; ++c) {
                srcHp_[c].setHighPass2(sr_, srcLo);
                srcLp_[c].setLowPass2(sr_, srcHi);
            }
        }
        if (std::abs(tilt - lastTilt_) > 0.5f) {
            lastTilt_ = tilt;
            for (size_t c = 0; c < 2; ++c)
                tiltLp_[c].setLowPass1(sr_, tilt);
        }
    }

    inline void processSample(float& l, float& r, int numCh, const EngineParams& p, float targetConf) noexcept {
        confSm_ = confAlpha_ * confSm_ + (1.0f - confAlpha_) * clampf(targetConf, 0.0f, 1.0f);
        if (!p.hfResynth) return;

        const float drive = std::max(0.1f, p.hfDrive);
        const float mix = clampf(p.hfMix, 0.0f, 1.0f);
        const float nyq = static_cast<float>(0.5 * sr_);
        const bool useTilt = (lastTilt_ < nyq - 60.0f);

        auto procCh = [&](float x, size_t c) noexcept -> float {
            const float base = lp2_[c].process(lp1_[c].process(x));
            const float src = srcLp_[c].process(srcHp_[c].process(x));
            const float gen = std::tanh(src * drive);
            float genHf = hp2_[c].process(hp1_[c].process(gen));
            if (useTilt)
                genHf = tiltLp_[c].process(genHf);

            if (!p.hfConfidenceBlend)
                return base + mix * genHf;

            const float origHf = x - base;
            return base + confSm_ * (mix * genHf) + (1.0f - confSm_) * origHf;
        };

        l = procCh(l, 0);
        if (numCh >= 2)
            r = procCh(r, 1);
    }

private:
    double sr_ = 48000.0;
    float confAlpha_ = 0.998f;
    float confSm_ = 0.0f;
    float lastLp_ = -1.0f, lastHp_ = -1.0f, lastSrcLo_ = -1.0f, lastSrcHi_ = -1.0f, lastTilt_ = -1.0f;

    std::array<Biquad, 2> lp1_, lp2_;
    std::array<Biquad, 2> hp1_, hp2_;
    std::array<Biquad, 2> srcHp_, srcLp_;
    std::array<Biquad, 2> tiltLp_;
};

} // namespace deshimmer::dsp
