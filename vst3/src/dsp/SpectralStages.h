#pragma once

#include "../PluginParams.h"
#include "CausalHpss.h"
#include "DspUtils.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace deshimmer::dsp {

// ============================================================================
// Shared per-frame STFT workspace passed across all stages (zero allocations)
// ============================================================================
struct FrameContext {
    int numBins = 0;
    int numCh = 2;
    int nFft = 2048;
    int hop = 512;
    double sr = 48000.0;

    const float* freqs = nullptr;
    std::complex<float>* zL = nullptr;
    std::complex<float>* zR = nullptr;
    const std::complex<float>* zOrigL = nullptr;
    const std::complex<float>* zOrigR = nullptr;

    float* magL = nullptr;
    float* magR = nullptr;
    float* magMono = nullptr;
    float* psd = nullptr;
    float* maskPsd = nullptr;
    float* gTotal = nullptr;
    float* eqCurveDb = nullptr; // accumulated EQ gain in dB for UI visualization

    float flatFull = 0.0f;
    float bandDbFull = -100.0f;
    float wNoiseFull = 0.0f;
    float flux = 0.0f;
    float wTrans = 0.0f;
    float wNontrans = 1.0f;
    float maxArtifactConf = 0.0f;

    const CausalHpss* hpss = nullptr;
    FastRng* rng = nullptr;

    // Detected stationary whine telemetry (top peaks from De-Resonator)
    int numWhines = 0;
    std::array<float, 16> whineFreqHz{};
    std::array<float, 16> whineDepthDb{};

    inline void binRange(float loHz, float hiHz, int& k0, int& k1) const noexcept {
        if (numBins <= 0) { k0 = 0; k1 = -1; return; }
        const float nyq = freqs[numBins - 1];
        const float lo = std::max(0.0f, loHz);
        const float hi = std::min(nyq, hiHz);
        if (hi <= lo) { k0 = 0; k1 = -1; return; }
        const float df = nyq / static_cast<float>(std::max(1, numBins - 1));
        k0 = std::max(0, static_cast<int>(std::ceil(lo / df)));
        k1 = std::min(numBins - 1, static_cast<int>(std::floor(hi / df)));
    }

    inline void refreshMagAndPsd() noexcept {
        for (int k = 0; k < numBins; ++k) {
            const float ml = std::abs(zL[k]);
            magL[k] = ml;
            if (numCh >= 2) {
                const float mr = std::abs(zR[k]);
                magR[k] = mr;
                magMono[k] = 0.5f * (ml + mr);
            } else {
                magR[k] = ml;
                magMono[k] = ml;
            }
            psd[k] = magMono[k] * magMono[k] + kEps;
        }
    }
};

// ============================================================================
// Stage 1: Downward Expander (stages/expander.py)
// ============================================================================
class ExpanderStageRT {
public:
    void reset() noexcept { gSmooth_ = 1.0f; }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.expander) {
            gSmooth_ = 1.0f;
            return;
        }
        int k0 = 0, k1 = -1;
        ctx.binRange(p.expStartHz, p.expEndHz, k0, k1);
        if (k1 < k0) return;

        float meanP = 0.0f;
        for (int k = k0; k <= k1; ++k)
            meanP += ctx.psd[k];
        meanP /= static_cast<float>(k1 - k0 + 1);

        const float bandDb = powToDb(meanP);
        const float ratio = std::max(1.0f, p.expRatio);
        float redDb = 0.0f;
        if (bandDb < p.expThresholdDb)
            redDb = (p.expThresholdDb - bandDb) * (ratio - 1.0f);
        const float gTarget = dbToLin(-redDb);

        const float att = frameCoeff(ctx.hop, ctx.sr, p.expAttackMs);
        const float rel = frameCoeff(ctx.hop, ctx.sr, p.expReleaseMs);
        if (gTarget < gSmooth_)
            gSmooth_ = att * gSmooth_ + (1.0f - att) * gTarget;
        else
            gSmooth_ = rel * gSmooth_ + (1.0f - rel) * gTarget;

        for (int k = k0; k <= k1; ++k)
            ctx.gTotal[k] *= gSmooth_;
    }

private:
    float gSmooth_ = 1.0f;
};

// ============================================================================
// Stage 2: Minimum-Statistics Smart Denoiser (stages/denoise.py)
// Causal Martin-style sub-block minimum tracker + Decision-Directed Wiener
// ============================================================================
class SmartDenoiseStageRT {
public:
    static constexpr int kNumSubWins = 8;

    void prepare(int numBins) {
        numBins_ = numBins;
        psdSm_.assign(static_cast<size_t>(numBins), 0.0f);
        noiseEst_.assign(static_cast<size_t>(numBins), 0.0f);
        prevCleanPsd_.assign(static_cast<size_t>(numBins), 0.0f);
        gSmooth_.assign(static_cast<size_t>(numBins), 1.0f);
        gInst_.assign(static_cast<size_t>(numBins), 1.0f);
        gFreqSm_.assign(static_cast<size_t>(numBins), 1.0f);
        subMins_.assign(static_cast<size_t>(kNumSubWins * numBins), 1.0e30f);
        curSubMin_.assign(static_cast<size_t>(numBins), 1.0e30f);
        reset();
    }

    void reset() noexcept {
        initialized_ = false;
        subWinIdx_ = 0;
        subWinCount_ = 0;
        std::fill(psdSm_.begin(), psdSm_.end(), 0.0f);
        std::fill(noiseEst_.begin(), noiseEst_.end(), 0.0f);
        std::fill(prevCleanPsd_.begin(), prevCleanPsd_.end(), 0.0f);
        std::fill(gSmooth_.begin(), gSmooth_.end(), 1.0f);
        std::fill(subMins_.begin(), subMins_.end(), 1.0e30f);
        std::fill(curSubMin_.begin(), curSubMin_.end(), 1.0e30f);
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        const float dnStr = clampf(p.denoise, 0.0f, 1.0f);
        if (dnStr <= 1.0e-6f)
            return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.dnStartHz, p.dnEndHz, k0, k1);
        if (k1 < k0) return;

        const float aPsd = frameCoeff(ctx.hop, ctx.sr, std::max(1.0f, p.dnPsdSmoothMs));
        const float oneMinusA = 1.0f - aPsd;

        const int totalMinFrames = std::max(kNumSubWins, static_cast<int>(ctx.sr * (p.dnMinwinMs * 0.001) / ctx.hop));
        const int subLen = std::max(1, totalMinFrames / kNumSubWins);
        const float risePerFrame = dbToPow(p.dnUpDbPerS * (static_cast<float>(ctx.hop) / static_cast<float>(ctx.sr)));

        if (!initialized_) {
            for (int k = 0; k < numBins_; ++k) {
                const float v = ctx.psd[k];
                psdSm_[static_cast<size_t>(k)] = v;
                noiseEst_[static_cast<size_t>(k)] = v;
                prevCleanPsd_[static_cast<size_t>(k)] = v;
                curSubMin_[static_cast<size_t>(k)] = v;
                for (int s = 0; s < kNumSubWins; ++s)
                    subMins_[static_cast<size_t>(s * numBins_ + k)] = v;
            }
            initialized_ = true;
        } else {
            for (int k = 0; k < numBins_; ++k) {
                const float sm = aPsd * psdSm_[static_cast<size_t>(k)] + oneMinusA * ctx.psd[k];
                psdSm_[static_cast<size_t>(k)] = sm;
                curSubMin_[static_cast<size_t>(k)] = std::min(curSubMin_[static_cast<size_t>(k)], sm);
            }
        }

        ++subWinCount_;
        if (subWinCount_ >= subLen) {
            subWinCount_ = 0;
            float* dst = subMins_.data() + static_cast<size_t>(subWinIdx_ * numBins_);
            for (int k = 0; k < numBins_; ++k) {
                dst[k] = curSubMin_[static_cast<size_t>(k)];
                curSubMin_[static_cast<size_t>(k)] = psdSm_[static_cast<size_t>(k)];
            }
            subWinIdx_ = (subWinIdx_ + 1) % kNumSubWins;
        }

        // Compute sliding minimum across sub-windows + bounded rise rate
        const float floorLin = dbToLin(p.dnFloorDb);
        const float minXi = dbToPow(-std::max(12.0f, std::abs(p.dnFloorDb)));
        constexpr float kAlphaDd = 0.98f;
        const float att = frameCoeff(ctx.hop, ctx.sr, std::max(0.5f, p.dnAttackMs));
        const float rel = frameCoeff(ctx.hop, ctx.sr, std::max(1.0f, p.dnReleaseMs));

        const int bandLen = k1 - k0 + 1;
        for (int k = k0; k <= k1; ++k) {
            float m = curSubMin_[static_cast<size_t>(k)];
            for (int s = 0; s < kNumSubWins; ++s)
                m = std::min(m, subMins_[static_cast<size_t>(s * numBins_ + k)]);

            const float nEst = std::min(m, noiseEst_[static_cast<size_t>(k)] * risePerFrame);
            noiseEst_[static_cast<size_t>(k)] = std::max(nEst, kEps);

            const float curP = ctx.psd[k];
            const float nP = noiseEst_[static_cast<size_t>(k)] + kEps;
            const float gamma = curP / nP;
            float xi = kAlphaDd * (prevCleanPsd_[static_cast<size_t>(k)] / nP)
                     + (1.0f - kAlphaDd) * std::max(0.0f, gamma - 1.0f);
            xi = std::max(xi, minXi);

            float g = xi / (xi + 1.0f);
            g = clampf(floorLin + (1.0f - floorLin) * g, floorLin, 1.0f);
            prevCleanPsd_[static_cast<size_t>(k)] = (g * g) * curP;

            // Asymmetric temporal smoothing
            float sm = gSmooth_[static_cast<size_t>(k)];
            if (g < sm)
                sm = att * sm + (1.0f - att) * g;
            else
                sm = rel * sm + (1.0f - rel) * g;
            gSmooth_[static_cast<size_t>(k)] = sm;
            gInst_[static_cast<size_t>(k - k0)] = sm;
        }

        // Frequency smoothing across band
        if (p.dnFreqSmoothBins > 1)
            uniformFilter1D(gInst_.data(), gFreqSm_.data(), bandLen, p.dnFreqSmoothBins);
        else
            std::copy(gInst_.begin(), gInst_.begin() + bandLen, gFreqSm_.begin());

        const float depthBase = dnStr * (0.5f + 0.5f * ctx.wNoiseFull) * ctx.wNontrans;
        for (int k = k0; k <= k1; ++k) {
            const float wEdge = edgeTaperWeight(ctx.freqs[k], p.dnStartHz, p.dnEndHz, p.dnEdgeHz);
            const float hpssScale = (ctx.hpss != nullptr)
                ? ctx.hpss->depthScale(k, p.hpss, p.hpssHarmonicOnly, p.hpssProtectPerc)
                : 1.0f;
            const float depth = depthBase * wEdge * hpssScale;
            const float gEff = 1.0f - depth * (1.0f - gFreqSm_[static_cast<size_t>(k - k0)]);
            ctx.gTotal[k] *= clampf(gEff, 0.0f, 1.0f);
        }
    }

private:
    int numBins_ = 0;
    bool initialized_ = false;
    int subWinIdx_ = 0;
    int subWinCount_ = 0;
    std::vector<float> psdSm_;
    std::vector<float> noiseEst_;
    std::vector<float> prevCleanPsd_;
    std::vector<float> gSmooth_;
    std::vector<float> gInst_;
    std::vector<float> gFreqSm_;
    std::vector<float> subMins_;
    std::vector<float> curSubMin_;
};

// ============================================================================
// Stage 3: Smart Adaptive De-Resonator (stages/deresonator.py)
// Supports peak median discrimination, persistence gate, stationary Time-Floor,
// magnitude inpainting, and live whine marker telemetry!
// ============================================================================
class DeResonatorStageRT {
public:
    static constexpr int kFloorSubWins = 8;

    void prepare(int numBins) {
        numBins_ = numBins;
        logMag_.assign(static_cast<size_t>(numBins), 0.0f);
        logMed_.assign(static_cast<size_t>(numBins), 0.0f);
        pos_.assign(static_cast<size_t>(numBins), 0.0f);
        persistState_.assign(static_cast<size_t>(numBins), 0.0f);
        gainRaw_.assign(static_cast<size_t>(numBins), 1.0f);
        gainSm_.assign(static_cast<size_t>(numBins), 1.0f);

        // Stationary Time-Floor state
        floorPsdSm_.assign(static_cast<size_t>(numBins), 0.0f);
        floorEnv_.assign(static_cast<size_t>(numBins), 0.0f);
        floorSubMins_.assign(static_cast<size_t>(kFloorSubWins * numBins), 1.0e30f);
        floorCurMin_.assign(static_cast<size_t>(numBins), 1.0e30f);
        floorDb_.assign(static_cast<size_t>(numBins), -120.0f);
        floorMedDb_.assign(static_cast<size_t>(numBins), -120.0f);
        reset();
    }

    void reset() noexcept {
        std::fill(persistState_.begin(), persistState_.end(), 0.0f);
        std::fill(floorPsdSm_.begin(), floorPsdSm_.end(), 0.0f);
        std::fill(floorEnv_.begin(), floorEnv_.end(), 0.0f);
        std::fill(floorSubMins_.begin(), floorSubMins_.end(), 1.0e30f);
        std::fill(floorCurMin_.begin(), floorCurMin_.end(), 1.0e30f);
        floorInitialized_ = false;
        floorSubIdx_ = 0;
        floorSubCnt_ = 0;
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        ctx.numWhines = 0;
        const float deresStr = clampf(p.deres, 0.0f, 1.0f);
        if (deresStr <= 1.0e-6f)
            return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.deqStartHz, p.deqEndHz, k0, k1);
        const int bandLen = k1 - k0 + 1;
        if (bandLen <= 2) return;

        for (int i = 0; i < bandLen; ++i)
            logMag_[static_cast<size_t>(i)] = std::log(ctx.magMono[k0 + i] + kEps);

        medianFilter1D(logMag_.data(), logMed_.data(), bandLen, p.deqFreqMedBins);

        const float thrEff = p.deqThrDb + p.deqTonalBoostDb * (1.0f - ctx.wNoiseFull);
        for (int i = 0; i < bandLen; ++i) {
            const float residDb = (logMag_[static_cast<size_t>(i)] - logMed_[static_cast<size_t>(i)]) * k20OverLn10;
            pos_[static_cast<size_t>(i)] = std::max(0.0f, residDb - thrEff);
        }

        // Optional Time-Stabilized Stationary Floor mode (catches constant Suno/Udio whines)
        if (p.deqTimeFloor) {
            const float aFl = frameCoeff(ctx.hop, ctx.sr, std::max(5.0f, p.deqFloorSmoothMs));
            const float riseLin = dbToPow(p.deqFloorRiseDbPerS * (static_cast<float>(ctx.hop) / static_cast<float>(ctx.sr)));
            const int win1s = std::max(kFloorSubWins, static_cast<int>(std::lround(ctx.sr / static_cast<double>(ctx.hop))));
            const int subLen = std::max(1, win1s / kFloorSubWins);

            if (!floorInitialized_) {
                for (int k = 0; k < numBins_; ++k) {
                    const float v = ctx.psd[k];
                    floorPsdSm_[static_cast<size_t>(k)] = v;
                    floorEnv_[static_cast<size_t>(k)] = v;
                    floorCurMin_[static_cast<size_t>(k)] = v;
                    for (int s = 0; s < kFloorSubWins; ++s)
                        floorSubMins_[static_cast<size_t>(s * numBins_ + k)] = v;
                }
                floorInitialized_ = true;
            } else {
                for (int k = 0; k < numBins_; ++k) {
                    const float sm = aFl * floorPsdSm_[static_cast<size_t>(k)] + (1.0f - aFl) * ctx.psd[k];
                    floorPsdSm_[static_cast<size_t>(k)] = sm;
                    const float env = std::min(floorEnv_[static_cast<size_t>(k)] * riseLin, sm);
                    floorEnv_[static_cast<size_t>(k)] = env;
                    floorCurMin_[static_cast<size_t>(k)] = std::min(floorCurMin_[static_cast<size_t>(k)], env);
                }
            }

            ++floorSubCnt_;
            if (floorSubCnt_ >= subLen) {
                floorSubCnt_ = 0;
                float* dst = floorSubMins_.data() + static_cast<size_t>(floorSubIdx_ * numBins_);
                for (int k = 0; k < numBins_; ++k) {
                    dst[k] = floorCurMin_[static_cast<size_t>(k)];
                    floorCurMin_[static_cast<size_t>(k)] = floorEnv_[static_cast<size_t>(k)];
                }
                floorSubIdx_ = (floorSubIdx_ + 1) % kFloorSubWins;
            }

            for (int i = 0; i < bandLen; ++i) {
                const int k = k0 + i;
                float m = floorCurMin_[static_cast<size_t>(k)];
                for (int s = 0; s < kFloorSubWins; ++s)
                    m = std::min(m, floorSubMins_[static_cast<size_t>(s * numBins_ + k)]);
                floorDb_[static_cast<size_t>(i)] = powToDb(m);
            }

            medianFilter1D(floorDb_.data(), floorMedDb_.data(), bandLen, p.deqFreqMedBins);
            for (int i = 0; i < bandLen; ++i) {
                const float excess = std::max(0.0f, floorDb_[static_cast<size_t>(i)] - floorMedDb_[static_cast<size_t>(i)] - p.deqFloorThrDb);
                pos_[static_cast<size_t>(i)] = std::max(pos_[static_cast<size_t>(i)], excess);
            }
        }

        // Peak density gating (back off on dense musical events unless time-floor mode)
        int posCount = 0;
        for (int i = 0; i < bandLen; ++i)
            if (pos_[static_cast<size_t>(i)] > 0.0f) ++posCount;
        const float dens = static_cast<float>(posCount) / static_cast<float>(bandLen);
        const float wNarrow = p.deqTimeFloor
            ? 1.0f
            : 1.0f - clampf((dens - p.deqDensityLo) / std::max(1.0e-6f, p.deqDensityHi - p.deqDensityLo), 0.0f, 1.0f);

        // Persistence EMA
        const float aP = frameCoeff(ctx.hop, ctx.sr, std::max(10.0f, p.deqPersistMs));
        const float oneMinusAp = 1.0f - aP;
        const float pThr = std::max(1.0e-6f, p.deqPersistThrDb);

        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const float st = aP * persistState_[static_cast<size_t>(k)] + oneMinusAp * pos_[static_cast<size_t>(i)];
            persistState_[static_cast<size_t>(k)] = st;
            const float gate = clampf(st / pThr, 0.0f, 1.0f);
            const float attDb = std::min(p.deqSlope * pos_[static_cast<size_t>(i)] * gate, p.deqMaxAttDb);
            gainRaw_[static_cast<size_t>(i)] = dbToLin(-attDb);
            ctx.maxArtifactConf = std::max(ctx.maxArtifactConf, gate);
        }

        if (p.deqFreqSmoothBins > 1)
            uniformFilter1D(gainRaw_.data(), gainSm_.data(), bandLen, p.deqFreqSmoothBins);
        else
            std::copy(gainRaw_.begin(), gainRaw_.begin() + bandLen, gainSm_.begin());

        const float depthBase = deresStr * ctx.wNontrans * wNarrow;
        const bool useInpaint = p.magnitudeInpaint && p.deqInpaint;
        const float thrLin = p.deqThrDb * kLn10Over20;

        // Collect strongest local whine peaks for UI visualization
        struct WhineCand { float freq; float depthDb; };
        std::array<WhineCand, 16> topWhines{};
        int nTop = 0;

        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const float wEdge = edgeTaperWeight(ctx.freqs[k], p.deqStartHz, p.deqEndHz, p.deqEdgeHz);
            const float hpssScale = (ctx.hpss != nullptr)
                ? ctx.hpss->depthScale(k, p.hpss, p.hpssHarmonicOnly, p.hpssProtectPerc)
                : 1.0f;
            const float depth = depthBase * wEdge * hpssScale;
            const float gate = clampf(persistState_[static_cast<size_t>(k)] / pThr, 0.0f, 1.0f);

            float gEff = 1.0f;
            if (useInpaint) {
                const float origMag = ctx.magMono[k];
                const float targetMag = std::min(origMag, std::exp(logMed_[static_cast<size_t>(i)] + thrLin));
                const float rd = clampf(depth * gate, 0.0f, 1.0f);
                const float newMag = (1.0f - rd) * origMag + rd * targetMag;
                gEff = newMag / (origMag + kEps);
            } else {
                gEff = 1.0f - depth * (1.0f - gainSm_[static_cast<size_t>(i)]);
            }

            gEff = clampf(gEff, 0.0f, 1.0f);
            ctx.gTotal[k] *= gEff;

            const float cutDb = -linToDb(std::max(gEff, 1.0e-5f));
            if (cutDb > 1.5f && i > 0 && i < bandLen - 1) {
                // Local peak check in persistence map
                if (persistState_[static_cast<size_t>(k)] >= persistState_[static_cast<size_t>(k - 1)] &&
                    persistState_[static_cast<size_t>(k)] >= persistState_[static_cast<size_t>(k + 1)]) {
                    if (nTop < 16) {
                        topWhines[static_cast<size_t>(nTop++)] = {ctx.freqs[k], cutDb};
                    } else {
                        int minIdx = 0;
                        for (int w = 1; w < 16; ++w)
                            if (topWhines[static_cast<size_t>(w)].depthDb < topWhines[static_cast<size_t>(minIdx)].depthDb)
                                minIdx = w;
                        if (cutDb > topWhines[static_cast<size_t>(minIdx)].depthDb)
                            topWhines[static_cast<size_t>(minIdx)] = {ctx.freqs[k], cutDb};
                    }
                }
            }
        }

        ctx.numWhines = nTop;
        for (int w = 0; w < nTop; ++w) {
            ctx.whineFreqHz[static_cast<size_t>(w)] = topWhines[static_cast<size_t>(w)].freq;
            ctx.whineDepthDb[static_cast<size_t>(w)] = topWhines[static_cast<size_t>(w)].depthDb;
        }
    }

private:
    int numBins_ = 0;
    bool floorInitialized_ = false;
    int floorSubIdx_ = 0;
    int floorSubCnt_ = 0;
    std::vector<float> logMag_, logMed_, pos_, persistState_, gainRaw_, gainSm_;
    std::vector<float> floorPsdSm_, floorEnv_, floorSubMins_, floorCurMin_, floorDb_, floorMedDb_;
};

// ============================================================================
// Stage 4: Target-Band Shimmer / Birdie Suppressor (stages/shimmer.py)
// ============================================================================
class ShimmerStageRT {
public:
    void prepare(int numBins) {
        logMag_.assign(static_cast<size_t>(numBins), 0.0f);
        logMed_.assign(static_cast<size_t>(numBins), 0.0f);
        resid_.assign(static_cast<size_t>(numBins), 0.0f);
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.shimmerEnabled) return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.startHz, p.endHz, k0, k1);
        const int bandLen = k1 - k0 + 1;
        if (bandLen < 8) return;

        // Band-local Wiener spectral flatness
        double sumLogP = 0.0;
        double sumP = 0.0;
        for (int i = 0; i < bandLen; ++i) {
            const float m = ctx.magMono[k0 + i];
            const float pw = m * m + kEps;
            sumLogP += std::log(static_cast<double>(pw));
            sumP += static_cast<double>(pw);
            logMag_[static_cast<size_t>(i)] = std::log(m + kEps);
        }
        const float invN = 1.0f / static_cast<float>(bandLen);
        const float flatSh = static_cast<float>(std::exp(sumLogP * invN) / (sumP * invN + kEps));
        const float wNoiseSh = clampf((flatSh - p.flatStart) / std::max(1.0e-6f, p.flatEnd - p.flatStart), 0.0f, 1.0f);

        medianFilter1D(logMag_.data(), logMed_.data(), bandLen, p.freqMedBins);

        int excCount = 0;
        for (int i = 0; i < bandLen; ++i) {
            const float r = (logMag_[static_cast<size_t>(i)] - logMed_[static_cast<size_t>(i)]) * k20OverLn10;
            resid_[static_cast<size_t>(i)] = r;
            if (r > p.thrDb) ++excCount;
        }
        const float dens = static_cast<float>(excCount) * invN;
        const float wNarrow = 1.0f - clampf((dens - p.densityLo) / std::max(1.0e-6f, p.densityHi - p.densityLo), 0.0f, 1.0f);

        const float depthBase = wNoiseSh * ctx.wNontrans * wNarrow;
        const float thrLin = p.thrDb * kLn10Over20;
        const float thrSafe = std::max(1.0e-6f, p.thrDb);

        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const float r = resid_[static_cast<size_t>(i)];
            const float conf = clampf((r - p.thrDb) / thrSafe, 0.0f, 1.0f);
            ctx.maxArtifactConf = std::max(ctx.maxArtifactConf, conf);

            const float wEdge = edgeTaperWeight(ctx.freqs[k], p.startHz, p.endHz, p.edgeHz);
            const float hpssScale = (ctx.hpss != nullptr)
                ? ctx.hpss->depthScale(k, p.hpss, p.hpssHarmonicOnly, p.hpssProtectPerc)
                : 1.0f;
            const float depth = depthBase * wEdge * hpssScale;

            float gEff = 1.0f;
            if (p.magnitudeInpaint) {
                const float origMag = ctx.magMono[k];
                const float targetMag = std::min(origMag, std::exp(logMed_[static_cast<size_t>(i)] + thrLin));
                const float rd = clampf(depth * conf, 0.0f, 1.0f);
                const float newMag = (1.0f - rd) * origMag + rd * targetMag;
                gEff = newMag / (origMag + kEps);
            } else {
                const float attDb = (r > p.thrDb) ? (p.slope * (r - p.thrDb)) : 0.0f;
                const float g = dbToLin(-attDb);
                gEff = 1.0f - depth * (1.0f - g);
            }
            ctx.gTotal[k] *= clampf(gEff, 0.0f, 1.0f);
        }
    }

private:
    std::vector<float> logMag_, logMed_, resid_;
};

// ============================================================================
// Stage 5: Gain Application + Psychoacoustic Floor + Mid/Side (stages/gain.py)
// ============================================================================
class GainApplicationStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        const float capDb = p.nuclearMode ? 48.0f : std::max(0.0f, p.totalAttCapDb);
        const float gMinCap = dbToLin(-capDb);
        const bool msOn = p.msProcess && ctx.numCh >= 2;
        const float sScale = clampf(p.msSideScale, 0.0f, 1.0f);

        for (int k = 0; k < ctx.numBins; ++k) {
            float g = ctx.gTotal[k];
            if (g < 0.999999f) {
                g = std::max(g, gMinCap);
                // Enforce psychoacoustic masking floor
                const float gMaskMin = std::min(1.0f, std::sqrt(ctx.maskPsd[k] / (ctx.psd[k] + kEps)));
                g = std::max(g, gMaskMin);
                ctx.gTotal[k] = g;
            } else {
                ctx.gTotal[k] = 1.0f;
                ctx.zL[k] = ctx.zOrigL[k];
                if (ctx.numCh >= 2) ctx.zR[k] = ctx.zOrigR[k];
                continue;
            }

            if (msOn) {
                const auto l = ctx.zOrigL[k];
                const auto r = ctx.zOrigR[k];
                const auto mid = 0.5f * (l + r);
                const auto side = 0.5f * (l - r);

                const float phiMid = std::arg(mid + std::complex<float>(kEps, 0.0f));
                const float phiSide = std::arg(side + std::complex<float>(kEps, 0.0f));
                const float phaseDiff = phiSide - phiMid;

                const auto midNew = mid * g;
                const float gSide = 1.0f - (1.0f - g) * sScale;
                const float sideMagNew = std::abs(side) * gSide;
                const float newSidePhi = std::arg(midNew + std::complex<float>(kEps, 0.0f)) + phaseDiff;
                const auto sideNew = std::polar(sideMagNew, newSidePhi);

                ctx.zL[k] = midNew + sideNew;
                ctx.zR[k] = midNew - sideNew;
            } else {
                ctx.zL[k] = ctx.zOrigL[k] * g;
                if (ctx.numCh >= 2) ctx.zR[k] = ctx.zOrigR[k] * g;
            }
        }
    }
};

// ============================================================================
// Stage 7: Noise Resynthesis / De-Crystallize (stages/noise_resynth.py)
// ============================================================================
class NoiseResynthStageRT {
public:
    void prepare(int numBins) {
        logMag_.assign(static_cast<size_t>(numBins), 0.0f);
        logMed_.assign(static_cast<size_t>(numBins), 0.0f);
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        const float nr = clampf(p.noiseResynth, 0.0f, 1.0f);
        if (nr <= 1.0e-6f) return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.startHz, p.endHz, k0, k1);
        const int bandLen = k1 - k0 + 1;
        if (bandLen < 8) return;

        double sumLogP = 0.0, sumP = 0.0;
        for (int i = 0; i < bandLen; ++i) {
            const float m = ctx.magMono[k0 + i];
            const float pw = m * m + kEps;
            sumLogP += std::log(static_cast<double>(pw));
            sumP += static_cast<double>(pw);
            logMag_[static_cast<size_t>(i)] = std::log(m + kEps);
        }
        const float invN = 1.0f / static_cast<float>(bandLen);
        const float flatSh = static_cast<float>(std::exp(sumLogP * invN) / (sumP * invN + kEps));
        const float wNoiseSh = clampf((flatSh - p.flatStart) / std::max(1.0e-6f, p.flatEnd - p.flatStart), 0.0f, 1.0f);

        medianFilter1D(logMag_.data(), logMed_.data(), bandLen, p.freqMedBins);
        int excCount = 0;
        for (int i = 0; i < bandLen; ++i) {
            const float r = (logMag_[static_cast<size_t>(i)] - logMed_[static_cast<size_t>(i)]) * k20OverLn10;
            if (r > p.thrDb) ++excCount;
        }
        const float dens = static_cast<float>(excCount) * invN;
        const float wNarrow = 1.0f - clampf((dens - p.densityLo) / std::max(1.0e-6f, p.densityHi - p.densityLo), 0.0f, 1.0f);

        const float depthBase = nr * wNoiseSh * ctx.wNontrans * wNarrow;
        const float sideScale = p.msProcess ? clampf(p.msSideScale, 0.0f, 1.0f) : 1.0f;

        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const float wEdge = edgeTaperWeight(ctx.freqs[k], p.startHz, p.endHz, p.edgeHz);
            const float hpssScale = (ctx.hpss != nullptr)
                ? ctx.hpss->depthScale(k, p.hpss, p.hpssHarmonicOnly, p.hpssProtectPerc)
                : 1.0f;
            const float dL = clampf(depthBase * wEdge * hpssScale, 0.0f, 1.0f);
            if (dL <= 1.0e-6f) continue;

            const float phi = ctx.rng->uniformAngle();
            const std::complex<float> zph(std::cos(phi), std::sin(phi));

            ctx.zL[k] = (1.0f - dL) * ctx.zL[k] + dL * (std::abs(ctx.zL[k]) * zph);
            if (ctx.numCh >= 2) {
                const float dR = dL * sideScale;
                ctx.zR[k] = (1.0f - dR) * ctx.zR[k] + dR * (std::abs(ctx.zR[k]) * zph);
            }
        }
    }

private:
    std::vector<float> logMag_, logMed_;
};

// ============================================================================
// Stage 8: Phase Blur (stages/phase_blur.py)
// ============================================================================
class PhaseBlurStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        const float pbAmt = clampf(p.phaseBlur, 0.0f, 1.0f);
        if (pbAmt <= 1.0e-6f) return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.pbStartHz, p.pbEndHz, k0, k1);
        if (k1 < k0) return;

        for (int k = k0; k <= k1; ++k) {
            float m = pbAmt;
            if (p.pbHarmonicOnly && ctx.hpss != nullptr)
                m *= ctx.hpss->harmonicMask(k);
            if (m <= 1.0e-6f) continue;

            const float phi = ctx.rng->uniformAngle();
            const std::complex<float> zph(std::cos(phi), std::sin(phi));
            ctx.zL[k] = (1.0f - m) * ctx.zL[k] + m * (std::abs(ctx.zL[k]) * zph);
            if (ctx.numCh >= 2)
                ctx.zR[k] = (1.0f - m) * ctx.zR[k] + m * (std::abs(ctx.zR[k]) * zph);
        }
    }
};

// ============================================================================
// Stage 9: Swish Phase Repair (stages/swish.py + hpss.py + measurements.py)
// Real-time causal phase instability detector + weighted time/freq phasor smoothing
// ============================================================================
class SwishRepairStageRT {
public:
    static constexpr int kMaxTimeWin = 15;

    void prepare(int numBins) {
        numBins_ = numBins;
        prevUnitMono_.assign(static_cast<size_t>(numBins), {1.0f, 0.0f});
        ringL_.assign(static_cast<size_t>(kMaxTimeWin * numBins), {0.0f, 0.0f});
        ringR_.assign(static_cast<size_t>(kMaxTimeWin * numBins), {0.0f, 0.0f});
        ringW_.assign(static_cast<size_t>(kMaxTimeWin * numBins), 0.0f);
        rawInstab_.assign(static_cast<size_t>(numBins), 0.0f);
        sortedTmp_.assign(static_cast<size_t>(numBins), 0.0f);
        unitL_.assign(static_cast<size_t>(numBins), {1.0f, 0.0f});
        unitR_.assign(static_cast<size_t>(numBins), {1.0f, 0.0f});
        reset();
    }

    void reset() noexcept {
        std::fill(prevUnitMono_.begin(), prevUnitMono_.end(), std::complex<float>{1.0f, 0.0f});
        std::fill(ringL_.begin(), ringL_.end(), std::complex<float>{0.0f, 0.0f});
        std::fill(ringR_.begin(), ringR_.end(), std::complex<float>{0.0f, 0.0f});
        std::fill(ringW_.begin(), ringW_.end(), 0.0f);
        writePos_ = 0;
        framesFilled_ = 0;
        hasPrev_ = false;
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        // Always update ring history lightly if swish is active
        const float strength = clampf(p.swishRepair, 0.0f, 1.0f);
        if (strength <= 1.0e-6f) {
            hasPrev_ = false;
            return;
        }

        int k0 = 0, k1 = -1;
        ctx.binRange(p.swishStartHz, p.swishEndHz, k0, k1);
        const int bandLen = k1 - k0 + 1;
        if (bandLen < 4) return;

        // 1. Push unit phasors & weights into causal time ring buffer
        const int slot = writePos_;
        for (int k = k0; k <= k1; ++k) {
            const float mL = std::abs(ctx.zL[k]);
            const auto uL = ctx.zL[k] / (mL + kEps);
            const float w = ctx.magMono[k];
            ringL_[static_cast<size_t>(slot * numBins_ + k)] = uL * (w * mL);
            unitL_[static_cast<size_t>(k)] = uL;

            if (ctx.numCh >= 2) {
                const float mR = std::abs(ctx.zR[k]);
                const auto uR = ctx.zR[k] / (mR + kEps);
                ringR_[static_cast<size_t>(slot * numBins_ + k)] = uR * (w * mR);
                unitR_[static_cast<size_t>(k)] = uR;
            }
            ringW_[static_cast<size_t>(slot * numBins_ + k)] = w * std::max(mL, ctx.numCh >= 2 ? std::abs(ctx.zR[k]) : mL);
        }
        writePos_ = (writePos_ + 1) % kMaxTimeWin;
        if (framesFilled_ < kMaxTimeWin) ++framesFilled_;

        // 2. Compute phase instability map (inter-frame + 0.65 * inter-bin)
        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const auto zm = (ctx.numCh >= 2) ? 0.5f * (ctx.zL[k] + ctx.zR[k]) : ctx.zL[k];
            const auto um = zm / (std::abs(zm) + kEps);

            float dphiT = 0.0f;
            if (hasPrev_)
                dphiT = std::abs(std::arg(um * std::conj(prevUnitMono_[static_cast<size_t>(k)])));

            float dphiF = 0.0f;
            if (i > 0) {
                const auto zPrev = (ctx.numCh >= 2) ? 0.5f * (ctx.zL[k - 1] + ctx.zR[k - 1]) : ctx.zL[k - 1];
                const auto uPrev = zPrev / (std::abs(zPrev) + kEps);
                dphiF = std::abs(std::arg(um * std::conj(uPrev)));
            }

            rawInstab_[static_cast<size_t>(i)] = dphiT + 0.65f * dphiF;
            sortedTmp_[static_cast<size_t>(i)] = rawInstab_[static_cast<size_t>(i)];
            prevUnitMono_[static_cast<size_t>(k)] = um;
        }
        hasPrev_ = true;

        // Normalize by band IQR (p25..p75, span >= 0.04) — matches _phase_instability_map
        const int idx25 = bandLen / 4;
        const int idx75 = (3 * bandLen) / 4;
        std::nth_element(sortedTmp_.begin(), sortedTmp_.begin() + idx25, sortedTmp_.begin() + bandLen);
        const float p25 = sortedTmp_[static_cast<size_t>(idx25)];
        std::nth_element(sortedTmp_.begin(), sortedTmp_.begin() + idx75, sortedTmp_.begin() + bandLen);
        const float p75 = sortedTmp_[static_cast<size_t>(idx75)];
        const float span = std::max(p75 - p25, 0.04f);

        const float wProt = 1.0f - clampf(p.swishTransProtect, 0.0f, 1.0f) * ctx.wTrans;
        const float hProt = clampf(p.swishHarmProtect, 0.0f, 1.0f);
        const float tAmt = clampf(p.swishTimeAmt, 0.0f, 1.0f);
        const float fAmt = clampf(p.swishFreqAmt, 0.0f, 1.0f);
        const int tWin = std::clamp(p.swishTimeWin, 3, std::min(kMaxTimeWin, std::max(3, framesFilled_)));
        const int fHalf = std::clamp(p.swishFreqWin, 3, 15) / 2;

        // 3. Inter-frame causal phasor smoothing
        if (tAmt > 1.0e-6f) {
            for (int i = 0; i < bandLen; ++i) {
                const int k = k0 + i;
                const float instab = clampf((rawInstab_[static_cast<size_t>(i)] - p25) / span, 0.0f, 1.0f);
                const float mh = (ctx.hpss != nullptr) ? ctx.hpss->harmonicMask(k) : 1.0f;
                const float depth = strength * instab * wProt * mh * (1.0f - hProt * mh);
                const float blend = tAmt * depth;
                if (blend <= 1.0e-6f) continue;

                std::complex<float> sumL{0.0f, 0.0f}, sumR{0.0f, 0.0f};
                float sumW = kEps;
                for (int t = 0; t < tWin; ++t) {
                    const int sIdx = (writePos_ - 1 - t + kMaxTimeWin) % kMaxTimeWin;
                    const size_t off = static_cast<size_t>(sIdx * numBins_ + k);
                    sumL += ringL_[off];
                    if (ctx.numCh >= 2) sumR += ringR_[off];
                    sumW += ringW_[off];
                }
                auto uTL = sumL / sumW;
                uTL /= (std::abs(uTL) + kEps);
                unitL_[static_cast<size_t>(k)] = (1.0f - blend) * unitL_[static_cast<size_t>(k)] + blend * uTL;
                unitL_[static_cast<size_t>(k)] /= (std::abs(unitL_[static_cast<size_t>(k)]) + kEps);

                if (ctx.numCh >= 2) {
                    auto uTR = sumR / sumW;
                    uTR /= (std::abs(uTR) + kEps);
                    unitR_[static_cast<size_t>(k)] = (1.0f - blend) * unitR_[static_cast<size_t>(k)] + blend * uTR;
                    unitR_[static_cast<size_t>(k)] /= (std::abs(unitR_[static_cast<size_t>(k)]) + kEps);
                }
            }
        }

        // 4. Inter-bin frequency phasor smoothing + re-apply exact magnitudes
        for (int i = 0; i < bandLen; ++i) {
            const int k = k0 + i;
            const float instab = clampf((rawInstab_[static_cast<size_t>(i)] - p25) / span, 0.0f, 1.0f);
            const float mh = (ctx.hpss != nullptr) ? ctx.hpss->harmonicMask(k) : 1.0f;
            const float depth = strength * instab * wProt * mh * (1.0f - hProt * mh);

            auto uFinalL = unitL_[static_cast<size_t>(k)];
            auto uFinalR = unitR_[static_cast<size_t>(k)];

            if (fAmt > 1.0e-6f && depth > 1.0e-6f) {
                std::complex<float> accL{0.0f, 0.0f}, accR{0.0f, 0.0f};
                float accW = kEps;
                for (int df = -fHalf; df <= fHalf; ++df) {
                    const int kn = std::clamp(k + df, k0, k1);
                    const float w = ctx.magMono[kn] * std::abs(ctx.zL[kn]);
                    accL += unitL_[static_cast<size_t>(kn)] * w;
                    if (ctx.numCh >= 2) accR += unitR_[static_cast<size_t>(kn)] * w;
                    accW += w;
                }
                const float blend = fAmt * depth;
                auto uFL = accL / accW;
                uFL /= (std::abs(uFL) + kEps);
                uFinalL = (1.0f - blend) * uFinalL + blend * uFL;
                uFinalL /= (std::abs(uFinalL) + kEps);

                if (ctx.numCh >= 2) {
                    auto uFR = accR / accW;
                    uFR /= (std::abs(uFR) + kEps);
                    uFinalR = (1.0f - blend) * uFinalR + blend * uFR;
                    uFinalR /= (std::abs(uFinalR) + kEps);
                }
            }

            ctx.zL[k] = std::abs(ctx.zL[k]) * uFinalL;
            if (ctx.numCh >= 2)
                ctx.zR[k] = std::abs(ctx.zR[k]) * uFinalR;
        }
    }

private:
    int numBins_ = 0;
    int writePos_ = 0;
    int framesFilled_ = 0;
    bool hasPrev_ = false;
    std::vector<std::complex<float>> prevUnitMono_;
    std::vector<std::complex<float>> ringL_, ringR_;
    std::vector<float> ringW_, rawInstab_, sortedTmp_;
    std::vector<std::complex<float>> unitL_, unitR_;
};

// ============================================================================
// Stage 10: HF Stereo Decorrelation (stages/decorrelation.py)
// ============================================================================
class HfDecorrelationStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        const float amount = clampf(p.hfDecorrelate, 0.0f, 1.0f);
        if (amount <= 1.0e-6f || ctx.numCh < 2) return;

        int k0 = 0, k1 = -1;
        ctx.binRange(p.hfDecStartHz, p.hfDecEndHz, k0, k1);
        if (k1 < k0) return;

        for (int k = k0; k <= k1; ++k) {
            const auto l = ctx.zL[k];
            const auto r = ctx.zR[k];
            const auto mid = 0.5f * (l + r);
            const auto side = 0.5f * (l - r);

            const float denom = std::abs(l) * std::abs(r) + kEps;
            const float coh = clampf(std::real(l * std::conj(r)) / denom, -1.0f, 1.0f);
            const float cohExcess = clampf((coh - 0.25f) / 0.65f, 0.0f, 1.0f);
            const float depth = amount * cohExcess;
            if (depth <= 1.0e-6f) continue;

            const float sideMag = std::abs(side);
            const float midPhi = std::arg(mid + std::complex<float>(kEps, 0.0f));
            const float phiRand = ctx.rng->uniformAngle();
            const float phiTarget = 0.55f * phiRand + 0.45f * midPhi;
            const auto sideNew = std::polar(sideMag, phiTarget);

            const auto sideBlend = (1.0f - depth) * side + depth * sideNew;
            ctx.zL[k] = mid + sideBlend;
            ctx.zR[k] = mid - sideBlend;
        }
    }
};

// ============================================================================
// Stage 11: Sound Goodizer — Low-End Mono Bass & Boom Tighten (stages/low_end.py)
// ============================================================================
class LowEndStageRT {
public:
    void prepare(int numBins, double sr, int hop) {
        numBins_ = numBins;
        alphaMag_ = frameCoeff(hop, sr, 400.0f);
        emaMag_.assign(static_cast<size_t>(numBins), 0.0f);
        reset();
    }

    void reset() noexcept {
        std::fill(emaMag_.begin(), emaMag_.end(), 0.0f);
        currDecay_ = 0.0f;
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.enhance) return;
        const bool doMono = p.bassMono && ctx.numCh >= 2;
        const float tightStr = clampf(p.bassTighten, 0.0f, 1.0f);
        if (!doMono && tightStr <= 1.0e-6f) return;

        // Track EMA magnitude for harmonic presence estimation
        const float oneMinusA = 1.0f - alphaMag_;
        const int maxTrackBin = std::min(ctx.numBins - 1, 64);
        for (int k = 0; k <= maxTrackBin; ++k)
            emaMag_[static_cast<size_t>(k)] = alphaMag_ * emaMag_[static_cast<size_t>(k)] + oneMinusA * ctx.magMono[k];

        if (doMono) {
            const float monoHz = std::max(20.0f, p.bassMonoHz);
            int k0 = 0, k1 = -1;
            ctx.binRange(0.0f, monoHz * 1.5f, k0, k1);
            for (int k = k0; k <= k1; ++k) {
                const auto l = ctx.zL[k];
                const auto r = ctx.zR[k];
                const auto mid = 0.5f * (l + r);
                const auto side = 0.5f * (l - r);
                const float ratio = clampf(ctx.freqs[k] / monoHz, 0.0f, 1.0f);
                const float sideScale = ratio * ratio;
                const auto sideNew = side * sideScale;
                ctx.zL[k] = mid + sideNew;
                ctx.zR[k] = mid - sideNew;
            }
        }

        if (tightStr > 1.0e-6f) {
            if (ctx.wTrans > 0.3f)
                currDecay_ = ctx.wTrans;
            else
                currDecay_ *= 0.85f;

            const float overhangTail = clampf(currDecay_ - ctx.wTrans, 0.0f, 1.0f);

            int b0 = 0, b1 = -1;
            ctx.binRange(40.0f, 180.0f, b0, b1);
            for (int k = b0; k <= b1; ++k) {
                float harmMask = 0.0f;
                const int harm2k = 2 * k;
                if (harm2k < ctx.numBins) {
                    const float m1 = (k <= maxTrackBin) ? emaMag_[static_cast<size_t>(k)] : ctx.magMono[k];
                    const float m2 = (harm2k <= maxTrackBin) ? emaMag_[static_cast<size_t>(harm2k)] : ctx.magMono[harm2k];
                    const float ratio = m2 / (m1 + kEps);
                    harmMask = clampf(ratio * 2.5f, 0.0f, 1.0f);
                }
                const float isolatedBoom = (1.0f - harmMask) * overhangTail;
                const float att = clampf(1.0f - 0.40f * tightStr * (isolatedBoom * ctx.wNontrans), 0.55f, 1.0f);
                ctx.zL[k] *= att;
                if (ctx.numCh >= 2) ctx.zR[k] *= att;
            }
        }
        ctx.refreshMagAndPsd();
    }

private:
    int numBins_ = 0;
    float alphaMag_ = 0.97f;
    float currDecay_ = 0.0f;
    std::vector<float> emaMag_;
};

// ============================================================================
// Stage 12: Sound Goodizer — 5-Band Perceptual Tonal Balance (stages/tonal_balance.py)
// ============================================================================
class TonalBalanceStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.enhance || p.tonalBalance <= 1.0e-6f)
            return;

        const float strVal = clampf(p.tonalBalance, 0.0f, 1.0f);
        struct Band { float centerHz; float qOct; float db; };
        const std::array<Band, 5> bands{{
            {120.0f,   1.2f, p.tbLowDb},
            {400.0f,   1.0f, p.tbLowMidDb},
            {1500.0f,  1.0f, p.tbMidDb},
            {4500.0f,  0.9f, p.tbPresenceDb},
            {12000.0f, 0.8f, p.tbAirDb},
        }};

        bool anyActive = false;
        for (const auto& b : bands)
            if (std::abs(b.db) > 1.0e-3f) anyActive = true;
        if (!anyActive) return;

        for (int k = 0; k < ctx.numBins; ++k) {
            const float logF = std::log10(std::max(20.0f, ctx.freqs[k]));
            float gainDb = 0.0f;
            for (const auto& b : bands) {
                if (std::abs(b.db) <= 1.0e-3f) continue;
                const float logC = std::log10(b.centerHz);
                const float sigma = std::max(0.05f, b.qOct * 0.301f);
                const float diff = (logF - logC) / sigma;
                gainDb += std::exp(-0.5f * diff * diff) * (b.db * strVal);
            }
            gainDb = clampf(gainDb, -6.0f, 6.0f);
            if (ctx.eqCurveDb != nullptr)
                ctx.eqCurveDb[k] += gainDb;
            const float gLin = dbToLin(gainDb);
            ctx.zL[k] *= gLin;
            if (ctx.numCh >= 2) ctx.zR[k] *= gLin;
        }
        ctx.refreshMagAndPsd();
    }
};

// ============================================================================
// Stage 13: Sound Goodizer — Transient & Microdynamic Punch (stages/transient_punch.py)
// ============================================================================
class TransientPunchStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.enhance || p.transientPunch <= 1.0e-6f || p.punchAttackBoostDb <= 1.0e-3f)
            return;

        const float strVal = clampf(p.transientPunch, 0.0f, 1.0f);
        const float maxBoost = dbToLin(std::min(6.0f, p.punchAttackBoostDb * strVal));
        const float gainHeadroom = maxBoost - 1.0f;
        const float pLow = clampf(p.punchLow, 0.0f, 1.0f);
        const float pHigh = clampf(p.punchHigh, 0.0f, 1.0f);

        for (int k = 0; k < ctx.numBins; ++k) {
            const float f = ctx.freqs[k];
            float wf = 0.3f;
            if (f >= 40.0f && f <= 250.0f) wf = pLow;
            else if (f >= 2000.0f && f <= 10000.0f) wf = pHigh;
            const float gBoost = clampf(1.0f + gainHeadroom * (wf * ctx.wTrans), 1.0f, 2.0f);
            ctx.zL[k] *= gBoost;
            if (ctx.numCh >= 2) ctx.zR[k] *= gBoost;
        }
        ctx.refreshMagAndPsd();
    }
};

// ============================================================================
// Stage 14: Sound Goodizer — Translation-Safe Stereo Width (stages/stereo_translation.py)
// ============================================================================
class StereoTranslationStageRT {
public:
    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.enhance || ctx.numCh < 2) return;
        if (std::abs(p.stereoWidth - 1.0f) <= 1.0e-3f && !p.stereoSafeMono)
            return;

        const float widthTarget = clampf(p.stereoWidth, 0.5f, 1.6f);
        for (int k = 0; k < ctx.numBins; ++k) {
            const auto l = ctx.zL[k];
            const auto r = ctx.zR[k];
            const auto mid = 0.5f * (l + r);
            const auto side = 0.5f * (l - r);

            float sGain = widthTarget;
            if (p.stereoSafeMono) {
                const float denom = std::abs(l) * std::abs(r) + kEps;
                const float cosDphi = std::real(l * std::conj(r)) / denom;
                if (cosDphi < 0.0f)
                    sGain = clampf(1.0f + cosDphi, 0.2f, 1.0f);
            }

            const auto sideNew = side * sGain;
            ctx.zL[k] = mid + sideNew;
            ctx.zR[k] = mid - sideNew;
        }
        ctx.refreshMagAndPsd();
    }
};

// ============================================================================
// Stage 15: Sound Goodizer — Musical Harmonic Overtone Enhancement (stages/harmonic_enhance.py)
// ============================================================================
class HarmonicEnhanceStageRT {
public:
    void prepare(int numBins) {
        magTmp_.assign(static_cast<size_t>(numBins), 0.0f);
        phiTmp_.assign(static_cast<size_t>(numBins), 0.0f);
    }

    void process(FrameContext& ctx, const EngineParams& p) noexcept {
        if (!p.enhance) return;
        const float strVal = clampf(p.harmonicEnhance, 0.0f, 0.5f);
        if (strVal <= 1.0e-6f) return;

        const float startHz = std::max(1000.0f, p.harmonicStartHz);
        const float maxHz = static_cast<float>(ctx.sr) * 0.48f;
        const float minSrcHz = startHz * 0.25f;

        int kSrcMin = 1;
        while (kSrcMin < ctx.numBins && ctx.freqs[kSrcMin] < minSrcHz) ++kSrcMin;
        int kSrcMax = kSrcMin;
        while (kSrcMax < ctx.numBins && ctx.freqs[kSrcMax] <= startHz) ++kSrcMax;
        if (kSrcMax <= kSrcMin + 2) return;

        const float transScale = 1.0f - 0.5f * ctx.wTrans;
        constexpr int orders[3] = {2, 3, 4};
        constexpr float alphas[3] = {0.45f, 0.22f, 0.10f};
        const float normDenom = std::max(3000.0f, startHz);

        auto processChannel = [&](std::complex<float>* z) noexcept {
            // Snapshot source magnitudes/phases so additions don't feedback into peak detection
            for (int k = kSrcMin; k < kSrcMax; ++k) {
                magTmp_[static_cast<size_t>(k)] = std::abs(z[k]);
                phiTmp_[static_cast<size_t>(k)] = std::arg(z[k]);
            }

            for (int k = kSrcMin + 1; k < kSrcMax - 1; ++k) {
                const float mCur = magTmp_[static_cast<size_t>(k)];
                if (mCur < 1.0e-5f) continue;
                if (mCur > magTmp_[static_cast<size_t>(k - 1)] && mCur > magTmp_[static_cast<size_t>(k + 1)]) {
                    const float fSrc = ctx.freqs[k];
                    const float phiSrc = phiTmp_[static_cast<size_t>(k)];

                    for (int o = 0; o < 3; ++o) {
                        const int nOrd = orders[o];
                        const float fTarget = static_cast<float>(nOrd) * fSrc;
                        if (fTarget < startHz || fTarget > maxHz) continue;
                        const int kTarget = nOrd * k;
                        if (kTarget <= 1 || kTarget >= ctx.numBins - 1) continue;

                        const float normDist = (fTarget - startHz) / normDenom;
                        const float taper = std::exp(-0.5f * normDist * normDist);
                        const float amp = strVal * alphas[o] * mCur * taper * transScale;
                        const float phi = static_cast<float>(nOrd) * phiSrc;
                        const std::complex<float> dZ(amp * std::cos(phi), amp * std::sin(phi));

                        // Left-aligned periodic Hann main lobe in frequency domain is [-0.25, +0.50, -0.25]
                        // so the synthesized overtone peaks cleanly at the center of the synthesis window.
                        z[kTarget - 1] -= 0.25f * dZ;
                        z[kTarget]     += 0.50f * dZ;
                        z[kTarget + 1] -= 0.25f * dZ;
                    }
                }
            }
        };

        processChannel(ctx.zL);
        if (ctx.numCh >= 2) processChannel(ctx.zR);
        ctx.refreshMagAndPsd();
    }

private:
    std::vector<float> magTmp_, phiTmp_;
};

} // namespace deshimmer::dsp
