#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace deshimmer::dsp {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kEps = 1.0e-12f;
inline constexpr float kLn10Over20 = 0.11512925464970228420f;
inline constexpr float k20OverLn10 = 8.68588963806503655302f;
inline constexpr float k10OverLn10 = 4.34294481903251827651f;

inline float dbToLin(float db) noexcept {
    return std::pow(10.0f, db * 0.05f);
}

inline float dbToPow(float db) noexcept {
    return std::pow(10.0f, db * 0.1f);
}

inline float linToDb(float x, float eps = kEps) noexcept {
    return 20.0f * std::log10(std::max(x, 0.0f) + eps);
}

inline float powToDb(float p, float eps = kEps) noexcept {
    return 10.0f * std::log10(std::max(p, 0.0f) + eps);
}

inline float frameCoeff(int hop, double sr, float ms) noexcept {
    const double tau = std::max(1.0e-4, static_cast<double>(ms) * 0.001);
    return static_cast<float>(std::exp(-static_cast<double>(hop) / (sr * tau)));
}

inline float sampleCoeff(double sr, float ms) noexcept {
    const double tau = std::max(1.0e-5, static_cast<double>(ms) * 0.001);
    return static_cast<float>(std::exp(-1.0 / (sr * tau)));
}

inline float sanitize(float v) noexcept {
    return std::isfinite(v) ? v : 0.0f;
}

inline float clampf(float x, float lo, float hi) noexcept {
    return std::max(lo, std::min(hi, x));
}

// ============================================================================
// Fast Lock-Free Audio-Thread PRNG (xoshiro128+)
// ============================================================================
class FastRng {
public:
    explicit FastRng(uint64_t seed = 0xDE54144EULL) noexcept { reseed(seed); }

    void reseed(uint64_t seed) noexcept {
        uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 4; ++i) {
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            s_[i] = static_cast<uint32_t>(z ^ (z >> 31));
        }
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0)
            s_[0] = 1u;
    }

    uint32_t nextU32() noexcept {
        const uint32_t result = s_[0] + s_[3];
        const uint32_t t = s_[1] << 9;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = (s_[3] << 11) | (s_[3] >> 21);
        return result;
    }

    float uniform01() noexcept {
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }

    float uniformAngle() noexcept {
        return uniform01() * kTwoPi;
    }

private:
    uint32_t s_[4]{1, 2, 3, 4};
};

// ============================================================================
// Fast Small-Array Median (stack-based, zero allocations)
// ============================================================================
template <int MaxN = 128>
inline float smallMedian(const float* data, int n) noexcept {
    if (n <= 0) return 0.0f;
    if (n == 1) return data[0];
    const int count = std::min(n, MaxN);
    std::array<float, MaxN> tmp;
    for (int i = 0; i < count; ++i)
        tmp[static_cast<size_t>(i)] = data[i];
    const int mid = count / 2;
    std::nth_element(tmp.begin(), tmp.begin() + mid, tmp.begin() + count);
    if ((count & 1) == 1)
        return tmp[static_cast<size_t>(mid)];
    const float upper = tmp[static_cast<size_t>(mid)];
    const float lower = *std::max_element(tmp.begin(), tmp.begin() + mid);
    return 0.5f * (lower + upper);
}

// ============================================================================
// 1D Median Filter over a slice [lo..hi] with nearest-edge clamping
// ============================================================================
inline void medianFilter1D(const float* src, float* dst, int n, int winSize) noexcept {
    if (n <= 0) return;
    int k = std::max(1, winSize);
    if ((k & 1) == 0) ++k;
    k = std::min(k, 127);
    const int half = k / 2;
    std::array<float, 128> buf;
    for (int i = 0; i < n; ++i) {
        for (int j = -half; j <= half; ++j) {
            const int idx = std::max(0, std::min(n - 1, i + j));
            buf[static_cast<size_t>(j + half)] = src[idx];
        }
        dst[i] = smallMedian<128>(buf.data(), k);
    }
}

// ============================================================================
// 1D Uniform Box Filter with nearest-edge clamping (matches scipy uniform_filter1d)
// ============================================================================
inline void uniformFilter1D(const float* src, float* dst, int n, int winSize) noexcept {
    if (n <= 0) return;
    const int k = std::max(1, winSize);
    if (k == 1) {
        std::copy(src, src + n, dst);
        return;
    }
    const int left = k / 2;
    const int right = k - 1 - left;
    const float invK = 1.0f / static_cast<float>(k);
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int j = -left; j <= right; ++j) {
            const int idx = std::max(0, std::min(n - 1, i + j));
            acc += src[idx];
        }
        dst[i] = acc * invK;
    }
}

// ============================================================================
// Cosine Edge Taper (exact match to utils.py::_edge_taper)
// ============================================================================
inline float edgeTaperWeight(float freq, float startHz, float endHz, float edgeHz) noexcept {
    const float edge = std::max(0.0f, edgeHz);
    if (edge <= 0.0f) return 1.0f;
    float w = 1.0f;
    if (freq < startHz + edge) {
        const float rel = clampf((freq - startHz) / edge, 0.0f, 1.0f);
        w = 0.5f - 0.5f * std::cos(kPi * rel);
    }
    if (freq > endHz - edge) {
        const float rel = clampf((endHz - freq) / edge, 0.0f, 1.0f);
        w = std::min(w, 0.5f - 0.5f * std::cos(kPi * rel));
    }
    return w;
}

// ============================================================================
// Transposed Direct Form II Biquad Filter (double precision state)
// ============================================================================
struct Biquad {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void reset() noexcept { z1 = 0.0; z2 = 0.0; }

    void setBypass() noexcept {
        b0 = 1.0; b1 = 0.0; b2 = 0.0; a1 = 0.0; a2 = 0.0;
    }

    void setLowPass2(double sr, double freqHz, double q = 0.7071067811865476) noexcept {
        const double fc = std::clamp(freqHz, 10.0, sr * 0.495);
        const double w0 = 2.0 * 3.14159265358979323846 * fc / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double a0 = 1.0 + alpha;
        b0 = ((1.0 - cw) * 0.5) / a0;
        b1 = (1.0 - cw) / a0;
        b2 = ((1.0 - cw) * 0.5) / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha) / a0;
    }

    void setHighPass2(double sr, double freqHz, double q = 0.7071067811865476) noexcept {
        const double fc = std::clamp(freqHz, 10.0, sr * 0.495);
        const double w0 = 2.0 * 3.14159265358979323846 * fc / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double a0 = 1.0 + alpha;
        b0 = ((1.0 + cw) * 0.5) / a0;
        b1 = -(1.0 + cw) / a0;
        b2 = ((1.0 + cw) * 0.5) / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha) / a0;
    }

    void setLowPass1(double sr, double freqHz) noexcept {
        const double fc = std::clamp(freqHz, 10.0, sr * 0.495);
        const double k = std::tan(3.14159265358979323846 * fc / sr);
        const double norm = 1.0 / (1.0 + k);
        b0 = k * norm;
        b1 = k * norm;
        b2 = 0.0;
        a1 = (k - 1.0) * norm;
        a2 = 0.0;
    }

    void setHighShelf(double sr, double freqHz, double gainDb, double q = 0.7071067811865476) noexcept {
        const double fc = std::clamp(freqHz, 10.0, sr * 0.495);
        const double A = std::pow(10.0, gainDb / 40.0);
        const double w0 = 2.0 * 3.14159265358979323846 * fc / sr;
        const double cw = std::cos(w0);
        const double sw = std::sin(w0);
        const double alpha = sw / (2.0 * q);
        const double twoSqrtAAlpha = 2.0 * std::sqrt(A) * alpha;
        const double a0 = (A + 1.0) - (A - 1.0) * cw + twoSqrtAAlpha;
        b0 = (A * ((A + 1.0) + (A - 1.0) * cw + twoSqrtAAlpha)) / a0;
        b1 = (-2.0 * A * ((A - 1.0) + (A + 1.0) * cw)) / a0;
        b2 = (A * ((A + 1.0) + (A - 1.0) * cw - twoSqrtAAlpha)) / a0;
        a1 = (2.0 * ((A - 1.0) - (A + 1.0) * cw)) / a0;
        a2 = ((A + 1.0) - (A - 1.0) * cw - twoSqrtAAlpha) / a0;
    }

    inline float process(float x) noexcept {
        const double in = static_cast<double>(x);
        const double y = b0 * in + z1;
        z1 = b1 * in - a1 * y + z2;
        z2 = b2 * in - a2 * y;
        return static_cast<float>(y);
    }
};

// ============================================================================
// Sample-Accurate Circular Delay Line (for PDC Dry/Delta Alignment)
// ============================================================================
class DelayLine {
public:
    void prepare(int maxSamples) {
        size_ = 1;
        while (size_ < maxSamples + 16)
            size_ <<= 1;
        mask_ = size_ - 1;
        buf_.assign(static_cast<size_t>(size_), 0.0f);
        writePos_ = 0;
    }

    void reset() noexcept {
        std::fill(buf_.begin(), buf_.end(), 0.0f);
        writePos_ = 0;
    }

    inline void push(float x) noexcept {
        buf_[static_cast<size_t>(writePos_)] = x;
        writePos_ = (writePos_ + 1) & mask_;
    }

    // delaySamples == 0 returns most recently pushed sample
    inline float read(int delaySamples) const noexcept {
        const int d = std::max(0, std::min(delaySamples, size_ - 1));
        const int idx = (writePos_ - 1 - d) & mask_;
        return buf_[static_cast<size_t>(idx)];
    }

private:
    std::vector<float> buf_;
    int size_ = 1;
    int mask_ = 0;
    int writePos_ = 0;
};

} // namespace deshimmer::dsp
