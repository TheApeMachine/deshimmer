#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace deshimmer {

// ============================================================================
// Lock-Free Real-Time Telemetry Snapshot (Audio Thread -> UI Thread)
// Uses double-buffered atomic generation swap (zero locks, zero allocations).
// ============================================================================
struct TelemetryFrame {
    static constexpr int kSpectrumPoints = 256; // Log-spaced 20 Hz .. 20 kHz
    static constexpr int kMaxMarkers = 16;

    // Spectrum curves (in dB, -100..+6)
    std::array<float, kSpectrumPoints> preSpecDb{};
    std::array<float, kSpectrumPoints> postSpecDb{};
    std::array<float, kSpectrumPoints> deltaSpecDb{};
    std::array<float, kSpectrumPoints> maskSpecDb{};
    std::array<float, kSpectrumPoints> gainRedDb{}; // 0..24 dB positive reduction
    std::array<float, kSpectrumPoints> eqCurveDb{}; // Sound Goodizer + Carver EQ offset

    // Detected stationary whines (frequency Hz & depth dB)
    int numWhines = 0;
    std::array<float, kMaxMarkers> whineFreqHz{};
    std::array<float, kMaxMarkers> whineDepthDb{};

    // Tracked tonal partials (frequency Hz & correction cents)
    int numPartials = 0;
    int numFamilies = 0;
    int changedPartials = 0;
    float medianDisagreementCents = 0.0f;
    std::array<float, kMaxMarkers> partialFreqHz{};
    std::array<float, kMaxMarkers> partialShiftCents{};

    // Meters
    float inPeakL = 0.0f, inPeakR = 0.0f;
    float inRmsL = 0.0f, inRmsR = 0.0f;
    float outPeakL = 0.0f, outPeakR = 0.0f;
    float outRmsL = 0.0f, outRmsR = 0.0f;
    float truePeakDb = -100.0f;

    float spectralGrDb = 0.0f; // Peak spectral reduction dB
    float limiterGrDb = 0.0f;  // Peak limiter reduction dB
    float autoLevelGainDb = 0.0f;

    float lufsMomentary = -70.0f;
    float lufsShortTerm = -70.0f;
    float lufsIntegrated = -70.0f;

    // Forensic & spatial indicators
    float phaseCorrelation = 1.0f; // -1..+1
    float subSideRatio = 0.0f;
    int detectedLrLagSamples = 0;
    float spectralFlatness = 0.0f;
    float transientFlux = 0.0f;
    float artifactConfidence = 0.0f;

    // Auto-Learn progress
    bool autoLearnActive = false;
    float autoLearnProgress = 0.0f; // 0..1

    // Active latency & sample rate
    double sampleRate = 48000.0;
    int latencySamples = 2048;
};

class TelemetryBridge {
public:
    TelemetryBridge() {
        for (auto& buf : buffers_) {
            buf.preSpecDb.fill(-96.0f);
            buf.postSpecDb.fill(-96.0f);
            buf.deltaSpecDb.fill(-96.0f);
            buf.maskSpecDb.fill(-96.0f);
            buf.gainRedDb.fill(0.0f);
            buf.eqCurveDb.fill(0.0f);
        }
    }

    // Audio thread: get writable back buffer
    TelemetryFrame& beginWrite() noexcept {
        const int readIdx = activeIndex_.load(std::memory_order_relaxed);
        writeIndex_ = 1 - readIdx;
        return buffers_[static_cast<size_t>(writeIndex_)];
    }

    // Audio thread: publish written buffer
    void endWrite() noexcept {
        activeIndex_.store(writeIndex_, std::memory_order_release);
        sequence_.fetch_add(1, std::memory_order_release);
    }

    // UI thread: safely copy latest snapshot
    bool readLatest(TelemetryFrame& out) const noexcept {
        const uint64_t seqBefore = sequence_.load(std::memory_order_acquire);
        if (seqBefore == 0)
            return false;
        const int idx = activeIndex_.load(std::memory_order_acquire);
        out = buffers_[static_cast<size_t>(idx)];
        return true;
    }

    uint64_t sequence() const noexcept {
        return sequence_.load(std::memory_order_acquire);
    }

private:
    std::array<TelemetryFrame, 2> buffers_{};
    std::atomic<int> activeIndex_{0};
    std::atomic<uint64_t> sequence_{0};
    int writeIndex_ = 1;
};

} // namespace deshimmer
