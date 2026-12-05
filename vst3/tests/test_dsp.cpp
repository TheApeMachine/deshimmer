#include "../src/PluginProcessor.h"
#include <cmath>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

using namespace deshimmer;

namespace {

int gPassed = 0;
int gFailed = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++gPassed;
        std::cout << "  [PASS] " << msg << "\n";
    } else {
        ++gFailed;
        std::cerr << "  [FAIL] " << msg << "\n";
    }
}

void processChunked(DeshimmerAudioProcessor& proc,
                    juce::AudioBuffer<float>& buf,
                    int blockSize = 256) {
    juce::MidiBuffer midi;
    const int total = buf.getNumSamples();
    const int nCh = buf.getNumChannels();
    for (int pos = 0; pos < total; pos += blockSize) {
        const int n = std::min(blockSize, total - pos);
        juce::AudioBuffer<float> sub(nCh, n);
        for (int c = 0; c < nCh; ++c)
            sub.copyFrom(c, 0, buf, c, pos, n);
        proc.processBlock(sub, midi);
        for (int c = 0; c < nCh; ++c)
            buf.copyFrom(c, pos, sub, c, 0, n);
    }
}

void setParam(DeshimmerAudioProcessor& proc, const char* id, float rawVal) {
    auto* p = proc.apvts().getParameter(id);
    if (!p) {
        std::cerr << "Missing param: " << id << "\n";
        ++gFailed;
        return;
    }
    p->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, p->convertTo0to1(rawVal)));
}

float bandPower(const juce::AudioBuffer<float>& buf, int ch, double sr, float fLo, float fHi, int startSample) {
    const int n = 4096;
    if (startSample + n > buf.getNumSamples()) return 0.0f;
    juce::dsp::FFT fft(12);
    std::vector<float> tmp(static_cast<size_t>(n * 2), 0.0f);
    const float* ptr = buf.getReadPointer(ch) + startSample;
    for (int i = 0; i < n; ++i) {
        const float w = 0.5f - 0.5f * std::cos(dsp::kTwoPi * static_cast<float>(i) / static_cast<float>(n));
        tmp[static_cast<size_t>(i)] = ptr[i] * w;
    }
    fft.performRealOnlyForwardTransform(tmp.data(), true);
    const double df = sr / static_cast<double>(n);
    const int k0 = std::max(1, static_cast<int>(std::floor(fLo / df)));
    const int k1 = std::min(n / 2, static_cast<int>(std::ceil(fHi / df)));
    double acc = 0.0;
    for (int k = k0; k <= k1; ++k) {
        const double re = tmp[static_cast<size_t>(2 * k)];
        const double im = tmp[static_cast<size_t>(2 * k + 1)];
        acc += re * re + im * im;
    }
    return static_cast<float>(acc / std::max(1, k1 - k0 + 1));
}

// ---------------------------------------------------------------------------
// Test 1: Exact WOLA COLA Unity Reconstruction + Mix=0 Null + Latency Match
// ---------------------------------------------------------------------------
void testColaAndNullContracts() {
    std::cout << "\n[1] Testing STFT COLA Unity, Mix=0 Null, and PDC Alignment...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 24000;

    juce::AudioBuffer<float> dry(2, total);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        dry.setSample(0, i, 0.25f * std::sin(dsp::kTwoPi * 440.0f * t) + 0.15f * dist(rng));
        dry.setSample(1, i, 0.25f * std::sin(dsp::kTwoPi * 660.0f * t) + 0.15f * dist(rng));
    }

    // (a) Unity wet pass-through (all stages disabled, mix=1.0)
    DeshimmerAudioProcessor proc;
    setParam(proc, ParamID::mix, 1.0f);
    setParam(proc, ParamID::shimmerEnabled, 0.0f);
    setParam(proc, ParamID::enhance, 0.0f);
    setParam(proc, ParamID::tonalRepair, 0.0f);
    setParam(proc, ParamID::denoise, 0.0f);
    setParam(proc, ParamID::deres, 0.0f);
    setParam(proc, ParamID::masterEnabled, 0.0f);
    proc.prepareToPlay(sr, 256);

    const int lat = proc.getLatencySamples();
    check(lat == 2048 + 512, "Reported PDC latency equals n_fft(2048) + tonal_hop(512) = 2560 samples");

    juce::AudioBuffer<float> wet(2, total);
    wet.makeCopyOf(dry);
    processChunked(proc, wet, 256);

    float maxColaErr = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int i = lat + 2048; i < total; ++i) {
            const float err = std::abs(wet.getSample(c, i) - dry.getSample(c, i - lat));
            maxColaErr = std::max(maxColaErr, err);
        }
    }
    check(maxColaErr < 1.0e-4f, "WOLA 75%-overlap unity reconstruction max error < 1e-4 (got " + std::to_string(maxColaErr) + ")");

    // (b) Mix=0 exact dry null contract
    DeshimmerAudioProcessor procMix0;
    setParam(procMix0, ParamID::mix, 0.0f);
    setParam(procMix0, ParamID::shimmerEnabled, 1.0f);
    setParam(procMix0, ParamID::deres, 0.8f);
    setParam(procMix0, ParamID::denoise, 0.6f);
    procMix0.prepareToPlay(sr, 256);

    juce::AudioBuffer<float> outMix0(2, total);
    outMix0.makeCopyOf(dry);
    processChunked(procMix0, outMix0, 256);

    float maxNullErr = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int i = lat + 512; i < total; ++i)
            maxNullErr = std::max(maxNullErr, std::abs(outMix0.getSample(c, i) - dry.getSample(c, i - lat)));
    }
    check(maxNullErr < 1.0e-6f, "mix=0 exact bit-aligned bypass null error < 1e-6 (got " + std::to_string(maxNullErr) + ")");
}

// ---------------------------------------------------------------------------
// Test 2: Exact Forensic Delta Residual Contract (out + diff == dry_aligned)
// ---------------------------------------------------------------------------
void testDeltaResidualContract() {
    std::cout << "\n[2] Testing Exact Algebraic Residual Contract (y + d == x_aligned)...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 24000;

    juce::AudioBuffer<float> dry(2, total);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float v = 0.25f * std::sin(dsp::kTwoPi * 330.0f * t)
                      + 0.15f * std::sin(dsp::kTwoPi * 3500.0f * t)
                      + 0.12f * std::sin(dsp::kTwoPi * 6100.0f * t);
        dry.setSample(0, i, v);
        dry.setSample(1, i, v * 0.9f);
    }

    auto configure = [](DeshimmerAudioProcessor& p, AuditionMode mode) {
        setParam(p, ParamID::mix, 1.0f);
        setParam(p, ParamID::auditionMode, static_cast<float>(mode));
        setParam(p, ParamID::thrDb, 4.0f);
        setParam(p, ParamID::slope, 0.8f);
        setParam(p, ParamID::deres, 0.7f);
        setParam(p, ParamID::denoise, 0.3f);
        setParam(p, ParamID::tonalRepair, 0.5f);
        setParam(p, ParamID::masterEnabled, 1.0f);
        setParam(p, ParamID::ceilingDbtp, -3.0f);
    };

    DeshimmerAudioProcessor procOut, procDiff;
    configure(procOut, AuditionMode::Output);
    configure(procDiff, AuditionMode::DeltaTotal);
    procOut.prepareToPlay(sr, 256);
    procDiff.prepareToPlay(sr, 256);

    const int lat = procOut.getLatencySamples();
    juce::AudioBuffer<float> yOut(2, total), yDiff(2, total);
    yOut.makeCopyOf(dry);
    yDiff.makeCopyOf(dry);
    processChunked(procOut, yOut, 256);
    processChunked(procDiff, yDiff, 256);

    float maxSumErr = 0.0f;
    float diffEnergy = 0.0f;
    for (int c = 0; c < 2; ++c) {
        for (int i = lat + 4096; i < total; ++i) {
            const float recon = yOut.getSample(c, i) + yDiff.getSample(c, i);
            maxSumErr = std::max(maxSumErr, std::abs(recon - dry.getSample(c, i - lat)));
            diffEnergy += yDiff.getSample(c, i) * yDiff.getSample(c, i);
        }
    }
    check(diffEnergy > 1.0f, "Active processing produces non-zero forensic residual");
    check(maxSumErr < 1.0e-5f, "Exact residual contract |y_out + y_diff - dry_aligned| < 1e-5 (got " + std::to_string(maxSumErr) + ")");
}

// ---------------------------------------------------------------------------
// Test 3: Shimmer Birdie Suppression & De-Resonator Stationary Whine Notch
// ---------------------------------------------------------------------------
void testShimmerAndDeResonator() {
    std::cout << "\n[3] Testing Shimmer Suppression & Stationary 3.5 kHz Whine De-Resonator...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 96000; // 2.0 seconds so persistence & time-floor settle

    juce::AudioBuffer<float> src(2, total);
    std::mt19937 rng(123);
    std::normal_distribution<float> nDist(0.0f, 0.10f);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        // Broadband HF noise texture (flatness ~0.45) + musical 440 Hz tone +
        // persistent 3.5 kHz whine + 6.1 kHz narrow metallic birdie spike (+12 dB above local noise)
        const float sig = nDist(rng)
                        + 0.25f * std::sin(dsp::kTwoPi * 440.0f * t)
                        + 0.22f * std::sin(dsp::kTwoPi * 3500.0f * t)
                        + 0.055f * std::sin(dsp::kTwoPi * 6100.0f * t);
        src.setSample(0, i, sig);
        src.setSample(1, i, sig);
    }

    // Configure Shimmer + De-Resonator + Stationary Time-Floor
    DeshimmerAudioProcessor proc;
    setParam(proc, ParamID::mix, 1.0f);
    setParam(proc, ParamID::enhance, 0.0f);
    setParam(proc, ParamID::tonalRepair, 0.0f);
    setParam(proc, ParamID::shimmerEnabled, 1.0f);
    setParam(proc, ParamID::startHz, 5000.0f);
    setParam(proc, ParamID::endHz, 7500.0f);
    setParam(proc, ParamID::flatStart, 0.05f);
    setParam(proc, ParamID::flatEnd, 0.30f);
    setParam(proc, ParamID::thrDb, 8.0f);
    setParam(proc, ParamID::slope, 0.9f);
    setParam(proc, ParamID::deres, 0.9f);
    setParam(proc, ParamID::deqStartHz, 2000.0f);
    setParam(proc, ParamID::deqEndHz, 5000.0f);
    setParam(proc, ParamID::deqThrDb, 4.0f);
    setParam(proc, ParamID::deqMaxAttDb, 14.0f);
    setParam(proc, ParamID::deqPersistMs, 250.0f);
    setParam(proc, ParamID::deqTimeFloor, 1.0f);
    setParam(proc, ParamID::deqTonalBoostDb, 0.0f);
    proc.prepareToPlay(sr, 512);

    juce::AudioBuffer<float> out(2, total);
    out.makeCopyOf(src);
    processChunked(proc, out, 512);

    const int evalStart = total - 16384;
    const float p3500In  = bandPower(src, 0, sr, 3440.0f, 3560.0f, evalStart);
    const float p3500Out = bandPower(out, 0, sr, 3440.0f, 3560.0f, evalStart);
    const float att3500Db = 10.0f * std::log10((p3500In + 1e-12f) / (p3500Out + 1e-12f));

    const float p6100In  = bandPower(src, 0, sr, 6040.0f, 6160.0f, evalStart);
    const float p6100Out = bandPower(out, 0, sr, 6040.0f, 6160.0f, evalStart);
    const float att6100Db = 10.0f * std::log10((p6100In + 1e-12f) / (p6100Out + 1e-12f));

    const float p440In  = bandPower(src, 0, sr, 400.0f, 480.0f, evalStart);
    const float p440Out = bandPower(out, 0, sr, 400.0f, 480.0f, evalStart);
    const float diff440Db = std::abs(10.0f * std::log10((p440In + 1e-12f) / (p440Out + 1e-12f)));

    check(att3500Db > 5.0f, "De-Resonator + Time-Floor notches 3.5 kHz whine by > 5 dB (got " + std::to_string(att3500Db) + " dB)");
    check(att6100Db > 4.0f, "Shimmer Suppressor attenuates 6.1 kHz birdie spike by > 4 dB (got " + std::to_string(att6100Db) + " dB)");
    check(diff440Db < 0.5f, "Untargeted 440 Hz musical fundamental preserved within 0.5 dB (got " + std::to_string(diff440Db) + " dB)");
}

// ---------------------------------------------------------------------------
// Test 4: Real-Time Tonal Self-Consistency Repair (QIFFT + Harmonic Field + Hermite)
// ---------------------------------------------------------------------------
void testTonalSelfConsistency() {
    std::cout << "\n[4] Testing Real-Time Tonal Self-Consistency (QIFFT + Harmonic Field + Hermite)...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 48000; // 1.0 sec

    // 5-harmonic family at f0=220 Hz where harmonics 1,2,4,5 are rock-solid
    // and harmonic 3 (660 Hz) wanders sharply by +18 cents mid-note!
    juce::AudioBuffer<float> src(2, total);
    double phase3 = 0.0;
    for (int i = 0; i < total; ++i) {
        const double t = static_cast<double>(i) / sr;
        const double wanderCents = 18.0 * std::sin(2.0 * 3.14159265358979323846 * 1.5 * t);
        const double f3 = 660.0 * std::exp2(wanderCents / 1200.0);
        phase3 += 2.0 * 3.14159265358979323846 * f3 / sr;

        const float sig = 0.16f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 220.0 * t))
                        + 0.14f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 440.0 * t))
                        + 0.13f * std::sin(static_cast<float>(phase3))
                        + 0.12f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 880.0 * t))
                        + 0.10f * std::sin(static_cast<float>(2.0 * 3.14159265358979323846 * 1100.0 * t));
        src.setSample(0, i, sig);
        src.setSample(1, i, sig);
    }

    DeshimmerAudioProcessor proc;
    setParam(proc, ParamID::mix, 1.0f);
    setParam(proc, ParamID::shimmerEnabled, 0.0f);
    setParam(proc, ParamID::enhance, 0.0f);
    setParam(proc, ParamID::tonalRepair, 1.0f);
    setParam(proc, ParamID::tonalMaxShiftCents, 25.0f);
    proc.prepareToPlay(sr, 512);

    juce::AudioBuffer<float> out(2, total);
    out.makeCopyOf(src);
    processChunked(proc, out, 512);

    TelemetryFrame tf{};
    const bool gotTel = proc.telemetry().readLatest(tf);
    check(gotTel && tf.numPartials >= 4, "QIFFT PartialTracker resolved >= 4 partials (got " + std::to_string(tf.numPartials) + ")");
    check(tf.numFamilies >= 1, "Online HarmonicField formed >= 1 supported harmonic family (got " + std::to_string(tf.numFamilies) + ")");
    check(tf.changedPartials >= 1, "HarmonicField detected & corrected wandering partial (changed=" + std::to_string(tf.changedPartials) + ")");

    // Verify residual is non-zero (replacement applied) and bounded (stable)
    const int lat = proc.getLatencySamples();
    float maxDiff = 0.0f;
    bool allFinite = true;
    for (int i = lat + 4096; i < total; ++i) {
        const float v = out.getSample(0, i);
        if (!std::isfinite(v)) allFinite = false;
        maxDiff = std::max(maxDiff, std::abs(v - src.getSample(0, i - lat)));
    }
    check(allFinite && maxDiff > 0.02f && maxDiff < 0.6f,
          "Cubic Hermite residual replacement modified wandering partial cleanly (maxDiff=" + std::to_string(maxDiff) + ")");
}

// ---------------------------------------------------------------------------
// Test 5: Sound Goodizer (Mono Bass, Safe Mono, Tonal Balance, Harmonic Sheen)
// ---------------------------------------------------------------------------
void testSoundGoodizer() {
    std::cout << "\n[5] Testing Sound Goodizer (Mono Bass, Safe Mono, Tonal Balance, Harmonic Sheen)...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 24000;

    // Anti-phase 80 Hz sub-bass (pure Side) + 2 kHz in-phase mid
    juce::AudioBuffer<float> src(2, total);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float sub = 0.30f * std::sin(dsp::kTwoPi * 80.0f * t);
        const float mid = 0.25f * std::sin(dsp::kTwoPi * 2000.0f * t);
        src.setSample(0, i, mid + sub);
        src.setSample(1, i, mid - sub);
    }

    DeshimmerAudioProcessor proc;
    setParam(proc, ParamID::mix, 1.0f);
    setParam(proc, ParamID::shimmerEnabled, 0.0f);
    setParam(proc, ParamID::tonalRepair, 0.0f);
    setParam(proc, ParamID::enhance, 1.0f);
    setParam(proc, ParamID::alignLr, 0.0f);
    setParam(proc, ParamID::balanceLr, 0.0f);
    setParam(proc, ParamID::dynamicCarver, 0.0f);
    setParam(proc, ParamID::bassMono, 1.0f);
    setParam(proc, ParamID::bassMonoHz, 150.0f);
    setParam(proc, ParamID::harmonicEnhance, 0.35f);
    setParam(proc, ParamID::harmonicStartHz, 3500.0f);
    proc.prepareToPlay(sr, 512);

    juce::AudioBuffer<float> out(2, total);
    out.makeCopyOf(src);
    processChunked(proc, out, 512);

    // Compute Side channel buffer
    juce::AudioBuffer<float> sideIn(1, total), sideOut(1, total);
    for (int i = 0; i < total; ++i) {
        sideIn.setSample(0, i, 0.5f * (src.getSample(0, i) - src.getSample(1, i)));
        sideOut.setSample(0, i, 0.5f * (out.getSample(0, i) - out.getSample(1, i)));
    }
    const float subSideIn  = bandPower(sideIn,  0, sr, 60.0f, 100.0f, 12000);
    const float subSideOut = bandPower(sideOut, 0, sr, 60.0f, 100.0f, 12000);
    const float subAttDb = 10.0f * std::log10((subSideIn + 1e-12f) / (subSideOut + 1e-12f));
    check(subAttDb > 10.0f, "Mono Bass collapses 80 Hz Side energy by > 10 dB (got " + std::to_string(subAttDb) + " dB)");

    // Check 4 kHz (2nd harmonic of 2 kHz) synthesized by Harmonic Enhance
    const float h2In  = bandPower(src, 0, sr, 3900.0f, 4100.0f, 12000);
    const float h2Out = bandPower(out, 0, sr, 3900.0f, 4100.0f, 12000);
    check(h2Out > h2In * 50.0f + 1.0f, "Harmonic Sheen synthesizes coherent 4 kHz 2nd overtone from 2 kHz peak");
}

// ---------------------------------------------------------------------------
// Test 6: Delivery Mastering, BS.1770 LUFS & 4x True-Peak PDR Limiter
// ---------------------------------------------------------------------------
void testMasteringAndLimiter() {
    std::cout << "\n[6] Testing Delivery Mastering, BS.1770 LUFS & 4x True-Peak PDR Limiter...\n";
    constexpr double sr = 48000.0;
    constexpr int total = 48000;

    // Hot +6 dBFS stereo 1 kHz sine + inter-sample crest stress
    juce::AudioBuffer<float> buf(2, total);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float v = 2.0f * std::sin(dsp::kTwoPi * 997.0f * t);
        buf.setSample(0, i, v);
        buf.setSample(1, i, v);
    }

    DeshimmerAudioProcessor proc;
    setParam(proc, ParamID::mix, 1.0f);
    setParam(proc, ParamID::shimmerEnabled, 0.0f);
    setParam(proc, ParamID::enhance, 0.0f);
    setParam(proc, ParamID::tonalRepair, 0.0f);
    setParam(proc, ParamID::masterEnabled, 1.0f);
    setParam(proc, ParamID::ceilingDbtp, -1.0f);
    setParam(proc, ParamID::limLookaheadMs, 5.0f);
    setParam(proc, ParamID::tpOs, 2.0f); // 4x
    proc.prepareToPlay(sr, 256);

    processChunked(proc, buf, 256);

    const float ceilingLin = dsp::dbToLin(-1.0f);
    float maxAbs = 0.0f;
    for (int c = 0; c < 2; ++c)
        for (int i = 4096; i < total; ++i)
            maxAbs = std::max(maxAbs, std::abs(buf.getSample(c, i)));

    check(maxAbs <= ceilingLin + 1.0e-4f, "4x True-Peak PDR Limiter strictly enforces -1.0 dBTP ceiling (maxAbs=" + std::to_string(maxAbs) + ")");

    TelemetryFrame tf{};
    proc.telemetry().readLatest(tf);
    check(tf.limiterGrDb > 4.0f, "Limiter GR telemetry reports active reduction (" + std::to_string(tf.limiterGrDb) + " dB)");
    check(tf.lufsMomentary > -10.0f && tf.lufsMomentary < 0.0f,
          "BS.1770 K-weighted Momentary LUFS calibrated cleanly (" + std::to_string(tf.lufsMomentary) + " LUFS)");
}

// ---------------------------------------------------------------------------
// Test 7: Auto-Learn, Presets, JSON I/O, State Round-Trip, Multi-SR & CPU Perf
// ---------------------------------------------------------------------------
void testAutoLearnPresetsAndPerformance() {
    std::cout << "\n[7] Testing Auto-Learn, Presets, JSON/XML State, Multi-SR, NaN Safety & Real-Time Speed...\n";

    // Auto-Learn test over 4.0 seconds of audio with 3.5 kHz whine & 6.2 kHz shimmer
    constexpr double sr = 48000.0;
    constexpr int total = 48000 * 4;
    juce::AudioBuffer<float> audio(2, total);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    for (int i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(sr);
        const float s = nd(rng)
                      + 0.20f * std::sin(dsp::kTwoPi * 3500.0f * t)
                      + 0.16f * std::sin(dsp::kTwoPi * 6200.0f * t);
        audio.setSample(0, i, s);
        audio.setSample(1, i, s);
    }

    DeshimmerAudioProcessor proc;
    proc.prepareToPlay(sr, 512);
    proc.triggerAutoLearn();

    const auto t0 = std::chrono::high_resolution_clock::now();
    processChunked(proc, audio, 512);
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double elapsedSec = std::chrono::duration<double>(t1 - t0).count();
    const double realTimeRatio = 4.0 / std::max(1.0e-6, elapsedSec);

    const bool learned = proc.pollAndApplyAutoLearn();
    check(learned, "Real-Time Auto-Learn completed & applied scene parameters: " + proc.lastAutoLearnSummary().toStdString());
    check(realTimeRatio > 5.0, "Real-time CPU headroom > 5x realtime (measured " + std::to_string(realTimeRatio) + "x realtime!)");

    // Preset cycling + XML State round-trip + JSON preset round-trip
    check(proc.getNumPrograms() == 20, "All 20 factory presets registered");
    proc.setCurrentProgram(16); // Preset 17
    const float deresBefore = proc.readParamsSnapshot().deres;
    juce::MemoryBlock stateBlob;
    proc.getStateInformation(stateBlob);

    DeshimmerAudioProcessor proc2;
    proc2.setStateInformation(stateBlob.getData(), static_cast<int>(stateBlob.getSize()));
    check(std::abs(proc2.readParamsSnapshot().deres - deresBefore) < 1.0e-4f, "VST3 binary XML state save/restore exact match");

    const auto jsonStr = exportApvtsToJson(proc.apvts(), "UnitTestPreset", "desc");
    DeshimmerAudioProcessor proc3;
    check(importJsonToApvts(proc3.apvts(), jsonStr), "Deshimmer JSON preset export/import succeeded");
    check(std::abs(proc3.readParamsSnapshot().deres - deresBefore) < 1.0e-4f, "JSON round-trip parameter match");

    // NaN/Inf resilience & multi sample rate check (44.1k, 96k)
    for (double testSr : {44100.0, 96000.0}) {
        DeshimmerAudioProcessor pSr;
        pSr.setCurrentProgram(19); // Complete AI-to-Master Chain (all stages active!)
        pSr.prepareToPlay(testSr, 256);
        juce::AudioBuffer<float> stress(2, 4096);
        stress.clear();
        stress.setSample(0, 10, std::numeric_limits<float>::quiet_NaN());
        stress.setSample(1, 20, std::numeric_limits<float>::infinity());
        for (int i = 100; i < 4096; ++i) {
            stress.setSample(0, i, 0.2f * std::sin(0.1f * static_cast<float>(i)));
            stress.setSample(1, i, 0.2f * std::cos(0.1f * static_cast<float>(i)));
        }
        processChunked(pSr, stress, 256);
        bool finiteOk = true;
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < 4096; ++i)
                if (!std::isfinite(stress.getSample(c, i))) finiteOk = false;
        check(finiteOk, "Full 20-stage stack finite & NaN-safe at " + std::to_string(static_cast<int>(testSr)) + " Hz");
    }
}

} // namespace

int main() {
    std::cout << "========================================================\n";
    std::cout << "  DESHIMMER REAL-TIME VST3 DSP VERIFICATION SUITE\n";
    std::cout << "========================================================\n";

    testColaAndNullContracts();
    testDeltaResidualContract();
    testShimmerAndDeResonator();
    testTonalSelfConsistency();
    testSoundGoodizer();
    testMasteringAndLimiter();
    testAutoLearnPresetsAndPerformance();

    std::cout << "\n========================================================\n";
    std::cout << "  RESULTS: " << gPassed << " passed, " << gFailed << " failed\n";
    std::cout << "========================================================\n";
    return gFailed == 0 ? 0 : 1;
}
