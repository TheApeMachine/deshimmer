#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <atomic>
#include <cmath>
#include <string>

namespace deshimmer {

// ============================================================================
// Audition Modes (matches Deshimmer processing.md residual contract)
// ============================================================================
enum class AuditionMode : int {
    Output = 0,       // Normal wet/dry processed output
    DeltaTotal = 1,   // Input - Final Output (exact forensic residual)
    DeltaRepair = 2,  // Input - Repair-Only Output (excludes enhance & mastering)
    Bypass = 3        // Latency-aligned dry pass-through
};

// ============================================================================
// FFT Resolution choices
// ============================================================================
enum class FftMode : int {
    Fast1024 = 0,      // n_fft=1024, hop=256 (~23ms @ 44.1kHz)
    Balanced2048 = 1,  // n_fft=2048, hop=512 (~46ms @ 44.1kHz) [default]
    Surgical4096 = 2   // n_fft=4096, hop=1024 (~93ms @ 44.1kHz)
};

// ============================================================================
// Parameter IDs (1:1 mapping with Deshimmer Python Params & MasterParams)
// ============================================================================
namespace ParamID {
    // Global / Routing
    inline constexpr const char* mix                  = "mix";
    inline constexpr const char* auditionMode         = "audition_mode";
    inline constexpr const char* fftMode              = "fft_mode";
    inline constexpr const char* enhance              = "enhance";
    inline constexpr const char* alignLr              = "align_lr";
    inline constexpr const char* balanceLr            = "balance_lr";
    inline constexpr const char* dynamicCarver        = "dynamic_carver";
    inline constexpr const char* carverSlope          = "carver_slope";

    // Psychoacoustic Masking & Protection
    inline constexpr const char* temporalMasking      = "temporal_masking";
    inline constexpr const char* maskDecayMs          = "mask_decay_ms";
    inline constexpr const char* maskFlatGate         = "mask_flat_gate";
    inline constexpr const char* totalAttCapDb        = "total_att_cap_db";
    inline constexpr const char* nuclearMode          = "nuclear_mode";
    inline constexpr const char* msProcess            = "ms_process";
    inline constexpr const char* msSideScale          = "ms_side_scale";
    inline constexpr const char* fluxThrDb            = "flux_thr_db";
    inline constexpr const char* fluxRangeDb          = "flux_range_db";

    // Shimmer Suppression
    inline constexpr const char* shimmerEnabled       = "shimmer_enabled";
    inline constexpr const char* startHz              = "start_hz";
    inline constexpr const char* endHz                = "end_hz";
    inline constexpr const char* edgeHz               = "edge_hz";
    inline constexpr const char* flatStart            = "flat_start";
    inline constexpr const char* flatEnd              = "flat_end";
    inline constexpr const char* freqMedBins          = "freq_med_bins";
    inline constexpr const char* thrDb                = "thr_db";
    inline constexpr const char* slope                = "slope";
    inline constexpr const char* densityLo            = "density_lo";
    inline constexpr const char* densityHi            = "density_hi";
    inline constexpr const char* magnitudeInpaint     = "magnitude_inpaint";
    inline constexpr const char* noiseResynth         = "noise_resynth";

    // Smart Denoise (Minimum Statistics + Decision-Directed Wiener)
    inline constexpr const char* denoise              = "denoise";
    inline constexpr const char* dnStartHz            = "dn_start_hz";
    inline constexpr const char* dnEndHz              = "dn_end_hz";
    inline constexpr const char* dnEdgeHz             = "dn_edge_hz";
    inline constexpr const char* dnFloorDb            = "dn_floor_db";
    inline constexpr const char* dnPsdSmoothMs        = "dn_psd_smooth_ms";
    inline constexpr const char* dnMinwinMs           = "dn_minwin_ms";
    inline constexpr const char* dnUpDbPerS           = "dn_up_db_per_s";
    inline constexpr const char* dnAttackMs           = "dn_attack_ms";
    inline constexpr const char* dnReleaseMs          = "dn_release_ms";
    inline constexpr const char* dnFreqSmoothBins     = "dn_freq_smooth_bins";

    // Smart De-Resonator (Dynamic Notch + Stationary Time-Floor)
    inline constexpr const char* deres                = "deres";
    inline constexpr const char* deqStartHz           = "deq_start_hz";
    inline constexpr const char* deqEndHz             = "deq_end_hz";
    inline constexpr const char* deqEdgeHz            = "deq_edge_hz";
    inline constexpr const char* deqFreqMedBins       = "deq_freq_med_bins";
    inline constexpr const char* deqThrDb             = "deq_thr_db";
    inline constexpr const char* deqSlope             = "deq_slope";
    inline constexpr const char* deqMaxAttDb          = "deq_max_att_db";
    inline constexpr const char* deqDensityLo         = "deq_density_lo";
    inline constexpr const char* deqDensityHi         = "deq_density_hi";
    inline constexpr const char* deqPersistMs         = "deq_persist_ms";
    inline constexpr const char* deqPersistThrDb      = "deq_persist_thr_db";
    inline constexpr const char* deqFreqSmoothBins    = "deq_freq_smooth_bins";
    inline constexpr const char* deqTonalBoostDb      = "deq_tonal_boost_db";
    inline constexpr const char* deqInpaint           = "deq_inpaint";
    inline constexpr const char* deqTimeFloor         = "deq_time_floor";
    inline constexpr const char* deqFloorSmoothMs     = "deq_floor_smooth_ms";
    inline constexpr const char* deqFloorRiseDbPerS   = "deq_floor_rise_db_per_s";
    inline constexpr const char* deqFloorThrDb        = "deq_floor_thr_db";

    // Downward Expander
    inline constexpr const char* expander             = "expander";
    inline constexpr const char* expStartHz           = "exp_start_hz";
    inline constexpr const char* expEndHz             = "exp_end_hz";
    inline constexpr const char* expThresholdDb       = "exp_threshold_db";
    inline constexpr const char* expRatio             = "exp_ratio";
    inline constexpr const char* expAttackMs          = "exp_attack_ms";
    inline constexpr const char* expReleaseMs         = "exp_release_ms";

    // HPSS Protection
    inline constexpr const char* hpss                 = "hpss";
    inline constexpr const char* hpssStartHz          = "hpss_start_hz";
    inline constexpr const char* hpssEndHz            = "hpss_end_hz";
    inline constexpr const char* hpssTimeFrames       = "hpss_time_frames";
    inline constexpr const char* hpssFreqBins         = "hpss_freq_bins";
    inline constexpr const char* hpssHarmonicOnly     = "hpss_harmonic_only";
    inline constexpr const char* hpssProtectPerc      = "hpss_protect_percussive";

    // Phase Blur, Swish Repair, HF Decorrelation
    inline constexpr const char* phaseBlur            = "phase_blur";
    inline constexpr const char* pbStartHz            = "pb_start_hz";
    inline constexpr const char* pbEndHz              = "pb_end_hz";
    inline constexpr const char* pbHarmonicOnly       = "pb_harmonic_only";

    inline constexpr const char* swishRepair          = "swish_repair";
    inline constexpr const char* swishStartHz         = "swish_start_hz";
    inline constexpr const char* swishEndHz           = "swish_end_hz";
    inline constexpr const char* swishTimeAmt         = "swish_time_amt";
    inline constexpr const char* swishFreqAmt         = "swish_freq_amt";
    inline constexpr const char* swishTimeWin         = "swish_time_win";
    inline constexpr const char* swishFreqWin         = "swish_freq_win";
    inline constexpr const char* swishTransProtect    = "swish_transient_protect";
    inline constexpr const char* swishHarmProtect     = "swish_harmonic_protect";

    inline constexpr const char* hfDecorrelate        = "hf_decorrelate";
    inline constexpr const char* hfDecStartHz         = "hf_dec_start_hz";
    inline constexpr const char* hfDecEndHz           = "hf_dec_end_hz";

    // Tonal Self-Consistency Repair (QIFFT + Harmonic Field + Hermite)
    inline constexpr const char* tonalRepair          = "tonal_repair";
    inline constexpr const char* tonalMaxShiftCents   = "tonal_max_shift_cents";

    // HF Resynthesis (Harmonic Exciter Post)
    inline constexpr const char* hfResynth            = "hf_resynth";
    inline constexpr const char* hfLpHz               = "hf_lp_hz";
    inline constexpr const char* hfSrcLoHz            = "hf_src_lo_hz";
    inline constexpr const char* hfSrcHiHz            = "hf_src_hi_hz";
    inline constexpr const char* hfDrive              = "hf_drive";
    inline constexpr const char* hfHpHz               = "hf_hp_hz";
    inline constexpr const char* hfMix                = "hf_mix";
    inline constexpr const char* hfTiltLpHz           = "hf_tilt_lp_hz";
    inline constexpr const char* hfConfidenceBlend    = "hf_confidence_blend";

    // Sound Goodizer (5-Band Tonal Balance, Punch, Low-End, Stereo, Harmonic Sheen)
    inline constexpr const char* tonalBalance         = "tonal_balance";
    inline constexpr const char* tbLowDb              = "tb_low_db";
    inline constexpr const char* tbLowMidDb           = "tb_low_mid_db";
    inline constexpr const char* tbMidDb              = "tb_mid_db";
    inline constexpr const char* tbPresenceDb         = "tb_presence_db";
    inline constexpr const char* tbAirDb              = "tb_air_db";

    inline constexpr const char* transientPunch       = "transient_punch";
    inline constexpr const char* punchAttackBoostDb   = "punch_attack_boost_db";
    inline constexpr const char* punchLow             = "punch_low";
    inline constexpr const char* punchHigh            = "punch_high";

    inline constexpr const char* bassMono             = "bass_mono";
    inline constexpr const char* bassMonoHz           = "bass_mono_hz";
    inline constexpr const char* bassTighten          = "bass_tighten";

    inline constexpr const char* stereoWidth          = "stereo_width";
    inline constexpr const char* stereoSafeMono       = "stereo_safe_mono";

    inline constexpr const char* harmonicEnhance      = "harmonic_enhance";
    inline constexpr const char* harmonicStartHz      = "harmonic_start_hz";

    // Delivery Mastering & Output
    inline constexpr const char* masterEnabled        = "master_enabled";
    inline constexpr const char* dcRemove             = "dc_remove";
    inline constexpr const char* hpHz                 = "hp_hz";
    inline constexpr const char* autoLevel            = "auto_level";
    inline constexpr const char* targetLufs           = "target_lufs";
    inline constexpr const char* normMaxGainDb        = "norm_max_gain_db";
    inline constexpr const char* normMaxAttenDb       = "norm_max_atten_db";
    inline constexpr const char* outputTrimDb         = "output_trim_db";
    inline constexpr const char* ceilingDbtp          = "ceiling_dbtp";
    inline constexpr const char* limLookaheadMs       = "lim_lookahead_ms";
    inline constexpr const char* limReleaseMs         = "lim_release_ms";
    inline constexpr const char* tpOs                 = "tp_os";
} // namespace ParamID

// ============================================================================
// Plain POD Snapshot read cleanly by the audio thread once per block
// ============================================================================
struct EngineParams {
    // Global
    float mix = 1.0f;
    AuditionMode auditionMode = AuditionMode::Output;
    FftMode fftMode = FftMode::Balanced2048;
    bool enhance = true;
    bool alignLr = true;
    bool balanceLr = true;
    bool dynamicCarver = true;
    float carverSlope = -3.5f;

    // Psychoacoustic & Protection
    bool temporalMasking = true;
    float maskDecayMs = 15.0f;
    bool maskFlatGate = true;
    float totalAttCapDb = 12.0f;
    bool nuclearMode = false;
    bool msProcess = false;
    float msSideScale = 0.35f;
    float fluxThrDb = 6.0f;
    float fluxRangeDb = 8.0f;

    // Shimmer
    bool shimmerEnabled = true;
    float startHz = 5100.0f;
    float endHz = 7200.0f;
    float edgeHz = 200.0f;
    float flatStart = 0.25f;
    float flatEnd = 0.70f;
    int freqMedBins = 9;
    float thrDb = 8.0f;
    float slope = 0.6f;
    float densityLo = 0.02f;
    float densityHi = 0.15f;
    bool magnitudeInpaint = true;
    float noiseResynth = 0.0f;

    // Smart Denoise
    float denoise = 0.0f;
    float dnStartHz = 120.0f;
    float dnEndHz = 16000.0f;
    float dnEdgeHz = 200.0f;
    float dnFloorDb = -18.0f;
    float dnPsdSmoothMs = 50.0f;
    float dnMinwinMs = 400.0f;
    float dnUpDbPerS = 3.0f;
    float dnAttackMs = 5.0f;
    float dnReleaseMs = 120.0f;
    int dnFreqSmoothBins = 3;

    // Smart De-Resonator
    float deres = 0.0f;
    float deqStartHz = 180.0f;
    float deqEndHz = 12000.0f;
    float deqEdgeHz = 150.0f;
    int deqFreqMedBins = 31;
    float deqThrDb = 6.0f;
    float deqSlope = 0.7f;
    float deqMaxAttDb = 8.0f;
    float deqDensityLo = 0.03f;
    float deqDensityHi = 0.20f;
    float deqPersistMs = 600.0f;
    float deqPersistThrDb = 2.5f;
    int deqFreqSmoothBins = 5;
    float deqTonalBoostDb = 6.0f;
    bool deqInpaint = true;
    bool deqTimeFloor = false;
    float deqFloorSmoothMs = 80.0f;
    float deqFloorRiseDbPerS = 1.0f;
    float deqFloorThrDb = 3.0f;

    // Expander
    bool expander = false;
    float expStartHz = 3000.0f;
    float expEndHz = 8000.0f;
    float expThresholdDb = -45.0f;
    float expRatio = 2.0f;
    float expAttackMs = 10.0f;
    float expReleaseMs = 150.0f;

    // HPSS
    bool hpss = false;
    float hpssStartHz = 3000.0f;
    float hpssEndHz = 8000.0f;
    int hpssTimeFrames = 21;
    int hpssFreqBins = 17;
    bool hpssHarmonicOnly = true;
    float hpssProtectPerc = 0.0f;

    // Phase Blur, Swish, HF Decorrelate
    float phaseBlur = 0.0f;
    float pbStartHz = 3000.0f;
    float pbEndHz = 8000.0f;
    bool pbHarmonicOnly = true;

    float swishRepair = 0.0f;
    float swishStartHz = 3500.0f;
    float swishEndHz = 14000.0f;
    float swishTimeAmt = 0.55f;
    float swishFreqAmt = 0.30f;
    int swishTimeWin = 7;
    int swishFreqWin = 5;
    float swishTransProtect = 0.85f;
    float swishHarmProtect = 0.45f;

    float hfDecorrelate = 0.0f;
    float hfDecStartHz = 4500.0f;
    float hfDecEndHz = 16000.0f;

    // Tonal Self-Consistency
    float tonalRepair = 0.5f;
    float tonalMaxShiftCents = 25.0f;

    // HF Resynthesis
    bool hfResynth = false;
    float hfLpHz = 3000.0f;
    float hfSrcLoHz = 1000.0f;
    float hfSrcHiHz = 2000.0f;
    float hfDrive = 2.0f;
    float hfHpHz = 3000.0f;
    float hfMix = 0.35f;
    float hfTiltLpHz = 12000.0f;
    bool hfConfidenceBlend = true;

    // Sound Goodizer
    float tonalBalance = 0.0f;
    float tbLowDb = 0.0f;
    float tbLowMidDb = 0.0f;
    float tbMidDb = 0.0f;
    float tbPresenceDb = 0.0f;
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

    float harmonicEnhance = 0.0f;
    float harmonicStartHz = 3500.0f;

    // Delivery Mastering
    bool masterEnabled = false;
    bool dcRemove = true;
    float hpHz = 20.0f;
    bool autoLevel = false;
    float targetLufs = -14.0f;
    float normMaxGainDb = 12.0f;
    float normMaxAttenDb = 24.0f;
    float outputTrimDb = 0.0f;
    float ceilingDbtp = -1.0f;
    float limLookaheadMs = 5.0f;
    float limReleaseMs = 100.0f;
    int tpOs = 4; // 1, 2, or 4
};

// ============================================================================
// APVTS Parameter Layout Factory
// ============================================================================
inline juce::AudioProcessorValueTreeState::ParameterLayout createParameterLayout() {
    using APF = juce::AudioParameterFloat;
    using API = juce::AudioParameterInt;
    using APB = juce::AudioParameterBool;
    using APC = juce::AudioParameterChoice;
    using NR  = juce::NormalisableRange<float>;
    using PID = juce::ParameterID;

    std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
    p.reserve(128);

    auto freqRange = [](float lo, float hi) {
        return NR(lo, hi, 1.0f, 0.30f); // perceptual logarithmic feel
    };

    // --- Global & Routing ---
    p.push_back(std::make_unique<APF>(PID(ParamID::mix, 1), "Wet/Dry Mix", NR(0.0f, 1.0f, 0.001f), 1.0f));
    p.push_back(std::make_unique<APC>(PID(ParamID::auditionMode, 1), "Audition Mode",
        juce::StringArray{"Output", "Delta (Diff)", "Repair Diff", "Bypass"}, 0));
    p.push_back(std::make_unique<APC>(PID(ParamID::fftMode, 1), "FFT Resolution",
        juce::StringArray{"1024 (Low Lat)", "2048 (Balanced)", "4096 (Surgical)"}, 1));
    p.push_back(std::make_unique<APB>(PID(ParamID::enhance, 1), "Enhance Master", true));
    p.push_back(std::make_unique<APB>(PID(ParamID::alignLr, 1), "L/R Delay Align", true));
    p.push_back(std::make_unique<APB>(PID(ParamID::balanceLr, 1), "L/R Spectrum Balance", true));
    p.push_back(std::make_unique<APB>(PID(ParamID::dynamicCarver, 1), "Dynamic Spectral Carver", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::carverSlope, 1), "Carver Target Slope", NR(-6.0f, -1.5f, 0.1f), -3.5f));

    // --- Psychoacoustic & Protection ---
    p.push_back(std::make_unique<APB>(PID(ParamID::temporalMasking, 1), "Temporal Masking", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::maskDecayMs, 1), "Mask Decay (ms)", NR(2.0f, 60.0f, 0.5f), 15.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::maskFlatGate, 1), "Mask Flatness Gate", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::totalAttCapDb, 1), "Combined Atten Cap (dB)", NR(3.0f, 24.0f, 0.5f), 12.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::nuclearMode, 1), "Nuclear Mode (48 dB Cap)", false));
    p.push_back(std::make_unique<APB>(PID(ParamID::msProcess, 1), "Mid/Side Processing", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::msSideScale, 1), "Side Repair Scale", NR(0.0f, 1.0f, 0.01f), 0.35f));
    p.push_back(std::make_unique<APF>(PID(ParamID::fluxThrDb, 1), "Transient Flux Thr (dB)", NR(0.0f, 24.0f, 0.1f), 6.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::fluxRangeDb, 1), "Transient Flux Range (dB)", NR(0.5f, 24.0f, 0.1f), 8.0f));

    // --- Shimmer Suppressor ---
    p.push_back(std::make_unique<APB>(PID(ParamID::shimmerEnabled, 1), "Shimmer Active", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::startHz, 1), "Shimmer Start (Hz)", freqRange(500.0f, 16000.0f), 5100.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::endHz, 1), "Shimmer End (Hz)", freqRange(1000.0f, 20000.0f), 7200.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::edgeHz, 1), "Shimmer Edge (Hz)", NR(0.0f, 1000.0f, 5.0f), 200.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::flatStart, 1), "Flatness Start", NR(0.0f, 1.0f, 0.01f), 0.25f));
    p.push_back(std::make_unique<APF>(PID(ParamID::flatEnd, 1), "Flatness Full", NR(0.05f, 1.0f, 0.01f), 0.70f));
    p.push_back(std::make_unique<API>(PID(ParamID::freqMedBins, 1), "Shimmer Med Bins", 3, 61, 9));
    p.push_back(std::make_unique<APF>(PID(ParamID::thrDb, 1), "Shimmer Threshold (dB)", NR(0.0f, 24.0f, 0.1f), 8.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::slope, 1), "Shimmer Slope", NR(0.0f, 2.0f, 0.01f), 0.6f));
    p.push_back(std::make_unique<APF>(PID(ParamID::densityLo, 1), "Shimmer Density Lo", NR(0.0f, 0.5f, 0.005f), 0.02f));
    p.push_back(std::make_unique<APF>(PID(ParamID::densityHi, 1), "Shimmer Density Hi", NR(0.01f, 0.5f, 0.005f), 0.15f));
    p.push_back(std::make_unique<APB>(PID(ParamID::magnitudeInpaint, 1), "Shimmer Mag Inpaint", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::noiseResynth, 1), "Texture Soften (Noise Resynth)", NR(0.0f, 1.0f, 0.01f), 0.0f));

    // --- Smart Denoise ---
    p.push_back(std::make_unique<APF>(PID(ParamID::denoise, 1), "Denoise Strength", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnStartHz, 1), "Denoise Start (Hz)", freqRange(40.0f, 10000.0f), 120.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnEndHz, 1), "Denoise End (Hz)", freqRange(1000.0f, 20000.0f), 16000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnEdgeHz, 1), "Denoise Edge (Hz)", NR(0.0f, 1000.0f, 5.0f), 200.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnFloorDb, 1), "Denoise Floor (dB)", NR(-48.0f, 0.0f, 0.5f), -18.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnPsdSmoothMs, 1), "Denoise PSD Smooth (ms)", NR(5.0f, 300.0f, 1.0f), 50.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnMinwinMs, 1), "Denoise Min Window (ms)", NR(50.0f, 2000.0f, 10.0f), 400.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnUpDbPerS, 1), "Denoise Rise Rate (dB/s)", NR(0.1f, 24.0f, 0.1f), 3.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnAttackMs, 1), "Denoise Attack (ms)", NR(1.0f, 200.0f, 1.0f), 5.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::dnReleaseMs, 1), "Denoise Release (ms)", NR(10.0f, 1000.0f, 5.0f), 120.0f));
    p.push_back(std::make_unique<API>(PID(ParamID::dnFreqSmoothBins, 1), "Denoise Freq Smooth", 1, 21, 3));

    // --- Smart De-Resonator ---
    p.push_back(std::make_unique<APF>(PID(ParamID::deres, 1), "De-Resonator Strength", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqStartHz, 1), "De-Res Start (Hz)", freqRange(60.0f, 10000.0f), 180.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqEndHz, 1), "De-Res End (Hz)", freqRange(500.0f, 20000.0f), 12000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqEdgeHz, 1), "De-Res Edge (Hz)", NR(0.0f, 1000.0f, 5.0f), 150.0f));
    p.push_back(std::make_unique<API>(PID(ParamID::deqFreqMedBins, 1), "De-Res Med Bins", 3, 121, 31));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqThrDb, 1), "De-Res Threshold (dB)", NR(0.5f, 24.0f, 0.1f), 6.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqSlope, 1), "De-Res Slope", NR(0.0f, 2.0f, 0.01f), 0.7f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqMaxAttDb, 1), "De-Res Max Cut (dB)", NR(0.0f, 24.0f, 0.1f), 8.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqDensityLo, 1), "De-Res Density Lo", NR(0.0f, 0.5f, 0.005f), 0.03f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqDensityHi, 1), "De-Res Density Hi", NR(0.01f, 0.5f, 0.005f), 0.20f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqPersistMs, 1), "De-Res Persist (ms)", NR(50.0f, 3000.0f, 25.0f), 600.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqPersistThrDb, 1), "De-Res Persist Thr (dB)", NR(0.2f, 24.0f, 0.1f), 2.5f));
    p.push_back(std::make_unique<API>(PID(ParamID::deqFreqSmoothBins, 1), "De-Res Freq Smooth", 1, 21, 5));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqTonalBoostDb, 1), "De-Res Tonal Boost (dB)", NR(0.0f, 24.0f, 0.1f), 6.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::deqInpaint, 1), "De-Res Mag Inpaint", true));
    p.push_back(std::make_unique<APB>(PID(ParamID::deqTimeFloor, 1), "De-Res Time-Floor Mode", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqFloorSmoothMs, 1), "De-Res Floor Smooth (ms)", NR(10.0f, 500.0f, 5.0f), 80.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqFloorRiseDbPerS, 1), "De-Res Floor Rise (dB/s)", NR(0.1f, 12.0f, 0.1f), 1.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::deqFloorThrDb, 1), "De-Res Floor Thr (dB)", NR(0.2f, 12.0f, 0.1f), 3.0f));

    // --- Downward Expander ---
    p.push_back(std::make_unique<APB>(PID(ParamID::expander, 1), "Expander Enable", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::expStartHz, 1), "Expander Start (Hz)", freqRange(200.0f, 14000.0f), 3000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::expEndHz, 1), "Expander End (Hz)", freqRange(500.0f, 20000.0f), 8000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::expThresholdDb, 1), "Expander Thr (dB)", NR(-90.0f, 0.0f, 0.5f), -45.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::expRatio, 1), "Expander Ratio", NR(1.0f, 6.0f, 0.05f), 2.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::expAttackMs, 1), "Expander Attack (ms)", NR(1.0f, 200.0f, 1.0f), 10.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::expReleaseMs, 1), "Expander Release (ms)", NR(10.0f, 1000.0f, 5.0f), 150.0f));

    // --- HPSS Protection ---
    p.push_back(std::make_unique<APB>(PID(ParamID::hpss, 1), "HPSS Enable", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::hpssStartHz, 1), "HPSS Start (Hz)", freqRange(200.0f, 14000.0f), 3000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hpssEndHz, 1), "HPSS End (Hz)", freqRange(500.0f, 20000.0f), 8000.0f));
    p.push_back(std::make_unique<API>(PID(ParamID::hpssTimeFrames, 1), "HPSS Time Frames", 3, 31, 15));
    p.push_back(std::make_unique<API>(PID(ParamID::hpssFreqBins, 1), "HPSS Freq Bins", 3, 31, 17));
    p.push_back(std::make_unique<APB>(PID(ParamID::hpssHarmonicOnly, 1), "HPSS Harmonic Only", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::hpssProtectPerc, 1), "HPSS Protect Percussive", NR(0.0f, 1.0f, 0.01f), 0.0f));

    // --- Phase Blur, Swish Repair, HF Decorrelation ---
    p.push_back(std::make_unique<APF>(PID(ParamID::phaseBlur, 1), "Phase Blur Amount", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::pbStartHz, 1), "Phase Blur Start (Hz)", freqRange(500.0f, 16000.0f), 3000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::pbEndHz, 1), "Phase Blur End (Hz)", freqRange(1000.0f, 20000.0f), 8000.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::pbHarmonicOnly, 1), "Phase Blur Harmonic Only", true));

    p.push_back(std::make_unique<APF>(PID(ParamID::swishRepair, 1), "Swish Repair Strength", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishStartHz, 1), "Swish Start (Hz)", freqRange(1000.0f, 16000.0f), 3500.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishEndHz, 1), "Swish End (Hz)", freqRange(2000.0f, 20000.0f), 14000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishTimeAmt, 1), "Swish Inter-Frame Smooth", NR(0.0f, 1.0f, 0.01f), 0.55f));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishFreqAmt, 1), "Swish Inter-Bin Smooth", NR(0.0f, 1.0f, 0.01f), 0.30f));
    p.push_back(std::make_unique<API>(PID(ParamID::swishTimeWin, 1), "Swish Time Win", 3, 15, 7));
    p.push_back(std::make_unique<API>(PID(ParamID::swishFreqWin, 1), "Swish Freq Win", 3, 15, 5));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishTransProtect, 1), "Swish Transient Protect", NR(0.0f, 1.0f, 0.01f), 0.85f));
    p.push_back(std::make_unique<APF>(PID(ParamID::swishHarmProtect, 1), "Swish Harmonic Protect", NR(0.0f, 1.0f, 0.01f), 0.45f));

    p.push_back(std::make_unique<APF>(PID(ParamID::hfDecorrelate, 1), "HF Decorrelate", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfDecStartHz, 1), "HF Decorrelate Start (Hz)", freqRange(1500.0f, 16000.0f), 4500.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfDecEndHz, 1), "HF Decorrelate End (Hz)", freqRange(2500.0f, 20000.0f), 16000.0f));

    // --- Tonal Self-Consistency ---
    p.push_back(std::make_unique<APF>(PID(ParamID::tonalRepair, 1), "Tonal Repair Amount", NR(0.0f, 1.0f, 0.01f), 0.5f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tonalMaxShiftCents, 1), "Tonal Max Shift (cents)", NR(2.0f, 100.0f, 0.5f), 25.0f));

    // --- HF Resynthesis ---
    p.push_back(std::make_unique<APB>(PID(ParamID::hfResynth, 1), "HF Resynthesis Enable", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfLpHz, 1), "HF Crossover LP (Hz)", freqRange(1000.0f, 12000.0f), 3000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfSrcLoHz, 1), "HF Source Lo (Hz)", freqRange(250.0f, 6000.0f), 1000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfSrcHiHz, 1), "HF Source Hi (Hz)", freqRange(500.0f, 10000.0f), 2000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfDrive, 1), "HF Exciter Drive", NR(0.1f, 10.0f, 0.05f), 2.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfHpHz, 1), "HF Regen HP (Hz)", freqRange(1000.0f, 12000.0f), 3000.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfMix, 1), "HF Resynth Mix", NR(0.0f, 1.0f, 0.01f), 0.35f));
    p.push_back(std::make_unique<APF>(PID(ParamID::hfTiltLpHz, 1), "HF Tilt LP (Hz)", freqRange(4000.0f, 20000.0f), 12000.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::hfConfidenceBlend, 1), "HF Confidence Blend", true));

    // --- Sound Goodizer ---
    p.push_back(std::make_unique<APF>(PID(ParamID::tonalBalance, 1), "Tonal Balance Strength", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tbLowDb, 1), "TB Low 120Hz (dB)", NR(-3.0f, 3.0f, 0.05f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tbLowMidDb, 1), "TB Low-Mid 400Hz (dB)", NR(-3.0f, 3.0f, 0.05f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tbMidDb, 1), "TB Mid 1.5kHz (dB)", NR(-3.0f, 3.0f, 0.05f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tbPresenceDb, 1), "TB Presence 4.5kHz (dB)", NR(-3.0f, 3.0f, 0.05f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::tbAirDb, 1), "TB Air 12kHz (dB)", NR(-3.0f, 3.0f, 0.05f), 0.0f));

    p.push_back(std::make_unique<APF>(PID(ParamID::transientPunch, 1), "Transient Punch Strength", NR(0.0f, 1.0f, 0.01f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::punchAttackBoostDb, 1), "Punch Attack Boost (dB)", NR(1.0f, 4.0f, 0.05f), 2.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::punchLow, 1), "Punch Low Focus", NR(0.0f, 1.0f, 0.01f), 0.5f));
    p.push_back(std::make_unique<APF>(PID(ParamID::punchHigh, 1), "Punch High Focus", NR(0.0f, 1.0f, 0.01f), 0.5f));

    p.push_back(std::make_unique<APB>(PID(ParamID::bassMono, 1), "Mono Bass", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::bassMonoHz, 1), "Mono Bass Cutoff (Hz)", NR(40.0f, 220.0f, 1.0f), 120.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::bassTighten, 1), "Bass Tighten", NR(0.0f, 1.0f, 0.01f), 0.0f));

    p.push_back(std::make_unique<APF>(PID(ParamID::stereoWidth, 1), "Stereo Width", NR(0.5f, 1.5f, 0.01f), 1.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::stereoSafeMono, 1), "Stereo Safe Mono", false));

    p.push_back(std::make_unique<APF>(PID(ParamID::harmonicEnhance, 1), "Harmonic Sheen", NR(0.0f, 0.5f, 0.005f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::harmonicStartHz, 1), "Harmonic Start (Hz)", freqRange(1000.0f, 12000.0f), 3500.0f));

    // --- Delivery Mastering ---
    p.push_back(std::make_unique<APB>(PID(ParamID::masterEnabled, 1), "Mastering Enable", false));
    p.push_back(std::make_unique<APB>(PID(ParamID::dcRemove, 1), "DC Offset Remove", true));
    p.push_back(std::make_unique<APF>(PID(ParamID::hpHz, 1), "Subsonic HPF (Hz)", NR(0.0f, 80.0f, 0.5f), 20.0f));
    p.push_back(std::make_unique<APB>(PID(ParamID::autoLevel, 1), "LUFS Auto-Level", false));
    p.push_back(std::make_unique<APF>(PID(ParamID::targetLufs, 1), "Target LUFS", NR(-24.0f, -6.0f, 0.1f), -14.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::normMaxGainDb, 1), "Auto-Level Max Boost (dB)", NR(0.0f, 24.0f, 0.5f), 12.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::normMaxAttenDb, 1), "Auto-Level Max Cut (dB)", NR(0.0f, 36.0f, 0.5f), 24.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::outputTrimDb, 1), "Output Trim (dB)", NR(-18.0f, 18.0f, 0.1f), 0.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::ceilingDbtp, 1), "True Peak Ceiling (dBTP)", NR(-12.0f, 0.0f, 0.1f), -1.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::limLookaheadMs, 1), "Limiter Lookahead (ms)", NR(0.0f, 20.0f, 0.5f), 5.0f));
    p.push_back(std::make_unique<APF>(PID(ParamID::limReleaseMs, 1), "Limiter Release (ms)", NR(10.0f, 1000.0f, 5.0f), 100.0f));
    p.push_back(std::make_unique<APC>(PID(ParamID::tpOs, 1), "True-Peak Oversampling",
        juce::StringArray{"1x", "2x", "4x"}, 2));

    return {p.begin(), p.end()};
}

} // namespace deshimmer
