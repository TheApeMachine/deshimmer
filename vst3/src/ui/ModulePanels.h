#pragma once

#include "../PluginParams.h"
#include "../Telemetry.h"
#include "ControlComponents.h"
#include "Theme.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <array>
#include <memory>
#include <vector>

namespace deshimmer::ui {

// Helper to arrange a list of knobs in an even grid with generous spacing
inline void layoutKnobGrid(const std::vector<StudioKnob*>& knobs,
                           juce::Rectangle<int> bounds,
                           int cols,
                           int rows,
                           int gapX = 6,
                           int gapY = 6) {
    if (cols <= 0 || rows <= 0 || knobs.empty()) return;
    const int cellW = std::max(40, (bounds.getWidth() - gapX * (cols - 1)) / cols);
    const int cellH = std::max(56, (bounds.getHeight() - gapY * (rows - 1)) / rows);
    for (size_t i = 0; i < knobs.size(); ++i) {
        const int r = static_cast<int>(i) / cols;
        const int c = static_cast<int>(i) % cols;
        if (r >= rows) break;
        const int x = bounds.getX() + c * (cellW + gapX);
        const int y = bounds.getY() + r * (cellH + gapY);
        knobs[i]->setBounds(x, y, cellW, cellH);
    }
}

// ============================================================================
// TAB 0: SHIMMER SUPPRESSION, SMART DENOISE & PROTECTION
// ============================================================================
class ShimmerDenoisePanel : public juce::Component {
public:
    ShimmerDenoisePanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : shimmerCard_("SHIMMER & BIRDIE SUPPRESSOR", "5.1-7.2 kHz Dual-Threshold Flux + Inpaint", Theme::accentCyan),
          denoiseCard_("SMART MINIMUM-STATS DENOISE", "Decision-Directed Wiener Floor", Theme::accentCyan),
          protectCard_("PSYCHOACOUSTIC & M/S", "Masking & Caps", Theme::accentCyan) {
        addAndMakeVisible(shimmerCard_);
        addAndMakeVisible(denoiseCard_);
        addAndMakeVisible(protectCard_);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentCyan, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentCyan, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        // Shimmer card
        addTog(shToggles_, ParamID::shimmerEnabled,   "Shimmer Active", "Enable target-band AI sparkle/birdie suppression.");
        addTog(shToggles_, ParamID::magnitudeInpaint, "Mag Inpaint",    "Cap spikes to local median instead of pure attenuation to preserve air.");

        addKnob(shKnobs_, ParamID::startHz,      "Start Hz",   ValueFormat::Hz,       "Lower edge of shimmer band (drag directly on spectrum).");
        addKnob(shKnobs_, ParamID::endHz,        "End Hz",     ValueFormat::Hz,       "Upper edge of shimmer band (drag directly on spectrum).");
        addKnob(shKnobs_, ParamID::edgeHz,       "Edge Soft",  ValueFormat::Hz,       "Cosine taper width at shimmer band edges.");
        addKnob(shKnobs_, ParamID::thrDb,        "Threshold",  ValueFormat::Decibels, "Excess dB above local spectral median to trigger shimmer repair.");
        addKnob(shKnobs_, ParamID::slope,        "Slope",      ValueFormat::Slope,    "Suppression strength above threshold (when inpainting is off).");
        addKnob(shKnobs_, ParamID::noiseResynth, "Tex Soften", ValueFormat::Percent,  "Blend random-phase noise in noisy frames to de-crystallize sparkle.");

        addKnob(shKnobs_, ParamID::freqMedBins,  "Med Bins",   ValueFormat::Bins,     "Frequency median width for peak baseline discrimination.");
        addKnob(shKnobs_, ParamID::flatStart,    "Flat Start", ValueFormat::Slope,    "Wiener spectral flatness where noise-likeness gate begins.");
        addKnob(shKnobs_, ParamID::flatEnd,      "Flat Full",  ValueFormat::Slope,    "Spectral flatness where noise-likeness gate reaches 100%.");
        addKnob(shKnobs_, ParamID::densityLo,    "Density Lo", ValueFormat::Percent,  "Sparse peak density below which full suppression applies.");
        addKnob(shKnobs_, ParamID::densityHi,    "Density Hi", ValueFormat::Percent,  "Dense peak fraction above which suppression backs off for real cymbals.");
        addKnob(shKnobs_, ParamID::fluxThrDb,    "Flux Thr",   ValueFormat::Decibels, "Energy jump (dB) that activates transient protection.");

        // Smart Denoise card
        addKnob(dnKnobs_, ParamID::denoise,          "Strength",    ValueFormat::Percent,      "Overall minimum-statistics broadband denoise strength.");
        addKnob(dnKnobs_, ParamID::dnFloorDb,        "Floor dB",    ValueFormat::Decibels,     "Minimum attenuation floor preventing hollow gating/pumping.");
        addKnob(dnKnobs_, ParamID::dnStartHz,        "Start Hz",    ValueFormat::Hz,           "Lower boundary for broadband noise tracking.");
        addKnob(dnKnobs_, ParamID::dnEndHz,          "End Hz",      ValueFormat::Hz,           "Upper boundary for broadband noise tracking.");
        addKnob(dnKnobs_, ParamID::dnEdgeHz,         "Edge Hz",     ValueFormat::Hz,           "Cosine edge taper width for denoise band.");

        addKnob(dnKnobs_, ParamID::dnPsdSmoothMs,    "PSD Smooth",  ValueFormat::Milliseconds, "Smoothing time constant before minimum tracking.");
        addKnob(dnKnobs_, ParamID::dnMinwinMs,       "Min Window",  ValueFormat::Milliseconds, "Sliding minimum-statistics window length.");
        addKnob(dnKnobs_, ParamID::dnUpDbPerS,       "Rise Rate",   ValueFormat::DbPerSec,     "Maximum upward noise floor tracking rate.");
        addKnob(dnKnobs_, ParamID::dnAttackMs,       "Attack",      ValueFormat::Milliseconds, "Gain reduction attack time constant.");
        addKnob(dnKnobs_, ParamID::dnReleaseMs,      "Release",     ValueFormat::Milliseconds, "Gain reduction release time constant.");
        addKnob(dnKnobs_, ParamID::dnFreqSmoothBins, "Freq Smooth", ValueFormat::Bins,         "Frequency bin smoothing to eliminate musical noise chirps.");

        // Protection & M/S card
        addTog(prToggles_, ParamID::temporalMasking, "Temp Masking", "Forward temporal psychoacoustic masking decay after attacks.");
        addTog(prToggles_, ParamID::maskFlatGate,    "Flat Gate",    "Collapse temporal masking on sustained tonal whines.");
        addTog(prToggles_, ParamID::msProcess,       "Mid/Side",     "Full repair on Mid; scaled repair on Side to preserve stereo width.");
        addTog(prToggles_, ParamID::nuclearMode,     "Nuclear Cap",  "Raise combined attenuation safety cap from 12 dB to 48 dB.");

        addKnob(prKnobs_, ParamID::maskDecayMs,   "Mask Decay", ValueFormat::Milliseconds, "Forward psychoacoustic temporal masking decay time.");
        addKnob(prKnobs_, ParamID::totalAttCapDb, "Atten Cap",  ValueFormat::Decibels,     "Combined per-bin maximum attenuation cap across all stages.");
        addKnob(prKnobs_, ParamID::msSideScale,   "Side Scale", ValueFormat::Percent,      "Fraction of spectral repair applied to Side channel in M/S mode.");
        addKnob(prKnobs_, ParamID::fluxRangeDb,   "Flux Range", ValueFormat::Decibels,     "Transition ramp width for transient protection.");
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int shW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.45f);
        const int dnW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.35f);

        shimmerCard_.setBounds(r.removeFromLeft(shW));
        r.removeFromLeft(gap);
        denoiseCard_.setBounds(r.removeFromLeft(dnW));
        r.removeFromLeft(gap);
        protectCard_.setBounds(r);

        // Layout Shimmer
        {
            auto c = shimmerCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            shToggles_[0]->setBounds(topRow.removeFromLeft(126));
            topRow.removeFromLeft(8);
            shToggles_[1]->setBounds(topRow.removeFromLeft(116));
            c.removeFromTop(8);
            layoutKnobGrid(shKnobs_, c, 6, 2, 6, 10);
        }

        // Layout Denoise (6 + 5 clean 2-row grid)
        {
            auto c = denoiseCard_.contentBounds();
            c.removeFromTop(4);
            layoutKnobGrid(dnKnobs_, c, 6, 2, 4, 10);
        }

        // Layout Protection
        {
            auto c = protectCard_.contentBounds();
            auto tg = c.removeFromTop(54);
            const int halfW = (tg.getWidth() - 6) / 2;
            auto r1 = tg.removeFromTop(24);
            prToggles_[0]->setBounds(r1.removeFromLeft(halfW));
            r1.removeFromLeft(6);
            prToggles_[1]->setBounds(r1);
            tg.removeFromTop(6);
            auto r2 = tg.removeFromTop(24);
            prToggles_[2]->setBounds(r2.removeFromLeft(halfW));
            r2.removeFromLeft(6);
            prToggles_[3]->setBounds(r2);

            c.removeFromTop(8);
            layoutKnobGrid(prKnobs_, c, 2, 2, 8, 10);
        }
    }

private:
    ModuleCard shimmerCard_, denoiseCard_, protectCard_;
    std::vector<StudioKnob*> shKnobs_, dnKnobs_, prKnobs_;
    std::vector<StudioToggle*> shToggles_, prToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
};

// ============================================================================
// TAB 1: ADAPTIVE DE-RESONATOR, STATIONARY TIME-FLOOR & EXPANDER
// ============================================================================
class DeResExpanderPanel : public juce::Component {
public:
    DeResExpanderPanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : deresCard_("ADAPTIVE SMART DE-RESONATOR", "Persistent Narrowband Whistle & Resonance Surgery", Theme::accentAmber),
          floorCard_("STATIONARY TIME-FLOOR", "Constant Ringing Detector", Theme::accentAmber),
          expCard_("HF DOWNWARD EXPANDER", "Quiet-Passage Hiss Gate", Theme::accentAmber) {
        addAndMakeVisible(deresCard_);
        addAndMakeVisible(floorCard_);
        addAndMakeVisible(expCard_);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentAmber, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentAmber, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        addTog(deqToggles_, ParamID::deqInpaint,   "Mag Inpaint",     "Inpaint notched peaks to local median baseline instead of hard attenuation.");
        addTog(deqToggles_, ParamID::deqTimeFloor, "Time-Floor Mode", "Track always-loud stationary floor bins (ideal for Suno/Udio 3.5 kHz whine).");

        addKnob(deqKnobs_, ParamID::deres,             "Strength",    ValueFormat::Percent,      "Overall de-resonator notch depth.");
        addKnob(deqKnobs_, ParamID::deqStartHz,        "Start Hz",    ValueFormat::Hz,           "Lower scan frequency (drag directly on spectrum).");
        addKnob(deqKnobs_, ParamID::deqEndHz,          "End Hz",      ValueFormat::Hz,           "Upper scan frequency (drag directly on spectrum).");
        addKnob(deqKnobs_, ParamID::deqEdgeHz,         "Edge Soft",   ValueFormat::Hz,           "Cosine band-edge transition width.");
        addKnob(deqKnobs_, ParamID::deqThrDb,          "Threshold",   ValueFormat::Decibels,     "Excess prominence above local frequency median.");
        addKnob(deqKnobs_, ParamID::deqSlope,          "Slope",       ValueFormat::Slope,        "Notch depth multiplier above threshold.");
        addKnob(deqKnobs_, ParamID::deqMaxAttDb,       "Max Cut",     ValueFormat::Decibels,     "Safety cap on maximum per-bin notch depth.");

        addKnob(deqKnobs_, ParamID::deqFreqMedBins,    "Med Bins",    ValueFormat::Bins,         "Frequency median window (31-61 ideal for narrow whistles).");
        addKnob(deqKnobs_, ParamID::deqPersistMs,      "Persist ms",  ValueFormat::Milliseconds, "Persistence memory time distinguishing steady whines from melodies.");
        addKnob(deqKnobs_, ParamID::deqPersistThrDb,   "Persist Thr", ValueFormat::Decibels,     "Accumulated persistence level required to engage notch.");
        addKnob(deqKnobs_, ParamID::deqFreqSmoothBins, "Freq Smooth", ValueFormat::Bins,         "Smooths notch edges across neighboring bins.");
        addKnob(deqKnobs_, ParamID::deqTonalBoostDb,   "Tonal Prot",  ValueFormat::Decibels,     "Raises threshold in tonal passages to protect real instruments.");
        addKnob(deqKnobs_, ParamID::deqDensityLo,      "Density Lo",  ValueFormat::Percent,      "Sparse peak density for full processing.");
        addKnob(deqKnobs_, ParamID::deqDensityHi,      "Density Hi",  ValueFormat::Percent,      "Dense harmonic threshold to back off notches.");

        // Time-Floor card
        addKnob(flKnobs_, ParamID::deqFloorSmoothMs,   "Floor Smooth", ValueFormat::Milliseconds, "PSD smoothing time constant for stationary floor tracking.");
        addKnob(flKnobs_, ParamID::deqFloorRiseDbPerS, "Rise Rate",    ValueFormat::DbPerSec,     "Bounded floor rise speed (lower = stricter stationary detection).");
        addKnob(flKnobs_, ParamID::deqFloorThrDb,      "Floor Excess", ValueFormat::Decibels,     "dB above local frequency floor required for stationary line cut.");

        // Expander card
        addTog(expToggles_, ParamID::expander, "Enable Expander", "Attenuate quiet residual high-frequency hiss below threshold.");
        addKnob(expKnobs_, ParamID::expStartHz,     "Start Hz",  ValueFormat::Hz,           "Expander band lower frequency.");
        addKnob(expKnobs_, ParamID::expEndHz,       "End Hz",    ValueFormat::Hz,           "Expander band upper frequency.");
        addKnob(expKnobs_, ParamID::expThresholdDb, "Threshold", ValueFormat::Decibels,     "Band RMS threshold below which downward expansion engages.");
        addKnob(expKnobs_, ParamID::expRatio,       "Ratio",     ValueFormat::Ratio,        "Downward expansion ratio (2:1 gentle, 4:1 strong).");
        addKnob(expKnobs_, ParamID::expAttackMs,    "Attack",    ValueFormat::Milliseconds, "Expansion attack envelope speed.");
        addKnob(expKnobs_, ParamID::expReleaseMs,   "Release",   ValueFormat::Milliseconds, "Expansion release envelope speed.");
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int deqW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.57f);
        const int flW  = static_cast<int>(static_cast<float>(r.getWidth()) * 0.17f);

        deresCard_.setBounds(r.removeFromLeft(deqW));
        r.removeFromLeft(gap);
        floorCard_.setBounds(r.removeFromLeft(flW));
        r.removeFromLeft(gap);
        expCard_.setBounds(r);

        {
            auto c = deresCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            deqToggles_[0]->setBounds(topRow.removeFromLeft(118));
            topRow.removeFromLeft(8);
            deqToggles_[1]->setBounds(topRow.removeFromLeft(142));
            c.removeFromTop(8);
            layoutKnobGrid(deqKnobs_, c, 7, 2, 5, 10);
        }
        {
            auto c = floorCard_.contentBounds();
            c.removeFromTop(8);
            layoutKnobGrid(flKnobs_, c, 1, 3, 6, 6);
        }
        {
            auto c = expCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            expToggles_[0]->setBounds(topRow.removeFromLeft(146));
            c.removeFromTop(8);
            layoutKnobGrid(expKnobs_, c, 3, 2, 6, 10);
        }
    }

private:
    ModuleCard deresCard_, floorCard_, expCard_;
    std::vector<StudioKnob*> deqKnobs_, flKnobs_, expKnobs_;
    std::vector<StudioToggle*> deqToggles_, expToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
};

// ============================================================================
// TAB 2: PHASE REPAIR, SWISH, DECORRELATION & CAUSAL HPSS
// ============================================================================
class PhaseHpssPanel : public juce::Component {
public:
    PhaseHpssPanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : swishCard_("ADAPTIVE SWISH PHASE REPAIR", "Inter-Frame & Inter-Bin Phasor Coherence", Theme::accentViolet),
          blurCard_("PHASE BLUR & HF DECORRELATE", "Metallic Dispersion & Stereo De-Lock", Theme::accentViolet),
          hpssCard_("CAUSAL HPSS PROTECTION", "Harmonic/Percussive Drum Guard", Theme::accentViolet) {
        addAndMakeVisible(swishCard_);
        addAndMakeVisible(blurCard_);
        addAndMakeVisible(hpssCard_);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentViolet, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentViolet, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        // Swish
        addKnob(swKnobs_, ParamID::swishRepair,       "Strength",   ValueFormat::Percent, "Adaptive phase coherence smoothing targeting watery AI swish.");
        addKnob(swKnobs_, ParamID::swishStartHz,      "Start Hz",   ValueFormat::Hz,      "Lower edge of swish repair band (drag on spectrum).");
        addKnob(swKnobs_, ParamID::swishEndHz,        "End Hz",     ValueFormat::Hz,      "Upper edge of swish repair band (drag on spectrum).");
        addKnob(swKnobs_, ParamID::swishTimeAmt,      "Time Amt",   ValueFormat::Percent, "Inter-frame temporal phasor smoothing weight.");
        addKnob(swKnobs_, ParamID::swishFreqAmt,      "Freq Amt",   ValueFormat::Percent, "Inter-bin spectral phasor smoothing weight.");
        addKnob(swKnobs_, ParamID::swishTimeWin,      "Time Win",   ValueFormat::Bins,    "Causal frame window for temporal phasor averaging.");
        addKnob(swKnobs_, ParamID::swishFreqWin,      "Freq Win",   ValueFormat::Bins,    "Frequency bin window for spectral phasor averaging.");
        addKnob(swKnobs_, ParamID::swishTransProtect, "Trans Prot", ValueFormat::Percent, "Protects sharp transients from phase smearing.");
        addKnob(swKnobs_, ParamID::swishHarmProtect,  "Harm Prot",  ValueFormat::Percent, "Reduces smoothing on clean sustained harmonics.");

        // Phase Blur + HF Decorrelate
        addTog(pbToggles_, ParamID::pbHarmonicOnly, "Blur Harmonic Only", "Restrict phase blur dispersion to harmonic bins via HPSS mask.");
        addKnob(pbKnobs_, ParamID::phaseBlur,     "Blur Amt",    ValueFormat::Percent, "Bounded phase dispersion softening metallic high-Q ringing.");
        addKnob(pbKnobs_, ParamID::pbStartHz,     "Blur Start",  ValueFormat::Hz,      "Phase blur band start frequency.");
        addKnob(pbKnobs_, ParamID::pbEndHz,       "Blur End",    ValueFormat::Hz,      "Phase blur band end frequency.");
        addKnob(pbKnobs_, ParamID::hfDecorrelate, "Decorr Amt",  ValueFormat::Percent, "Break synthetic L/R high-frequency phase lock on stereo AI renders.");
        addKnob(pbKnobs_, ParamID::hfDecStartHz,  "Decorr Lo",   ValueFormat::Hz,      "HF decorrelation lower frequency.");
        addKnob(pbKnobs_, ParamID::hfDecEndHz,    "Decorr Hi",   ValueFormat::Hz,      "HF decorrelation upper frequency.");

        // Causal HPSS
        addTog(hpToggles_, ParamID::hpss,             "Enable HPSS",   "Enable 2D median Harmonic/Percussive separation mask across stages.");
        addTog(hpToggles_, ParamID::hpssHarmonicOnly, "Harmonic Only", "Target sustained harmonic artifacts while leaving drum hits untouched.");
        addKnob(hpKnobs_, ParamID::hpssStartHz,     "Start Hz",     ValueFormat::Hz,      "HPSS reference start frequency.");
        addKnob(hpKnobs_, ParamID::hpssEndHz,       "End Hz",       ValueFormat::Hz,      "HPSS reference end frequency.");
        addKnob(hpKnobs_, ParamID::hpssProtectPerc, "Prot Perc",    ValueFormat::Percent, "Additional depth pullback on percussive cymbal/snare bins.");
        addKnob(hpKnobs_, ParamID::hpssTimeFrames,  "Time Frames",  ValueFormat::Bins,    "Causal temporal median length for harmonic separation.");
        addKnob(hpKnobs_, ParamID::hpssFreqBins,    "Freq Bins",    ValueFormat::Bins,    "Spectral median width for percussive separation.");
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int swW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.43f);
        const int pbW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.29f);

        swishCard_.setBounds(r.removeFromLeft(swW));
        r.removeFromLeft(gap);
        blurCard_.setBounds(r.removeFromLeft(pbW));
        r.removeFromLeft(gap);
        hpssCard_.setBounds(r);

        {
            auto c = swishCard_.contentBounds();
            c.removeFromTop(6);
            layoutKnobGrid(swKnobs_, c, 5, 2, 6, 12);
        }
        {
            auto c = blurCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            pbToggles_[0]->setBounds(topRow.removeFromLeft(152));
            c.removeFromTop(8);
            layoutKnobGrid(pbKnobs_, c, 3, 2, 6, 10);
        }
        {
            auto c = hpssCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            hpToggles_[0]->setBounds(topRow.removeFromLeft(116));
            topRow.removeFromLeft(8);
            hpToggles_[1]->setBounds(topRow.removeFromLeft(124));
            c.removeFromTop(8);
            layoutKnobGrid(hpKnobs_, c, 3, 2, 6, 10);
        }
    }

private:
    ModuleCard swishCard_, blurCard_, hpssCard_;
    std::vector<StudioKnob*> swKnobs_, pbKnobs_, hpKnobs_;
    std::vector<StudioToggle*> pbToggles_, hpToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
};

// ============================================================================
// TAB 3: TONAL SELF-CONSISTENCY (QIFFT + HERMITE) & HF RESYNTHESIS
// ============================================================================
class TonalHfPanel : public juce::Component {
public:
    TonalHfPanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : tonalCard_("TONAL SELF-CONSISTENCY", "QIFFT Partial Tracking + Alternating-Median Field + Cubic Hermite", Theme::accentIndigo),
          hfCard_("HIGH-FREQUENCY HARMONIC RESYNTHESIS", "LR4 Crossover + Nonlinear Exciter + Confidence Blend", Theme::accentIndigo) {
        addAndMakeVisible(tonalCard_);
        addAndMakeVisible(hfCard_);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentIndigo, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentIndigo, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        addKnob(tonalKnobs_, ParamID::tonalRepair,        "Repair Amount", ValueFormat::Percent, "Strength of self-referenced sinusoidal pitch wander stabilization.");
        addKnob(tonalKnobs_, ParamID::tonalMaxShiftCents, "Max Shift",     ValueFormat::Cents,   "Hard bound in cents on any single partial correction.");

        addTog(hfToggles_, ParamID::hfResynth,         "Enable HF Resynth",       "Regenerate clean top-end air from clean mid-band harmonics.");
        addTog(hfToggles_, ParamID::hfConfidenceBlend, "Confidence-Masked Blend", "Only blend resynthesized HF when shimmer/de-res artifact confidence is high.");

        addKnob(hfKnobs_, ParamID::hfMix,      "HF Mix",      ValueFormat::Percent, "Blend amount of regenerated high-frequency overtones.");
        addKnob(hfKnobs_, ParamID::hfDrive,    "Drive",       ValueFormat::Slope,   "Tanh harmonic exciter saturation drive.");
        addKnob(hfKnobs_, ParamID::hfLpHz,     "Base LP Hz",  ValueFormat::Hz,      "LR4 crossover cutoff retaining clean original low/mid band.");
        addKnob(hfKnobs_, ParamID::hfHpHz,     "Regen HP Hz", ValueFormat::Hz,      "LR4 high-pass starting frequency for regenerated harmonics.");
        addKnob(hfKnobs_, ParamID::hfSrcLoHz,  "Source Lo",   ValueFormat::Hz,      "Lower edge of clean mid-band exciter source.");
        addKnob(hfKnobs_, ParamID::hfSrcHiHz,  "Source Hi",   ValueFormat::Hz,      "Upper edge of clean mid-band exciter source.");
        addKnob(hfKnobs_, ParamID::hfTiltLpHz, "Air Tilt LP", ValueFormat::Hz,      "1st-order natural air roll-off filter on synthesized HF.");
    }

    void updateTelemetry(const TelemetryFrame& f) noexcept {
        tel_ = f;
        repaint();
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int leftW = static_cast<int>(static_cast<float>(r.getWidth()) * 0.44f);
        tonalCard_.setBounds(r.removeFromLeft(leftW));
        r.removeFromLeft(gap);
        hfCard_.setBounds(r);

        {
            auto c = tonalCard_.contentBounds();
            auto leftKnobs = c.removeFromLeft(190);
            layoutKnobGrid(tonalKnobs_, leftKnobs.reduced(4, 16), 2, 1, 10, 8);
            c.removeFromLeft(8);
            fieldMonitorRect_ = c.reduced(2, 4);
        }
        {
            auto c = hfCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            hfToggles_[0]->setBounds(topRow.removeFromLeft(152));
            topRow.removeFromLeft(8);
            hfToggles_[1]->setBounds(topRow.removeFromLeft(190));
            c.removeFromTop(8);
            layoutKnobGrid(hfKnobs_, c, 4, 2, 8, 10);
        }
    }

    void paintOverChildren(juce::Graphics& g) override {
        if (fieldMonitorRect_.isEmpty()) return;
        const auto b = fieldMonitorRect_.toFloat();
        g.setColour(Theme::bgWell);
        g.fillRoundedRectangle(b, 6.0f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(b, 6.0f, 1.0f);

        auto area = fieldMonitorRect_.reduced(10, 8);
        g.setFont(Theme::fontSection(10.0f));
        g.setColour(Theme::accentIndigo);
        g.drawText("LIVE HARMONIC FIELD TELEMETRY", area.removeFromTop(16), juce::Justification::centredLeft);

        // 4 live metric tiles
        auto statsRow = area.removeFromTop(42);
        const int tw = (statsRow.getWidth() - 12) / 4;
        auto drawMini = [&](juce::Rectangle<int> tr, const juce::String& k, const juce::String& v, juce::Colour col) {
            g.setColour(Theme::bgCard);
            g.fillRoundedRectangle(tr.toFloat(), 4.0f);
            g.setFont(Theme::fontLabel(9.0f));
            g.setColour(Theme::textMuted);
            g.drawText(k, tr.removeFromTop(16), juce::Justification::centred);
            g.setFont(Theme::fontMono(12.0f, true));
            g.setColour(col);
            g.drawText(v, tr, juce::Justification::centred);
        };
        drawMini(statsRow.removeFromLeft(tw), "PARTIALS", juce::String(tel_.numPartials), Theme::textPrimary);
        statsRow.removeFromLeft(4);
        drawMini(statsRow.removeFromLeft(tw), "FAMILIES", juce::String(tel_.numFamilies),
                 tel_.numFamilies > 0 ? Theme::accentIndigo : Theme::textMuted);
        statsRow.removeFromLeft(4);
        drawMini(statsRow.removeFromLeft(tw), "CORRECTED", juce::String(tel_.changedPartials),
                 tel_.changedPartials > 0 ? Theme::accentViolet : Theme::textMuted);
        statsRow.removeFromLeft(4);
        drawMini(statsRow, "MED ERR", juce::String(tel_.medianDisagreementCents, 1) + "ct", Theme::accentCyan);

        area.removeFromTop(8);

        // Live partial pitch-correction deviation bars
        const auto viz = area.toFloat();
        g.setColour(Theme::bgDeep);
        g.fillRoundedRectangle(viz, 4.0f);
        g.setColour(Theme::borderSubtle.withAlpha(0.7f));
        g.drawRoundedRectangle(viz, 4.0f, 0.8f);
        const float midY = viz.getCentreY();
        g.setColour(Theme::gridLineMajor);
        g.drawHorizontalLine(static_cast<int>(midY), viz.getX() + 32.0f, viz.getRight() - 6.0f);

        g.setFont(Theme::fontMono(8.5f));
        g.setColour(Theme::textMuted);
        g.drawText("+25", static_cast<int>(viz.getX()) + 4, static_cast<int>(viz.getY()) + 4, 24, 12, juce::Justification::centredRight);
        g.drawText("0ct", static_cast<int>(viz.getX()) + 4, static_cast<int>(midY) - 6, 24, 12, juce::Justification::centredRight);
        g.drawText("-25", static_cast<int>(viz.getX()) + 4, static_cast<int>(viz.getBottom()) - 16, 24, 12, juce::Justification::centredRight);

        const int count = std::min(tel_.numPartials, 16);
        if (count == 0) {
            g.setFont(Theme::fontLabel(10.5f));
            g.setColour(Theme::textMuted);
            g.drawText("Awaiting resolved harmonic families (>= 4 simultaneous partials)...",
                       area.withTrimmedLeft(34), juce::Justification::centred);
        } else {
            const float plotLeft = viz.getX() + 36.0f;
            const float plotW = std::max(20.0f, viz.getWidth() - 44.0f);
            const float stepW = plotW / static_cast<float>(std::max(count, 8));
            for (int i = 0; i < count; ++i) {
                const float shift = juce::jlimit(-25.0f, 25.0f, tel_.partialShiftCents[static_cast<size_t>(i)]);
                const float x = plotLeft + static_cast<float>(i) * stepW;
                const float barH = (shift / 25.0f) * (viz.getHeight() * 0.40f);
                const float y0 = std::min(midY, midY - barH);
                const float h = std::max(3.0f, std::abs(barH));
                g.setColour(std::abs(shift) > 0.2f ? Theme::accentViolet : Theme::accentIndigo.withAlpha(0.65f));
                g.fillRoundedRectangle(x + 3.0f, y0, std::max(5.0f, stepW - 8.0f), h, 2.0f);
            }
        }
    }

private:
    ModuleCard tonalCard_, hfCard_;
    std::vector<StudioKnob*> tonalKnobs_, hfKnobs_;
    std::vector<StudioToggle*> hfToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
    juce::Rectangle<int> fieldMonitorRect_;
    TelemetryFrame tel_{};
};

// ============================================================================
// TAB 4: SOUND GOODIZER (5-BAND EQ, PUNCH, MONO SUB, STEREO & HARMONIC SHEEN)
// ============================================================================
class SoundGoodizerPanel : public juce::Component {
public:
    SoundGoodizerPanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : eqCard_("PERCEPTUAL TONAL BALANCE", "5-Band Smooth Log-Gaussian EQ", Theme::accentEmerald),
          punchCard_("TRANSIENT PUNCH & LOW-END", "Microdynamic Attack & Mono Sub", Theme::accentEmerald),
          stereoCard_("STEREO, HARMONICS & SPATIAL", "Translation-Safe Width & Overtone Sheen", Theme::accentEmerald) {
        addAndMakeVisible(eqCard_);
        addAndMakeVisible(punchCard_);
        addAndMakeVisible(stereoCard_);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentEmerald, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentEmerald, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        // Tonal balance strength + 5 vertical EQ faders
        tbStrength_ = std::make_unique<StudioKnob>(apvts, ParamID::tonalBalance, "EQ Strength", ValueFormat::Percent,
            Theme::accentEmerald, "Master strength scaling all 5 perceptual tonal balance bands.", tip);
        addAndMakeVisible(*tbStrength_);

        auto addFader = [&](const char* id, const char* name, const char* freq, const char* help) {
            auto f = std::make_unique<StudioEqFader>(apvts, id, name, freq, Theme::accentEmerald, help, tip);
            addAndMakeVisible(*f);
            eqFaders_.push_back(std::move(f));
        };
        addFader(ParamID::tbLowDb,      "LOW",   "120 Hz",  "Sub & bass body balance (40-250 Hz).");
        addFader(ParamID::tbLowMidDb,   "L-MID", "400 Hz",  "Warmth vs boxiness/de-mud (200-900 Hz).");
        addFader(ParamID::tbMidDb,      "MID",   "1.5 kHz", "Vocal & melodic presence (700-3000 Hz).");
        addFader(ParamID::tbPresenceDb, "PRES",  "4.5 kHz", "Clarity & bite vs harshness (2.5-8 kHz).");
        addFader(ParamID::tbAirDb,      "AIR",   "12 kHz",  "Top-end openness & air sheen (>7 kHz).");

        // Punch & Low-End
        addTog(plToggles_, ParamID::bassMono, "Mono Bass", "Smoothly collapses sub-bass Side energy to mono below cutoff.");
        addKnob(plKnobs_, ParamID::transientPunch,     "Punch Str",  ValueFormat::Percent,  "Microdynamic attack restoration strength.");
        addKnob(plKnobs_, ParamID::punchAttackBoostDb, "Max Boost",  ValueFormat::Decibels, "Maximum transient expansion gain on drum/pluck attacks.");
        addKnob(plKnobs_, ParamID::punchLow,           "Kick Focus", ValueFormat::Percent,  "Low-end kick attack weighting (40-250 Hz).");
        addKnob(plKnobs_, ParamID::punchHigh,          "Snap Focus", ValueFormat::Percent,  "High-end snare/pluck snap weighting (2-10 kHz).");
        addKnob(plKnobs_, ParamID::bassMonoHz,         "Mono Hz",    ValueFormat::Hz,       "Frequency below which Side energy rolls into mono.");
        addKnob(plKnobs_, ParamID::bassTighten,        "Tighten",    ValueFormat::Percent,  "Attenuates non-harmonic boom overhang tail without cutting sustained notes.");

        // Stereo, Harmonics & Spatial Engineering
        addTog(stToggles_, ParamID::enhance,        "Enhance Master",  "Master enable for spatial alignment, spectral carver, and Sound Goodizer.");
        addTog(stToggles_, ParamID::stereoSafeMono, "Safe Mono",       "Suppresses anti-phase Side amplification while preserving exact mono downmix.");
        addTog(stToggles_, ParamID::alignLr,        "L/R Delay Align", "Causal cross-correlation micro-delay aligner (+/-3 ms) fixing comb-filtering.");
        addTog(stToggles_, ParamID::balanceLr,      "L/R Spec Bal",    "Symmetrically balances L/R long-term spectral tilt (+/-3 dB max).");
        addTog(stToggles_, ParamID::dynamicCarver,  "Spec Carver",     "Dynamically carves resonant buildups exceeding target mastering curve.");

        addKnob(stKnobs_, ParamID::stereoWidth,     "Width",      ValueFormat::WidthPct, "Mono-invariant stereo width scaling (100% = neutral).");
        addKnob(stKnobs_, ParamID::harmonicEnhance, "Harm Sheen", ValueFormat::Percent,  "Phase-coherent 2nd/3rd/4th musical overtone exciter.");
        addKnob(stKnobs_, ParamID::harmonicStartHz, "Harm Start", ValueFormat::Hz,       "Start frequency above which harmonic overtones are synthesized.");
        addKnob(stKnobs_, ParamID::carverSlope,     "Carve Slope",ValueFormat::DbPerOct, "Target mastering slope for Dynamic Spectral Carver (-3.5 dB/oct default).");
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int w1 = static_cast<int>(static_cast<float>(r.getWidth()) * 0.35f);
        const int w2 = static_cast<int>(static_cast<float>(r.getWidth()) * 0.32f);

        eqCard_.setBounds(r.removeFromLeft(w1));
        r.removeFromLeft(gap);
        punchCard_.setBounds(r.removeFromLeft(w2));
        r.removeFromLeft(gap);
        stereoCard_.setBounds(r);

        // Layout EQ Card
        {
            auto c = eqCard_.contentBounds();
            auto leftCol = c.removeFromLeft(88);
            tbStrength_->setBounds(leftCol.withSizeKeepingCentre(82, 102));
            c.removeFromLeft(6);
            const int fw = c.getWidth() / 5;
            for (size_t i = 0; i < eqFaders_.size(); ++i)
                eqFaders_[i]->setBounds(c.removeFromLeft(fw).reduced(2, 2));
        }

        // Layout Punch & Low-End Card
        {
            auto c = punchCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            plToggles_[0]->setBounds(topRow.removeFromLeft(116));
            c.removeFromTop(8);
            layoutKnobGrid(plKnobs_, c, 3, 2, 6, 10);
        }

        // Layout Stereo & Spatial Card
        {
            auto c = stereoCard_.contentBounds();
            auto tg = c.removeFromTop(54);
            const int wA = (tg.getWidth() - 12) / 3;
            auto r1 = tg.removeFromTop(24);
            stToggles_[0]->setBounds(r1.removeFromLeft(wA)); r1.removeFromLeft(6);
            stToggles_[1]->setBounds(r1.removeFromLeft(wA)); r1.removeFromLeft(6);
            stToggles_[2]->setBounds(r1);
            tg.removeFromTop(6);
            auto r2 = tg.removeFromTop(24);
            const int wB = (tg.getWidth() - 6) / 2;
            stToggles_[3]->setBounds(r2.removeFromLeft(wB)); r2.removeFromLeft(6);
            stToggles_[4]->setBounds(r2);

            c.removeFromTop(10);
            layoutKnobGrid(stKnobs_, c, 4, 1, 6, 8);
        }
    }

private:
    ModuleCard eqCard_, punchCard_, stereoCard_;
    std::unique_ptr<StudioKnob> tbStrength_;
    std::vector<std::unique_ptr<StudioEqFader>> eqFaders_;
    std::vector<StudioKnob*> plKnobs_, stKnobs_;
    std::vector<StudioToggle*> plToggles_, stToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
};

// ============================================================================
// TAB 5: DELIVERY MASTERING, BS.1770 LUFS LEVELER & TRUE-PEAK PDR LIMITER
// ============================================================================
class MasteringPanel : public juce::Component {
public:
    MasteringPanel(juce::AudioProcessorValueTreeState& apvts, TooltipCallback tip)
        : condCard_("CONDITIONING & LUFS LEVELER", "DC Remove, Subsonic HPF & BS.1770 Auto-Level", Theme::accentCoral),
          limCard_("OVERSAMPLED TRUE-PEAK PDR LIMITER", "Polyphase Inter-Sample Ceiling & Lookahead", Theme::accentCoral),
          monCard_("BROADCAST LOUDNESS & GR TELEMETRY", "Live EBU R128 / ITU-R BS.1770-4 Monitor", Theme::accentCoral) {
        addAndMakeVisible(condCard_);
        addAndMakeVisible(limCard_);
        addAndMakeVisible(monCard_);

        lufsHist_.fill(-70.0f);
        grHist_.fill(0.0f);

        auto addKnob = [&](std::vector<StudioKnob*>& list, const char* id, const char* lbl,
                           ValueFormat fmt, const char* help) {
            auto k = std::make_unique<StudioKnob>(apvts, id, lbl, fmt, Theme::accentCoral, help, tip);
            addAndMakeVisible(*k);
            list.push_back(k.get());
            ownedKnobs_.push_back(std::move(k));
        };
        auto addTog = [&](std::vector<StudioToggle*>& list, const char* id, const char* lbl, const char* help) {
            auto t = std::make_unique<StudioToggle>(apvts, id, lbl, Theme::accentCoral, help, tip);
            addAndMakeVisible(*t);
            list.push_back(t.get());
            ownedToggles_.push_back(std::move(t));
        };

        addTog(condToggles_, ParamID::masterEnabled, "Enable Mastering", "Engage full delivery mastering chain (HPF, LUFS leveler, true-peak limiter).");
        addTog(condToggles_, ParamID::dcRemove,      "DC Remove",        "Remove inaudible DC offset prior to limiting.");
        addTog(condToggles_, ParamID::autoLevel,     "LUFS Auto-Level",  "Smoothly ride pre-limiter gain toward Target LUFS.");

        addKnob(condKnobs_, ParamID::hpHz,           "Sub HPF",    ValueFormat::Hz,       "2nd-order Butterworth subsonic high-pass filter (0 Hz disables).");
        addKnob(condKnobs_, ParamID::targetLufs,     "Target LUFS",ValueFormat::Lufs,     "BS.1770 target loudness (-14 streaming, -10 hot).");
        addKnob(condKnobs_, ParamID::outputTrimDb,   "Out Trim",   ValueFormat::SignedDb, "Manual pre-limiter output gain trim.");
        addKnob(condKnobs_, ParamID::normMaxGainDb,  "Max Boost",  ValueFormat::Decibels, "Upper bound on Auto-Level upward gain.");
        addKnob(condKnobs_, ParamID::normMaxAttenDb, "Max Cut",    ValueFormat::Decibels, "Lower bound on Auto-Level attenuation.");

        // Limiter Oversampling combo + 3 hero knobs
        osLabel_.setText("TRUE-PEAK OVERSAMPLING", juce::dontSendNotification);
        osLabel_.setFont(Theme::fontSection(10.0f));
        osLabel_.setColour(juce::Label::textColourId, Theme::textSecondary);
        addAndMakeVisible(osLabel_);

        osBox_.addItem("1x (Sample Peak)", 1);
        osBox_.addItem("2x Oversampled",   2);
        osBox_.addItem("4x True-Peak (Recommended)", 3);
        addAndMakeVisible(osBox_);
        osAttach_ = std::make_unique<juce::AudioProcessorValueTreeState::ComboBoxAttachment>(apvts, ParamID::tpOs, osBox_);

        addKnob(limKnobs_, ParamID::ceilingDbtp,    "Ceiling dBTP", ValueFormat::Dbtp,         "Strict inter-sample true-peak ceiling (-1.0 dBTP for streaming).");
        addKnob(limKnobs_, ParamID::limLookaheadMs, "Lookahead",    ValueFormat::Milliseconds, "Lookahead window for transparent transient limiting.");
        addKnob(limKnobs_, ParamID::limReleaseMs,   "PDR Release",  ValueFormat::Milliseconds, "Program-Dependent slow release envelope (15 ms fast auto-blends).");
    }

    void updateTelemetry(const TelemetryFrame& f) noexcept {
        tel_ = f;
        if (!histPrimed_ && f.lufsShortTerm > -69.0f) {
            lufsHist_.fill(f.lufsShortTerm);
            grHist_.fill(f.limiterGrDb);
            histPrimed_ = true;
        }
        lufsHist_[static_cast<size_t>(histWrite_)] = f.lufsShortTerm;
        grHist_[static_cast<size_t>(histWrite_)]   = f.limiterGrDb;
        histWrite_ = (histWrite_ + 1) % kHistPoints;
        repaint();
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int gap = 8;
        const int w1 = static_cast<int>(static_cast<float>(r.getWidth()) * 0.36f);
        const int w2 = static_cast<int>(static_cast<float>(r.getWidth()) * 0.29f);

        condCard_.setBounds(r.removeFromLeft(w1));
        r.removeFromLeft(gap);
        limCard_.setBounds(r.removeFromLeft(w2));
        r.removeFromLeft(gap);
        monCard_.setBounds(r);

        {
            auto c = condCard_.contentBounds();
            auto topRow = c.removeFromTop(24);
            const int tw = (topRow.getWidth() - 12) / 3;
            condToggles_[0]->setBounds(topRow.removeFromLeft(tw)); topRow.removeFromLeft(6);
            condToggles_[1]->setBounds(topRow.removeFromLeft(tw)); topRow.removeFromLeft(6);
            condToggles_[2]->setBounds(topRow);
            c.removeFromTop(10);
            layoutKnobGrid(condKnobs_, c, 3, 2, 8, 10);
        }
        {
            auto c = limCard_.contentBounds();
            auto osRow = c.removeFromTop(26);
            osLabel_.setBounds(osRow.removeFromLeft(152));
            osBox_.setBounds(osRow);
            c.removeFromTop(16);
            layoutKnobGrid(limKnobs_, c.reduced(4, 14), 3, 1, 10, 8);
        }
        {
            monitorRect_ = monCard_.contentBounds().reduced(2, 2);
        }
    }

    void paintOverChildren(juce::Graphics& g) override {
        if (monitorRect_.isEmpty()) return;
        auto area = monitorRect_;

        // Top 4 large broadcast readout tiles
        auto topRow = area.removeFromTop(48);
        const int tw = (topRow.getWidth() - 12) / 4;
        auto drawTile = [&](juce::Rectangle<int> tr, const juce::String& k, const juce::String& v, juce::Colour col) {
            g.setColour(Theme::bgWell);
            g.fillRoundedRectangle(tr.toFloat(), 5.0f);
            g.setColour(Theme::borderSubtle);
            g.drawRoundedRectangle(tr.toFloat(), 5.0f, 0.8f);
            g.setFont(Theme::fontSection(9.0f));
            g.setColour(Theme::textMuted);
            g.drawText(k, tr.removeFromTop(16), juce::Justification::centred);
            g.setFont(Theme::fontMono(13.0f, true));
            g.setColour(col);
            g.drawText(v, tr, juce::Justification::centred);
        };
        auto fmtL = [](float v) { return (v <= -69.5f) ? "-inf" : juce::String(v, 1); };
        drawTile(topRow.removeFromLeft(tw), "INTEG LUFS", fmtL(tel_.lufsIntegrated), Theme::accentEmerald);
        topRow.removeFromLeft(4);
        drawTile(topRow.removeFromLeft(tw), "SHORT LUFS", fmtL(tel_.lufsShortTerm),  Theme::accentCyan);
        topRow.removeFromLeft(4);
        drawTile(topRow.removeFromLeft(tw), "AUTO GAIN",  (tel_.autoLevelGainDb >= 0.0f ? "+" : "") + juce::String(tel_.autoLevelGainDb, 1), Theme::accentAmber);
        topRow.removeFromLeft(4);
        drawTile(topRow,                    "LIM GR",     "-" + juce::String(tel_.limiterGrDb, 1) + "dB", Theme::accentCoral);

        area.removeFromTop(8);

        // Scrolling LUFS & Limiter GR history graph
        const auto plot = area.toFloat();
        g.setColour(Theme::bgDeep);
        g.fillRoundedRectangle(plot, 6.0f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(plot, 6.0f, 1.0f);

        // Reference line at -14 LUFS
        const float yRef14 = plot.getBottom() - juce::jlimit(0.0f, 1.0f, (-14.0f + 42.0f) / 42.0f) * plot.getHeight();
        g.setColour(Theme::accentEmerald.withAlpha(0.35f));
        g.drawHorizontalLine(static_cast<int>(yRef14), plot.getX() + 2.0f, plot.getRight() - 2.0f);

        juce::Path lufsPath, grPath;
        for (int i = 0; i < kHistPoints; ++i) {
            const int idx = (histWrite_ + i) % kHistPoints;
            const float x = plot.getX() + (static_cast<float>(i) / static_cast<float>(kHistPoints - 1)) * plot.getWidth();
            const float lNorm = juce::jlimit(0.0f, 1.0f, (lufsHist_[static_cast<size_t>(idx)] + 42.0f) / 42.0f);
            const float yL = plot.getBottom() - lNorm * (plot.getHeight() - 8.0f) - 4.0f;
            const float gNorm = juce::jlimit(0.0f, 1.0f, grHist_[static_cast<size_t>(idx)] / 12.0f);
            const float yG = plot.getY() + 2.0f + gNorm * (plot.getHeight() * 0.45f);
            if (i == 0) { lufsPath.startNewSubPath(x, yL); grPath.startNewSubPath(x, yG); }
            else        { lufsPath.lineTo(x, yL);          grPath.lineTo(x, yG); }
        }
        g.setColour(Theme::accentCyan.withAlpha(0.85f));
        g.strokePath(lufsPath, juce::PathStrokeType(1.6f));
        g.setColour(Theme::accentCoral.withAlpha(0.85f));
        g.strokePath(grPath, juce::PathStrokeType(1.5f));

        g.setFont(Theme::fontMono(9.0f));
        g.setColour(Theme::accentEmerald.withAlpha(0.75f));
        g.drawText("-14 LUFS", static_cast<int>(plot.getX()) + 6, static_cast<int>(yRef14) - 12, 64, 12, juce::Justification::centredLeft);
    }

private:
    static constexpr int kHistPoints = 128;

    ModuleCard condCard_, limCard_, monCard_;
    std::vector<StudioKnob*> condKnobs_, limKnobs_;
    std::vector<StudioToggle*> condToggles_;
    std::vector<std::unique_ptr<StudioKnob>> ownedKnobs_;
    std::vector<std::unique_ptr<StudioToggle>> ownedToggles_;
    juce::Label osLabel_;
    juce::ComboBox osBox_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ComboBoxAttachment> osAttach_;

    juce::Rectangle<int> monitorRect_;
    TelemetryFrame tel_{};
    std::array<float, kHistPoints> lufsHist_{};
    std::array<float, kHistPoints> grHist_{};
    int histWrite_ = 0;
    bool histPrimed_ = false;
};

} // namespace deshimmer::ui
