#pragma once

#include "PluginParams.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <map>
#include <string>
#include <vector>

namespace deshimmer {

struct PresetEntry {
    juce::String name;
    juce::String category;
    juce::String description;
    std::map<juce::String, float> values; // raw (unnormalized) parameter values
};

// ============================================================================
// Factory Preset Library
// Includes all 17 canonical presets from src/deshimmer/ui/presets.py +
// studio Sound Goodizer & AI Mastering presets!
// ============================================================================
inline const std::vector<PresetEntry>& getFactoryPresets() {
    static const std::vector<PresetEntry> presets = {
        {
            "01 - Bypass (Reference Null)",
            "Utility",
            "Mix = 0% (fully dry latency-aligned pass-through). Exact null sanity check.",
            {
                {ParamID::mix, 0.0f}, {ParamID::auditionMode, 0.0f}, {ParamID::noiseResynth, 0.0f},
                {ParamID::denoise, 0.0f}, {ParamID::deres, 0.0f}, {ParamID::masterEnabled, 0.0f},
                {ParamID::tonalRepair, 0.0f}, {ParamID::enhance, 0.0f}
            }
        },
        {
            "02 - Default Shimmer (Recommended Start)",
            "Shimmer",
            "Conservative AI shimmer suppression in 5.1-7.2 kHz with tonal self-consistency active.",
            {
                {ParamID::mix, 1.0f}, {ParamID::startHz, 5100.0f}, {ParamID::endHz, 7200.0f},
                {ParamID::thrDb, 8.0f}, {ParamID::slope, 0.6f}, {ParamID::tonalRepair, 0.5f}
            }
        },
        {
            "03 - Gentle Shimmer",
            "Shimmer",
            "Higher threshold + gentler slope; transparent protection for clean mixes.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 10.0f}, {ParamID::slope, 0.45f},
                {ParamID::tonalRepair, 0.35f}
            }
        },
        {
            "04 - Aggressive Shimmer",
            "Shimmer",
            "Lower threshold + steeper slope for heavy high-frequency neural sparkle.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 6.5f}, {ParamID::slope, 0.85f}
            }
        },
        {
            "05 - Shimmer + De-Crystallize",
            "Shimmer",
            "Adds subtle random-phase noise resynthesis in noisy frames to soften metallic sparkle.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 8.0f}, {ParamID::slope, 0.6f},
                {ParamID::noiseResynth, 0.25f}
            }
        },
        {
            "06 - Shimmer + Light Denoise",
            "Denoise",
            "Taste-neutral minimum-statistics noise floor reduction for codec hiss & swish.",
            {
                {ParamID::mix, 1.0f}, {ParamID::denoise, 0.25f}, {ParamID::dnFloorDb, -18.0f},
                {ParamID::dnFreqSmoothBins, 3.0f}
            }
        },
        {
            "07 - Shimmer + Stronger Denoise",
            "Denoise",
            "Deeper broadband denoise with wider frequency smoothing to prevent musical noise.",
            {
                {ParamID::mix, 1.0f}, {ParamID::denoise, 0.55f}, {ParamID::dnFloorDb, -18.0f},
                {ParamID::dnFreqSmoothBins, 5.0f}, {ParamID::dnReleaseMs, 180.0f}
            }
        },
        {
            "08 - De-Resonator (Gentle)",
            "De-Resonator",
            "Conservative dynamic notch attenuation for persistent narrowband whistles.",
            {
                {ParamID::mix, 1.0f}, {ParamID::deres, 0.35f}, {ParamID::deqThrDb, 7.0f},
                {ParamID::deqMaxAttDb, 6.0f}, {ParamID::deqPersistMs, 800.0f}
            }
        },
        {
            "09 - De-Resonator (Stronger)",
            "De-Resonator",
            "Active dynamic notch surgery on persistent vocal/synth resonances (capped safely).",
            {
                {ParamID::mix, 1.0f}, {ParamID::deres, 0.70f}, {ParamID::deqThrDb, 6.0f},
                {ParamID::deqMaxAttDb, 10.0f}, {ParamID::deqPersistMs, 700.0f}, {ParamID::deqFreqSmoothBins, 7.0f}
            }
        },
        {
            "10 - Full Stack (Conservative)",
            "Full Stack",
            "Shimmer + light denoise + gentle de-resonator + tonal repair. Set-and-forget baseline.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 8.5f}, {ParamID::slope, 0.55f},
                {ParamID::noiseResynth, 0.10f}, {ParamID::denoise, 0.25f}, {ParamID::dnFloorDb, -18.0f},
                {ParamID::dnPsdSmoothMs, 60.0f}, {ParamID::dnMinwinMs, 450.0f}, {ParamID::dnReleaseMs, 140.0f},
                {ParamID::dnFreqSmoothBins, 5.0f}, {ParamID::deres, 0.35f}, {ParamID::deqThrDb, 7.0f},
                {ParamID::deqMaxAttDb, 7.0f}, {ParamID::deqPersistMs, 900.0f}, {ParamID::deqPersistThrDb, 2.8f},
                {ParamID::deqFreqSmoothBins, 7.0f}, {ParamID::tonalRepair, 0.5f}
            }
        },
        {
            "11 - Full Stack (Aggressive Repair)",
            "Full Stack",
            "Heavy artifact restoration across shimmer, denoise, and stationary resonances.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 7.0f}, {ParamID::slope, 0.85f},
                {ParamID::noiseResynth, 0.20f}, {ParamID::denoise, 0.60f}, {ParamID::dnFloorDb, -20.0f},
                {ParamID::dnPsdSmoothMs, 40.0f}, {ParamID::dnMinwinMs, 350.0f}, {ParamID::dnReleaseMs, 220.0f},
                {ParamID::dnFreqSmoothBins, 7.0f}, {ParamID::deres, 0.75f}, {ParamID::deqThrDb, 6.0f},
                {ParamID::deqMaxAttDb, 12.0f}, {ParamID::deqPersistMs, 650.0f}, {ParamID::deqPersistThrDb, 2.2f},
                {ParamID::deqFreqSmoothBins, 9.0f}, {ParamID::tonalRepair, 0.6f}
            }
        },
        {
            "12 - Delivery Master (-14 LUFS / -1 dBTP)",
            "Mastering",
            "Streaming delivery mastering chain with BS.1770 auto-level and 4x true-peak limiter.",
            {
                {ParamID::mix, 1.0f}, {ParamID::masterEnabled, 1.0f}, {ParamID::autoLevel, 1.0f},
                {ParamID::targetLufs, -14.0f}, {ParamID::ceilingDbtp, -1.0f}, {ParamID::tpOs, 2.0f},
                {ParamID::hpHz, 20.0f}
            }
        },
        {
            "13 - Hot Delivery Master (-10 LUFS / -1 dBTP)",
            "Mastering",
            "Louder club/electronic mastering delivery with 4x oversampled PDR limiting.",
            {
                {ParamID::mix, 1.0f}, {ParamID::masterEnabled, 1.0f}, {ParamID::autoLevel, 1.0f},
                {ParamID::targetLufs, -10.0f}, {ParamID::ceilingDbtp, -1.0f}, {ParamID::tpOs, 2.0f},
                {ParamID::hpHz, 24.0f}
            }
        },
        {
            "14 - Presence Harshness Zone (2k-6k)",
            "Bands",
            "Shifts target shimmer suppression down to 2-6 kHz for harsh digital presence.",
            {
                {ParamID::mix, 1.0f}, {ParamID::startHz, 2000.0f}, {ParamID::endHz, 6000.0f},
                {ParamID::thrDb, 8.0f}, {ParamID::slope, 0.6f}
            }
        },
        {
            "15 - Upper Air Sparkle (5.8k-7.8k)",
            "Bands",
            "Focuses shimmer suppression higher in the brilliance band.",
            {
                {ParamID::mix, 1.0f}, {ParamID::startHz, 5800.0f}, {ParamID::endHz, 7800.0f},
                {ParamID::thrDb, 8.0f}, {ParamID::slope, 0.6f}
            }
        },
        {
            "16 - Suno/Udio 3.5k Whine Surgical",
            "AI Rescue",
            "Exact recipe targeting characteristic 3.0-4.2 kHz generative vocoder whines.",
            {
                {ParamID::mix, 1.0f}, {ParamID::startHz, 3000.0f}, {ParamID::endHz, 4200.0f},
                {ParamID::deres, 0.8f}, {ParamID::deqThrDb, 4.0f}, {ParamID::deqMaxAttDb, 12.0f},
                {ParamID::deqFreqMedBins, 61.0f}, {ParamID::deqPersistMs, 1000.0f},
                {ParamID::thrDb, 6.0f}, {ParamID::slope, 0.9f}
            }
        },
        {
            "17 - Suno/Udio 3.5k Whine + Metallic Crickets",
            "AI Rescue",
            "Full AI rescue: stationary time-floor de-res + broadband HF denoise + texture soften.",
            {
                {ParamID::mix, 1.0f}, {ParamID::startHz, 3000.0f}, {ParamID::endHz, 4200.0f},
                {ParamID::thrDb, 6.0f}, {ParamID::slope, 0.9f}, {ParamID::deres, 0.8f},
                {ParamID::deqThrDb, 4.0f}, {ParamID::deqMaxAttDb, 12.0f}, {ParamID::deqFreqMedBins, 61.0f},
                {ParamID::deqPersistMs, 1000.0f}, {ParamID::deqTimeFloor, 1.0f},
                {ParamID::deqFloorSmoothMs, 80.0f}, {ParamID::deqFloorRiseDbPerS, 1.0f},
                {ParamID::deqFloorThrDb, 3.0f}, {ParamID::denoise, 0.8f},
                {ParamID::dnStartHz, 3000.0f}, {ParamID::dnEndHz, 16000.0f}, {ParamID::dnFloorDb, -24.0f},
                {ParamID::dnMinwinMs, 1000.0f}, {ParamID::dnAttackMs, 10.0f}, {ParamID::dnReleaseMs, 150.0f},
                {ParamID::dnFreqSmoothBins, 5.0f}, {ParamID::noiseResynth, 0.35f}
            }
        },
        {
            "18 - Swish & Phase Wateriness Rescue",
            "Phase/Tonal",
            "Repairs watery codec/diffusion swish with adaptive phasor smoothing, HF decorrelation & tonal lock.",
            {
                {ParamID::mix, 1.0f}, {ParamID::swishRepair, 0.45f}, {ParamID::swishStartHz, 3200.0f},
                {ParamID::swishEndHz, 14000.0f}, {ParamID::hfDecorrelate, 0.25f},
                {ParamID::tonalRepair, 0.70f}, {ParamID::hpss, 1.0f}, {ParamID::hpssProtectPerc, 0.6f}
            }
        },
        {
            "19 - Sound Goodizer: Punch, Clarity & Mono Sub",
            "Sound Goodizer",
            "Restores low-end tightness, mono sub coherence, microdynamic punch, tonal balance & air sheen.",
            {
                {ParamID::mix, 1.0f}, {ParamID::enhance, 1.0f}, {ParamID::tonalBalance, 0.65f},
                {ParamID::tbLowDb, 0.6f}, {ParamID::tbLowMidDb, -1.2f}, {ParamID::tbMidDb, 0.4f},
                {ParamID::tbPresenceDb, 0.5f}, {ParamID::tbAirDb, 1.4f},
                {ParamID::transientPunch, 0.45f}, {ParamID::punchAttackBoostDb, 2.2f},
                {ParamID::punchLow, 0.65f}, {ParamID::punchHigh, 0.55f},
                {ParamID::bassMono, 1.0f}, {ParamID::bassMonoHz, 120.0f}, {ParamID::bassTighten, 0.30f},
                {ParamID::stereoWidth, 1.12f}, {ParamID::stereoSafeMono, 1.0f},
                {ParamID::harmonicEnhance, 0.14f}, {ParamID::harmonicStartHz, 4200.0f}
            }
        },
        {
            "20 - Complete AI-to-Master Chain",
            "Full Stack",
            "End-to-end restoration + tonal lock + Sound Goodizer polish + -14 LUFS true-peak master.",
            {
                {ParamID::mix, 1.0f}, {ParamID::thrDb, 7.5f}, {ParamID::slope, 0.70f},
                {ParamID::denoise, 0.30f}, {ParamID::deres, 0.45f}, {ParamID::deqThrDb, 5.5f},
                {ParamID::swishRepair, 0.30f}, {ParamID::hfDecorrelate, 0.18f},
                {ParamID::tonalRepair, 0.55f}, {ParamID::enhance, 1.0f},
                {ParamID::tonalBalance, 0.50f}, {ParamID::tbLowMidDb, -0.9f}, {ParamID::tbAirDb, 1.0f},
                {ParamID::transientPunch, 0.30f}, {ParamID::bassMono, 1.0f}, {ParamID::bassTighten, 0.20f},
                {ParamID::stereoSafeMono, 1.0f}, {ParamID::harmonicEnhance, 0.10f},
                {ParamID::masterEnabled, 1.0f}, {ParamID::targetLufs, -14.0f}, {ParamID::ceilingDbtp, -1.0f}
            }
        }
    };
    return presets;
}

inline void resetParamsToDefaults(juce::AudioProcessorValueTreeState& apvts) {
    for (auto* param : apvts.processor.getParameters()) {
        if (auto* rp = dynamic_cast<juce::RangedAudioParameter*>(param))
            rp->setValueNotifyingHost(rp->getDefaultValue());
    }
}

inline void applyPresetToApvts(juce::AudioProcessorValueTreeState& apvts, const PresetEntry& preset) {
    resetParamsToDefaults(apvts);
    for (const auto& [id, rawVal] : preset.values) {
        if (auto* param = apvts.getParameter(id)) {
            const float norm = param->convertTo0to1(rawVal);
            param->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, norm));
        }
    }
}

// Export/Import Deshimmer-compatible JSON preset dictionary
inline juce::String exportApvtsToJson(const juce::AudioProcessorValueTreeState& apvts,
                                      const juce::String& presetName,
                                      const juce::String& desc = "") {
    auto* root = new juce::DynamicObject();
    auto* vals = new juce::DynamicObject();
    for (auto* param : apvts.processor.getParameters()) {
        if (auto* rp = dynamic_cast<juce::RangedAudioParameter*>(param))
            vals->setProperty(rp->getParameterID(), rp->convertFrom0to1(rp->getValue()));
    }
    auto* entry = new juce::DynamicObject();
    entry->setProperty("desc", desc);
    entry->setProperty("values", juce::var(vals));
    root->setProperty(presetName, juce::var(entry));
    return juce::JSON::toString(juce::var(root), false);
}

inline bool importJsonToApvts(juce::AudioProcessorValueTreeState& apvts, const juce::String& jsonText) {
    const auto parsed = juce::JSON::parse(jsonText);
    if (!parsed.isObject()) return false;
    auto* obj = parsed.getDynamicObject();
    if (!obj) return false;

    const juce::DynamicObject* valsObj = nullptr;
    if (obj->hasProperty("values") && obj->getProperty("values").isObject()) {
        valsObj = obj->getProperty("values").getDynamicObject();
    } else if (obj->getProperties().size() > 0) {
        const auto firstVal = obj->getProperties().getValueAt(0);
        if (firstVal.isObject()) {
            auto* inner = firstVal.getDynamicObject();
            if (inner && inner->hasProperty("values") && inner->getProperty("values").isObject())
                valsObj = inner->getProperty("values").getDynamicObject();
            else
                valsObj = inner;
        }
    }
    if (!valsObj) return false;

    resetParamsToDefaults(apvts);
    for (const auto& prop : valsObj->getProperties()) {
        const auto key = prop.name.toString();
        if (auto* param = apvts.getParameter(key)) {
            float rawVal = static_cast<float>(prop.value);
            // Map Python tp_os (1, 2, 4) -> choice index (0, 1, 2)
            if (key == ParamID::tpOs && rawVal >= 3.0f) rawVal = 2.0f;
            else if (key == ParamID::tpOs && rawVal == 2.0f) rawVal = 1.0f;
            else if (key == ParamID::tpOs && rawVal == 1.0f) rawVal = 0.0f;
            param->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, param->convertTo0to1(rawVal)));
        }
    }
    return true;
}

} // namespace deshimmer
