#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

namespace deshimmer::ui {

// ============================================================================
// "Obsidian Lab" Precision Forensic Studio Design System
// ============================================================================
namespace Theme {
    inline const juce::Colour bgDeep        { 0xFF080A0F };
    inline const juce::Colour bgChassis     { 0xFF0E1118 };
    inline const juce::Colour bgHeader      { 0xFF121620 };
    inline const juce::Colour bgCard        { 0xFF151A24 };
    inline const juce::Colour bgCardRaised  { 0xFF1B2230 };
    inline const juce::Colour bgWell        { 0xFF0B0E14 };

    inline const juce::Colour borderSubtle  { 0xFF232B3B };
    inline const juce::Colour borderBright  { 0xFF34415A };
    inline const juce::Colour gridLine      { 0xFF1C2332 };
    inline const juce::Colour gridLineMajor { 0xFF273145 };

    inline const juce::Colour textPrimary   { 0xFFF1F5F9 };
    inline const juce::Colour textSecondary { 0xFF9AA8BE };
    inline const juce::Colour textMuted     { 0xFF63738B };

    // Module signature accents
    inline const juce::Colour accentCyan    { 0xFF22D3EE }; // Shimmer & Restore
    inline const juce::Colour accentAmber   { 0xFFF59E0B }; // De-Resonator & Gate
    inline const juce::Colour accentViolet  { 0xFFA855F7 }; // Phase, Swish & HPSS
    inline const juce::Colour accentIndigo  { 0xFF818CF8 }; // Tonal Self-Consistency & HF Resynth
    inline const juce::Colour accentEmerald { 0xFF10B981 }; // Sound Goodizer & Mono Safe
    inline const juce::Colour accentCoral   { 0xFFF43F5E }; // Mastering, GR & Forensic Delta

    inline juce::Font fontTitle(float size = 16.0f) {
        return juce::Font(juce::FontOptions(size).withStyle("Bold"));
    }

    inline juce::Font fontSection(float size = 11.5f) {
        return juce::Font(juce::FontOptions(size).withStyle("Bold"));
    }

    inline juce::Font fontLabel(float size = 11.0f) {
        return juce::Font(juce::FontOptions(size));
    }

    inline juce::Font fontMono(float size = 11.0f, bool bold = false) {
        auto opts = juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), size,
                                      bold ? juce::Font::bold : juce::Font::plain);
        return juce::Font(opts);
    }

    // Custom vector spectral prism emblem for top header
    inline void drawPrismLogo(juce::Graphics& g, juce::Rectangle<float> bounds) {
        const auto cx = bounds.getCentreX();
        const auto cy = bounds.getCentreY();
        const float r = std::min(bounds.getWidth(), bounds.getHeight()) * 0.46f;

        // Subtle outer glow
        juce::ColourGradient glow(accentCyan.withAlpha(0.28f), cx, cy,
                                  accentCyan.withAlpha(0.0f), cx + r * 1.4f, cy, true);
        g.setGradientFill(glow);
        g.fillEllipse(bounds.expanded(3.0f));

        // Diamond prism shell
        juce::Path diamond;
        diamond.startNewSubPath(cx, cy - r);
        diamond.lineTo(cx + r, cy);
        diamond.lineTo(cx, cy + r);
        diamond.lineTo(cx - r, cy);
        diamond.closeSubPath();

        juce::ColourGradient shellGrad(bgCardRaised, cx - r, cy - r, bgDeep, cx + r, cy + r, false);
        g.setGradientFill(shellGrad);
        g.fillPath(diamond);

        juce::ColourGradient rimGrad(accentCyan, cx - r, cy - r, accentViolet, cx + r, cy + r, false);
        g.setGradientFill(rimGrad);
        g.strokePath(diamond, juce::PathStrokeType(1.6f));

        // Inner spectral wave smoothing into a clean line
        juce::Path wave;
        wave.startNewSubPath(cx - r * 0.62f, cy);
        wave.lineTo(cx - r * 0.34f, cy - r * 0.36f);
        wave.lineTo(cx - r * 0.10f, cy + r * 0.32f);
        wave.lineTo(cx + r * 0.14f, cy - r * 0.12f);
        wave.lineTo(cx + r * 0.36f, cy + r * 0.04f);
        wave.lineTo(cx + r * 0.62f, cy);

        g.setColour(accentCyan);
        g.strokePath(wave, juce::PathStrokeType(1.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }
} // namespace Theme

} // namespace deshimmer::ui
