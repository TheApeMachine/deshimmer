#pragma once

#include "Theme.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <cmath>

namespace deshimmer::ui {

// ============================================================================
// Custom Hardware-Inspired Precision LookAndFeel
// ============================================================================
class DeshimmerLookAndFeel : public juce::LookAndFeel_V4 {
public:
    DeshimmerLookAndFeel() {
        setColour(juce::ResizableWindow::backgroundColourId, Theme::bgChassis);
        setColour(juce::Label::textColourId, Theme::textPrimary);
        setColour(juce::ComboBox::backgroundColourId, Theme::bgWell);
        setColour(juce::ComboBox::outlineColourId, Theme::borderSubtle);
        setColour(juce::ComboBox::textColourId, Theme::textPrimary);
        setColour(juce::ComboBox::arrowColourId, Theme::textSecondary);
        setColour(juce::PopupMenu::backgroundColourId, Theme::bgCard);
        setColour(juce::PopupMenu::textColourId, Theme::textPrimary);
        setColour(juce::PopupMenu::highlightedBackgroundColourId, Theme::accentCyan.withAlpha(0.22f));
        setColour(juce::PopupMenu::highlightedTextColourId, Theme::textPrimary);
        setColour(juce::TextButton::buttonColourId, Theme::bgCardRaised);
        setColour(juce::TextButton::buttonOnColourId, Theme::accentCyan.withAlpha(0.25f));
        setColour(juce::TextButton::textColourOffId, Theme::textSecondary);
        setColour(juce::TextButton::textColourOnId, Theme::textPrimary);
    }

    void drawRotarySlider(juce::Graphics& g,
                          int x, int y, int width, int height,
                          float sliderPosProportional,
                          float rotaryStartAngle,
                          float rotaryEndAngle,
                          juce::Slider& slider) override {
        const auto bounds = juce::Rectangle<float>(static_cast<float>(x), static_cast<float>(y),
                                                   static_cast<float>(width), static_cast<float>(height)).reduced(3.0f);
        const float diam = std::min(bounds.getWidth(), bounds.getHeight());
        const float radius = diam * 0.5f;
        const float cx = bounds.getCentreX();
        const float cy = bounds.getCentreY();
        const float trackR = radius - 3.0f;
        const float capR = radius * 0.68f;

        const bool isEnabled = slider.isEnabled();
        const bool isHovered = slider.isMouseOverOrDragging();
        auto accent = slider.findColour(juce::Slider::rotarySliderFillColourId);
        if (accent.isTransparent()) accent = Theme::accentCyan;
        if (!isEnabled) accent = Theme::textMuted.withAlpha(0.5f);

        const float angle = rotaryStartAngle + sliderPosProportional * (rotaryEndAngle - rotaryStartAngle);

        // Check bipolar (e.g. -3..+3 dB EQ knobs)
        const bool bipolar = (slider.getMinimum() < -0.01 && slider.getMaximum() > 0.01);
        const float zeroNorm = bipolar
            ? static_cast<float>((0.0 - slider.getMinimum()) / (slider.getMaximum() - slider.getMinimum()))
            : 0.0f;
        const float startArcAngle = bipolar
            ? (rotaryStartAngle + zeroNorm * (rotaryEndAngle - rotaryStartAngle))
            : rotaryStartAngle;

        // 1. Subtle ambient glow under active value
        if (isEnabled && (isHovered || std::abs(angle - startArcAngle) > 0.05f)) {
            juce::ColourGradient glow(accent.withAlpha(isHovered ? 0.22f : 0.11f), cx, cy,
                                      accent.withAlpha(0.0f), cx + radius * 1.15f, cy, true);
            g.setGradientFill(glow);
            g.fillEllipse(cx - radius, cy - radius, diam, diam);
        }

        // 2. Recessed outer track groove
        juce::Path trackBg;
        trackBg.addCentredArc(cx, cy, trackR, trackR, 0.0f, rotaryStartAngle, rotaryEndAngle, true);
        g.setColour(Theme::bgDeep);
        g.strokePath(trackBg, juce::PathStrokeType(4.2f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        g.setColour(Theme::borderSubtle.withAlpha(0.75f));
        g.strokePath(trackBg, juce::PathStrokeType(2.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        // 3. Luminous active value arc
        if (std::abs(angle - startArcAngle) > 0.004f) {
            juce::Path valArc;
            const float a0 = std::min(startArcAngle, angle);
            const float a1 = std::max(startArcAngle, angle);
            valArc.addCentredArc(cx, cy, trackR, trackR, 0.0f, a0, a1, true);
            g.setColour(accent.withAlpha(0.28f));
            g.strokePath(valArc, juce::PathStrokeType(5.6f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            g.setColour(accent);
            g.strokePath(valArc, juce::PathStrokeType(2.8f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
        }

        // 4. Anodized metallic inner knob cap with top specular highlight
        const auto capBounds = juce::Rectangle<float>(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);
        g.setColour(juce::Colours::black.withAlpha(0.55f));
        g.fillEllipse(capBounds.translated(0.0f, 1.5f));

        juce::ColourGradient capGrad(Theme::bgCardRaised.brighter(isHovered ? 0.18f : 0.08f),
                                     cx - capR * 0.4f, cy - capR * 0.8f,
                                     Theme::bgDeep.brighter(0.04f),
                                     cx + capR * 0.4f, cy + capR * 0.9f, false);
        g.setGradientFill(capGrad);
        g.fillEllipse(capBounds);

        g.setColour(isHovered ? accent.withAlpha(0.65f) : Theme::borderBright.withAlpha(0.85f));
        g.drawEllipse(capBounds.reduced(0.5f), 1.0f);

        // Inner micro-bevel ring
        g.setColour(juce::Colours::white.withAlpha(0.05f));
        g.drawEllipse(capBounds.reduced(2.5f), 0.8f);

        // 5. Crisp pointer line
        const float ptrInner = capR * 0.28f;
        const float ptrOuter = capR * 0.84f;
        const float sinA = std::sin(angle);
        const float cosA = -std::cos(angle);
        g.setColour(isEnabled ? accent.brighter(0.35f) : Theme::textMuted);
        g.drawLine(cx + sinA * ptrInner, cy + cosA * ptrInner,
                   cx + sinA * ptrOuter, cy + cosA * ptrOuter, 2.1f);
    }

    void drawLinearSlider(juce::Graphics& g,
                          int x, int y, int width, int height,
                          float sliderPos, float /*minSliderPos*/, float /*maxSliderPos*/,
                          juce::Slider::SliderStyle style,
                          juce::Slider& slider) override {
        if (style != juce::Slider::LinearVertical) {
            LookAndFeel_V4::drawLinearSlider(g, x, y, width, height, sliderPos, 0.0f, 0.0f, style, slider);
            return;
        }

        auto accent = slider.findColour(juce::Slider::trackColourId);
        if (accent.isTransparent()) accent = Theme::accentEmerald;
        const bool isHovered = slider.isMouseOverOrDragging();

        const float cx = static_cast<float>(x) + static_cast<float>(width) * 0.5f;
        const float top = static_cast<float>(y) + 8.0f;
        const float bot = static_cast<float>(y + height) - 8.0f;
        const float trackW = 5.0f;

        // Groove
        g.setColour(Theme::bgDeep);
        g.fillRoundedRectangle(cx - trackW * 0.5f, top, trackW, bot - top, 2.5f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(cx - trackW * 0.5f, top, trackW, bot - top, 2.5f, 0.8f);

        // Center 0 dB tick
        const float midY = 0.5f * (top + bot);
        g.setColour(Theme::borderBright);
        g.drawHorizontalLine(static_cast<int>(midY), cx - 12.0f, cx - 5.0f);
        g.drawHorizontalLine(static_cast<int>(midY), cx + 5.0f, cx + 12.0f);

        // Active fill from 0 dB center to sliderPos
        const float clampedPos = juce::jlimit(top, bot, sliderPos);
        const float fillY0 = std::min(midY, clampedPos);
        const float fillY1 = std::max(midY, clampedPos);
        if (fillY1 - fillY0 > 1.0f) {
            g.setColour(accent.withAlpha(0.85f));
            g.fillRoundedRectangle(cx - trackW * 0.5f, fillY0, trackW, fillY1 - fillY0, 2.5f);
        }

        // Machined fader cap
        const juce::Rectangle<float> cap(cx - 12.0f, clampedPos - 6.0f, 24.0f, 12.0f);
        g.setColour(juce::Colours::black.withAlpha(0.55f));
        g.fillRoundedRectangle(cap.translated(0.0f, 1.5f), 3.0f);

        juce::ColourGradient capGrad(Theme::bgCardRaised.brighter(isHovered ? 0.2f : 0.1f),
                                     cap.getX(), cap.getY(),
                                     Theme::bgWell, cap.getX(), cap.getBottom(), false);
        g.setGradientFill(capGrad);
        g.fillRoundedRectangle(cap, 3.0f);
        g.setColour(isHovered ? accent : Theme::borderBright);
        g.drawRoundedRectangle(cap, 3.0f, 1.0f);
        g.setColour(accent);
        g.fillRect(cap.getX() + 4.0f, clampedPos - 0.8f, cap.getWidth() - 8.0f, 1.6f);
    }

    void drawToggleButton(juce::Graphics& g,
                          juce::ToggleButton& button,
                          bool shouldDrawButtonAsHighlighted,
                          bool /*shouldDrawButtonAsDown*/) override {
        const auto bounds = button.getLocalBounds().toFloat().reduced(1.0f);
        const bool on = button.getToggleState();
        auto accent = button.findColour(juce::ToggleButton::tickColourId);
        if (accent.isTransparent()) accent = Theme::accentCyan;

        // Compact studio pill toggle
        const auto bg = on ? accent.withAlpha(0.16f)
                           : (shouldDrawButtonAsHighlighted ? Theme::bgCardRaised : Theme::bgWell);
        const auto border = on ? accent.withAlpha(0.75f)
                               : (shouldDrawButtonAsHighlighted ? Theme::borderBright : Theme::borderSubtle);

        g.setColour(bg);
        g.fillRoundedRectangle(bounds, 5.0f);
        g.setColour(border);
        g.drawRoundedRectangle(bounds, 5.0f, 1.0f);

        // Glowing LED dot on left
        const float ledR = 3.2f;
        const float ledX = bounds.getX() + 10.0f;
        const float ledY = bounds.getCentreY();
        if (on) {
            g.setColour(accent.withAlpha(0.35f));
            g.fillEllipse(ledX - ledR * 1.9f, ledY - ledR * 1.9f, ledR * 3.8f, ledR * 3.8f);
            g.setColour(accent);
            g.fillEllipse(ledX - ledR, ledY - ledR, ledR * 2.0f, ledR * 2.0f);
        } else {
            g.setColour(Theme::textMuted.withAlpha(0.45f));
            g.fillEllipse(ledX - ledR, ledY - ledR, ledR * 2.0f, ledR * 2.0f);
        }

        // Label
        g.setColour(on ? Theme::textPrimary : Theme::textSecondary);
        g.setFont(Theme::fontLabel(11.0f));
        g.drawFittedText(button.getButtonText(),
                         bounds.withTrimmedLeft(18.0f).withTrimmedRight(6.0f).toNearestInt(),
                         juce::Justification::centredLeft, 1);
    }

    void drawComboBox(juce::Graphics& g,
                      int width, int height,
                      bool isButtonDown,
                      int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                      juce::ComboBox& box) override {
        const auto bounds = juce::Rectangle<float>(0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height)).reduced(0.5f);
        g.setColour(isButtonDown ? Theme::bgCardRaised : Theme::bgWell);
        g.fillRoundedRectangle(bounds, 5.0f);
        g.setColour(box.isMouseOver() ? Theme::borderBright : Theme::borderSubtle);
        g.drawRoundedRectangle(bounds, 5.0f, 1.0f);

        // Subtle chevron
        const float ax = static_cast<float>(width) - 14.0f;
        const float ay = static_cast<float>(height) * 0.5f;
        juce::Path arrow;
        arrow.startNewSubPath(ax - 3.5f, ay - 2.0f);
        arrow.lineTo(ax, ay + 2.5f);
        arrow.lineTo(ax + 3.5f, ay - 2.0f);
        g.setColour(Theme::textSecondary);
        g.strokePath(arrow, juce::PathStrokeType(1.5f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    void drawButtonBackground(juce::Graphics& g,
                              juce::Button& button,
                              const juce::Colour& backgroundColour,
                              bool shouldDrawButtonAsHighlighted,
                              bool shouldDrawButtonAsDown) override {
        const auto bounds = button.getLocalBounds().toFloat().reduced(0.5f);
        auto col = backgroundColour;
        if (shouldDrawButtonAsDown) col = col.brighter(0.15f);
        else if (shouldDrawButtonAsHighlighted) col = col.brighter(0.08f);

        g.setColour(col);
        g.fillRoundedRectangle(bounds, 5.0f);

        const auto borderCol = button.getToggleState()
            ? button.findColour(juce::TextButton::buttonOnColourId).withAlpha(0.95f)
            : (shouldDrawButtonAsHighlighted ? Theme::borderBright : Theme::borderSubtle);
        g.setColour(borderCol);
        g.drawRoundedRectangle(bounds, 5.0f, 1.0f);
    }

    juce::Font getComboBoxFont(juce::ComboBox&) override { return Theme::fontLabel(11.5f); }
    juce::Font getTextButtonFont(juce::TextButton&, int) override { return Theme::fontSection(11.0f); }
    juce::Font getPopupMenuFont() override { return Theme::fontLabel(12.0f); }
};

} // namespace deshimmer::ui
