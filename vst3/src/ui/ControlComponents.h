#pragma once

#include "Theme.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <functional>

namespace deshimmer::ui {

using TooltipCallback = std::function<void(const juce::String&)>;

enum class ValueFormat {
    Percent,     // 0..1 -> "45%"
    Hz,          // 5100 -> "5.10 kHz", 180 -> "180 Hz"
    Decibels,    // -18.0 -> "-18.0 dB"
    SignedDb,    // +1.5 -> "+1.5 dB"
    Milliseconds,// 600 -> "600 ms"
    Ratio,       // 2.0 -> "2.0:1"
    Slope,       // 0.60 -> "0.60"
    Bins,        // 31 -> "31 b"
    Cents,       // 25.0 -> "25 ct"
    DbPerSec,    // 3.0 -> "3.0 dB/s"
    DbPerOct,    // -3.5 -> "-3.5 dB/o"
    WidthPct,    // 1.15 -> "115%"
    Lufs,        // -14.0 -> "-14.0 LUFS"
    Dbtp         // -1.0 -> "-1.0 dBTP"
};

inline juce::String formatParamValue(double v, ValueFormat fmt) {
    switch (fmt) {
        case ValueFormat::Percent:
            return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
        case ValueFormat::Hz:
            if (v >= 1000.0)
                return juce::String(v * 0.001, v >= 10000.0 ? 1 : 2) + " kHz";
            return juce::String(static_cast<int>(std::lround(v))) + " Hz";
        case ValueFormat::Decibels:
            return juce::String(v, 1) + " dB";
        case ValueFormat::SignedDb:
            return (v >= 0.05 ? "+" : "") + juce::String(v, 1) + " dB";
        case ValueFormat::Milliseconds:
            if (v >= 1000.0)
                return juce::String(v * 0.001, 2) + " s";
            return juce::String(v, v < 10.0 ? 1 : 0) + " ms";
        case ValueFormat::Ratio:
            return juce::String(v, 2) + ":1";
        case ValueFormat::Slope:
            return juce::String(v, 2);
        case ValueFormat::Bins:
            return juce::String(static_cast<int>(std::lround(v)));
        case ValueFormat::Cents:
            return juce::String(v, 0) + " ct";
        case ValueFormat::DbPerSec:
            return juce::String(v, 1) + " dB/s";
        case ValueFormat::DbPerOct:
            return juce::String(v, 1) + " dB/o";
        case ValueFormat::WidthPct:
            return juce::String(static_cast<int>(std::lround(v * 100.0))) + "%";
        case ValueFormat::Lufs:
            return juce::String(v, 1) + " LUFS";
        case ValueFormat::Dbtp:
            return juce::String(v, 1) + " dBTP";
    }
    return juce::String(v, 2);
}

// ============================================================================
// Precision Studio Rotary Knob with Title, Accent Arc, Value Readout & Tooltip
// ============================================================================
class StudioKnob : public juce::Component {
public:
    StudioKnob(juce::AudioProcessorValueTreeState& apvts,
               const juce::String& paramId,
               const juce::String& labelText,
               ValueFormat format,
               juce::Colour accent,
               const juce::String& helpText,
               TooltipCallback onHover = nullptr)
        : format_(format), helpText_(helpText), onHover_(std::move(onHover)) {
        slider_.setSliderStyle(juce::Slider::RotaryHorizontalVerticalDrag);
        slider_.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        slider_.setColour(juce::Slider::rotarySliderFillColourId, accent);
        slider_.setPopupDisplayEnabled(false, false, nullptr);
        slider_.setVelocityBasedMode(false);
        slider_.setDoubleClickReturnValue(true, getDefaultRawValue(apvts, paramId));
        slider_.addMouseListener(this, false);
        slider_.onValueChange = [this] { updateValueText(); };
        addAndMakeVisible(slider_);

        titleLabel_.setText(labelText, juce::dontSendNotification);
        titleLabel_.setJustificationType(juce::Justification::centred);
        titleLabel_.setColour(juce::Label::textColourId, Theme::textSecondary);
        titleLabel_.setFont(Theme::fontLabel(10.5f));
        titleLabel_.setInterceptsMouseClicks(false, false);
        addAndMakeVisible(titleLabel_);

        valueLabel_.setJustificationType(juce::Justification::centred);
        valueLabel_.setColour(juce::Label::textColourId, Theme::textPrimary);
        valueLabel_.setFont(Theme::fontMono(10.5f, false));
        valueLabel_.setInterceptsMouseClicks(false, false);
        addAndMakeVisible(valueLabel_);

        attachment_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, paramId, slider_);
        updateValueText();
    }

    void resized() override {
        auto r = getLocalBounds();
        constexpr int labelH = 15;
        constexpr int valH = 15;
        const int maxDial = std::min(r.getWidth() - 2, std::max(28, r.getHeight() - labelH - valH - 4));
        const int dialSize = std::min(maxDial, 84);
        const int stackH = labelH + 2 + dialSize + 2 + valH;
        auto stack = r.withSizeKeepingCentre(r.getWidth(), std::min(r.getHeight(), stackH));
        titleLabel_.setBounds(stack.removeFromTop(labelH));
        stack.removeFromTop(2);
        valueLabel_.setBounds(stack.removeFromBottom(valH));
        stack.removeFromBottom(2);
        slider_.setBounds(stack.withSizeKeepingCentre(dialSize, dialSize));
    }

    void mouseEnter(const juce::MouseEvent&) override {
        if (onHover_ && helpText_.isNotEmpty())
            onHover_(helpText_);
    }

    void mouseExit(const juce::MouseEvent&) override {
        if (onHover_)
            onHover_({});
    }

    juce::Slider& slider() noexcept { return slider_; }

private:
    static double getDefaultRawValue(juce::AudioProcessorValueTreeState& apvts, const juce::String& id) {
        if (auto* p = apvts.getParameter(id))
            return static_cast<double>(p->convertFrom0to1(p->getDefaultValue()));
        return 0.0;
    }

    void updateValueText() {
        valueLabel_.setText(formatParamValue(slider_.getValue(), format_), juce::dontSendNotification);
    }

    juce::Slider slider_;
    juce::Label titleLabel_;
    juce::Label valueLabel_;
    ValueFormat format_;
    juce::String helpText_;
    TooltipCallback onHover_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment_;
};

// ============================================================================
// Vertical Bipolar Studio EQ Fader (for Sound Goodizer 5-Band Tonal Balance)
// ============================================================================
class StudioEqFader : public juce::Component {
public:
    StudioEqFader(juce::AudioProcessorValueTreeState& apvts,
                  const juce::String& paramId,
                  const juce::String& bandName,
                  const juce::String& freqText,
                  juce::Colour accent,
                  const juce::String& helpText,
                  TooltipCallback onHover = nullptr)
        : helpText_(helpText), onHover_(std::move(onHover)) {
        slider_.setSliderStyle(juce::Slider::LinearVertical);
        slider_.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
        slider_.setColour(juce::Slider::trackColourId, accent);
        slider_.setDoubleClickReturnValue(true, 0.0);
        slider_.addMouseListener(this, false);
        slider_.onValueChange = [this] { updateVal(); };
        addAndMakeVisible(slider_);

        bandLabel_.setText(bandName, juce::dontSendNotification);
        bandLabel_.setJustificationType(juce::Justification::centred);
        bandLabel_.setColour(juce::Label::textColourId, Theme::textPrimary);
        bandLabel_.setFont(Theme::fontSection(10.5f));
        addAndMakeVisible(bandLabel_);

        freqLabel_.setText(freqText, juce::dontSendNotification);
        freqLabel_.setJustificationType(juce::Justification::centred);
        freqLabel_.setColour(juce::Label::textColourId, Theme::textMuted);
        freqLabel_.setFont(Theme::fontMono(9.5f));
        addAndMakeVisible(freqLabel_);

        valLabel_.setJustificationType(juce::Justification::centred);
        valLabel_.setColour(juce::Label::textColourId, accent);
        valLabel_.setFont(Theme::fontMono(10.5f, true));
        addAndMakeVisible(valLabel_);

        attachment_ = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(apvts, paramId, slider_);
        updateVal();
    }

    void resized() override {
        auto r = getLocalBounds();
        bandLabel_.setBounds(r.removeFromTop(14));
        freqLabel_.setBounds(r.removeFromTop(12));
        valLabel_.setBounds(r.removeFromBottom(15));
        slider_.setBounds(r.reduced(4, 2));
    }

    void mouseEnter(const juce::MouseEvent&) override {
        if (onHover_ && helpText_.isNotEmpty()) onHover_(helpText_);
    }

    void mouseExit(const juce::MouseEvent&) override {
        if (onHover_) onHover_({});
    }

private:
    void updateVal() {
        valLabel_.setText(formatParamValue(slider_.getValue(), ValueFormat::SignedDb), juce::dontSendNotification);
    }

    juce::Slider slider_;
    juce::Label bandLabel_, freqLabel_, valLabel_;
    juce::String helpText_;
    TooltipCallback onHover_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment_;
};

// ============================================================================
// Pill Toggle Switch bound to APVTS Bool parameter
// ============================================================================
class StudioToggle : public juce::Component {
public:
    StudioToggle(juce::AudioProcessorValueTreeState& apvts,
                 const juce::String& paramId,
                 const juce::String& text,
                 juce::Colour accent,
                 const juce::String& helpText,
                 TooltipCallback onHover = nullptr)
        : helpText_(helpText), onHover_(std::move(onHover)) {
        btn_.setButtonText(text);
        btn_.setColour(juce::ToggleButton::tickColourId, accent);
        btn_.addMouseListener(this, false);
        addAndMakeVisible(btn_);
        attachment_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(apvts, paramId, btn_);
    }

    void resized() override { btn_.setBounds(getLocalBounds()); }

    void mouseEnter(const juce::MouseEvent&) override {
        if (onHover_ && helpText_.isNotEmpty()) onHover_(helpText_);
    }

    void mouseExit(const juce::MouseEvent&) override {
        if (onHover_) onHover_({});
    }

private:
    juce::ToggleButton btn_;
    juce::String helpText_;
    TooltipCallback onHover_;
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> attachment_;
};

// ============================================================================
// Elevated Module Card with Colored Accent Stripe & Crisp Header
// ============================================================================
class ModuleCard : public juce::Component {
public:
    ModuleCard(const juce::String& title, const juce::String& subtitle, juce::Colour accent)
        : title_(title), subtitle_(subtitle), accent_(accent) {
        setInterceptsMouseClicks(false, true);
    }

    void paint(juce::Graphics& g) override {
        const auto b = getLocalBounds().toFloat().reduced(0.5f);

        // Card body
        juce::ColourGradient grad(Theme::bgCardRaised.withAlpha(0.55f), b.getX(), b.getY(),
                                  Theme::bgCard, b.getX(), b.getBottom(), false);
        g.setGradientFill(grad);
        g.fillRoundedRectangle(b, 8.0f);

        // Subtle border
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(b, 8.0f, 1.0f);

        // Top accent highlight bar
        g.setColour(accent_.withAlpha(0.85f));
        g.fillRoundedRectangle(b.getX() + 12.0f, b.getY() + 0.5f, 34.0f, 2.5f, 1.2f);

        // Header divider
        const float hdrBottom = b.getY() + 28.0f;
        g.setColour(Theme::borderSubtle.withAlpha(0.65f));
        g.drawHorizontalLine(static_cast<int>(hdrBottom), b.getX() + 10.0f, b.getRight() - 10.0f);

        // Title & Subtitle (strictly non-overlapping, hide subtitle on compact cards)
        g.setColour(Theme::textPrimary);
        g.setFont(Theme::fontSection(11.0f));
        const int innerW = static_cast<int>(b.getWidth()) - 24;
        const bool showSub = subtitle_.isNotEmpty() && innerW >= 340;
        const int titleW = showSub ? static_cast<int>(static_cast<float>(innerW) * 0.56f) : innerW;
        g.drawFittedText(title_, static_cast<int>(b.getX()) + 12, static_cast<int>(b.getY()) + 6,
                         titleW, 18, juce::Justification::centredLeft, 1);

        if (showSub) {
            g.setColour(Theme::textMuted);
            g.setFont(Theme::fontLabel(9.5f));
            g.drawFittedText(subtitle_, static_cast<int>(b.getX()) + 12 + titleW + 6, static_cast<int>(b.getY()) + 6,
                             innerW - titleW - 6, 18, juce::Justification::centredRight, 1);
        }
    }

    // Returns content bounds in PARENT coordinate space so sibling controls align inside this card!
    juce::Rectangle<int> contentBounds() const noexcept {
        return getBounds().withTrimmedTop(32).reduced(8, 6);
    }

private:
    juce::String title_;
    juce::String subtitle_;
    juce::Colour accent_;
};

// ============================================================================
// Studio Tab Pill with Live Activity LED
// ============================================================================
class ModuleTabButton : public juce::Button {
public:
    ModuleTabButton(const juce::String& name, juce::Colour accent)
        : juce::Button(name), accent_(accent) {
        setClickingTogglesState(false);
    }

    void setSelected(bool s) noexcept {
        if (selected_ != s) { selected_ = s; repaint(); }
    }

    void setModuleActive(bool active) noexcept {
        if (moduleActive_ != active) { moduleActive_ = active; repaint(); }
    }

    void paintButton(juce::Graphics& g, bool highlighted, bool /*down*/) override {
        const auto b = getLocalBounds().toFloat().reduced(1.0f);
        if (selected_) {
            g.setColour(accent_.withAlpha(0.16f));
            g.fillRoundedRectangle(b, 6.0f);
            g.setColour(accent_.withAlpha(0.85f));
            g.drawRoundedRectangle(b, 6.0f, 1.1f);
            // Bottom active bar
            g.setColour(accent_);
            g.fillRoundedRectangle(b.getX() + 14.0f, b.getBottom() - 2.6f, b.getWidth() - 28.0f, 2.2f, 1.0f);
        } else {
            g.setColour(highlighted ? Theme::bgCardRaised : Theme::bgCard.withAlpha(0.65f));
            g.fillRoundedRectangle(b, 6.0f);
            g.setColour(highlighted ? Theme::borderBright : Theme::borderSubtle);
            g.drawRoundedRectangle(b, 6.0f, 0.9f);
        }

        // Live activity LED
        const float lx = b.getX() + 11.0f;
        const float ly = b.getCentreY();
        if (moduleActive_) {
            g.setColour(accent_.withAlpha(0.35f));
            g.fillEllipse(lx - 5.5f, ly - 5.5f, 11.0f, 11.0f);
            g.setColour(accent_);
            g.fillEllipse(lx - 3.0f, ly - 3.0f, 6.0f, 6.0f);
        } else {
            g.setColour(Theme::textMuted.withAlpha(0.35f));
            g.fillEllipse(lx - 2.6f, ly - 2.6f, 5.2f, 5.2f);
        }

        g.setColour(selected_ ? Theme::textPrimary : (highlighted ? Theme::textPrimary.withAlpha(0.9f) : Theme::textSecondary));
        g.setFont(Theme::fontSection(11.0f));
        g.drawFittedText(getButtonText(),
                         b.withTrimmedLeft(20.0f).withTrimmedRight(8.0f).toNearestInt(),
                         juce::Justification::centredLeft, 1);
    }

private:
    juce::Colour accent_;
    bool selected_ = false;
    bool moduleActive_ = false;
};

} // namespace deshimmer::ui
