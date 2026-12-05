#pragma once

#include "../PluginParams.h"
#include "../Telemetry.h"
#include "Theme.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>
#include <algorithm>
#include <cmath>

namespace deshimmer::ui {

// ============================================================================
// 60fps Interactive Forensic Multi-Trace FFT Spectrum Analyzer
// Features:
//   - Pre-Input, Post-Output, Forensic Delta, Psychoacoustic Mask, Gain Reduction Ribbon, EQ Curve
//   - Detected Stationary Whine markers & Tracked Tonal Partial indicators
//   - Interactive draggable frequency band handles synced directly to APVTS
//   - Floating trace visibility toggles
// ============================================================================
class SpectrumDisplay : public juce::Component {
public:
    explicit SpectrumDisplay(juce::AudioProcessorValueTreeState& apvts)
        : apvts_(apvts) {
        frame_.preSpecDb.fill(-96.0f);
        frame_.postSpecDb.fill(-96.0f);
        frame_.deltaSpecDb.fill(-96.0f);
        frame_.maskSpecDb.fill(-96.0f);
        frame_.gainRedDb.fill(0.0f);
        frame_.eqCurveDb.fill(0.0f);

        auto setupChip = [this](juce::TextButton& b, const juce::String& label, juce::Colour col, bool on) {
            b.setButtonText(label);
            b.setClickingTogglesState(true);
            b.setToggleState(on, juce::dontSendNotification);
            b.setColour(juce::TextButton::buttonColourId, Theme::bgDeep.withAlpha(0.75f));
            b.setColour(juce::TextButton::buttonOnColourId, col.withAlpha(0.28f));
            b.setColour(juce::TextButton::textColourOffId, Theme::textMuted);
            b.setColour(juce::TextButton::textColourOnId, col.brighter(0.2f));
            b.onClick = [this] { repaint(); };
            addAndMakeVisible(b);
        };

        setupChip(btnPre_,   "PRE",   Theme::textSecondary, true);
        setupChip(btnPost_,  "POST",  Theme::accentCyan,    true);
        setupChip(btnDelta_, "DELTA", Theme::accentCoral,   true);
        setupChip(btnMask_,  "MASK",  Theme::accentEmerald, true);
        setupChip(btnGr_,    "GR",    Theme::accentAmber,   true);
    }

    void setActiveTab(int tabIdx) noexcept {
        if (activeTab_ != tabIdx) {
            activeTab_ = tabIdx;
            repaint();
        }
    }

    void updateTelemetry(const TelemetryFrame& f, const EngineParams& p) noexcept {
        frame_ = f;
        params_ = p;
        repaint();
    }

    void resized() override {
        auto topBar = getLocalBounds().reduced(10, 6).removeFromTop(20);
        topBar.removeFromLeft(28); // clear left dB scale
        constexpr int w = 44;
        constexpr int gap = 4;
        btnPre_.setBounds(topBar.removeFromLeft(w));   topBar.removeFromLeft(gap);
        btnPost_.setBounds(topBar.removeFromLeft(w));  topBar.removeFromLeft(gap);
        btnDelta_.setBounds(topBar.removeFromLeft(50)); topBar.removeFromLeft(gap);
        btnMask_.setBounds(topBar.removeFromLeft(46)); topBar.removeFromLeft(gap);
        btnGr_.setBounds(topBar.removeFromLeft(36));
    }

    void paint(juce::Graphics& g) override {
        const auto outer = getLocalBounds().toFloat();

        // Deep obsidian instrument well
        juce::ColourGradient wellGrad(Theme::bgDeep.brighter(0.03f), outer.getX(), outer.getY(),
                                      Theme::bgDeep, outer.getX(), outer.getBottom(), false);
        g.setGradientFill(wellGrad);
        g.fillRoundedRectangle(outer, 8.0f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(outer.reduced(0.5f), 8.0f, 1.0f);

        const auto plot = plotArea();
        g.saveState();
        g.reduceClipRegion(plot.toNearestInt());

        drawGrid(g, plot);
        drawActiveBandOverlay(g, plot);

        // 1. Pre-Process Input spectrum (translucent ghost fill)
        if (btnPre_.getToggleState()) {
            drawSpectrumTrace(g, plot, frame_.preSpecDb,
                              Theme::textSecondary.withAlpha(0.38f),
                              Theme::textSecondary.withAlpha(0.08f), 1.1f);
        }

        // 2. Psychoacoustic Masking Curve (dashed emerald line)
        if (btnMask_.getToggleState()) {
            drawDashedCurve(g, plot, frame_.maskSpecDb, Theme::accentEmerald.withAlpha(0.50f), 1.15f);
        }

        // 3. Post-Process Output spectrum (luminous cyan primary trace)
        if (btnPost_.getToggleState()) {
            drawSpectrumTrace(g, plot, frame_.postSpecDb,
                              Theme::accentCyan,
                              Theme::accentCyan.withAlpha(0.14f), 1.75f);
        }

        // 4. Delta / Removed Energy trace
        if (btnDelta_.getToggleState()) {
            const bool deltaFocused = (params_.auditionMode == AuditionMode::DeltaTotal ||
                                       params_.auditionMode == AuditionMode::DeltaRepair);
            drawSpectrumTrace(g, plot, frame_.deltaSpecDb,
                              Theme::accentCoral.withAlpha(deltaFocused ? 0.95f : 0.65f),
                              Theme::accentCoral.withAlpha(deltaFocused ? 0.16f : 0.05f),
                              deltaFocused ? 1.8f : 1.15f);
        }

        // 5. Real-time Per-Bin Gain Reduction Ribbon (hanging down from top 0 dB line!)
        if (btnGr_.getToggleState()) {
            drawGainReductionRibbon(g, plot);
        }

        // 6. Sound Goodizer / Dynamic Carver EQ Curve overlay
        drawEqCurve(g, plot);

        // 7. Detected Stationary Whine & Tracked Tonal Partial markers
        drawWhineAndPartialMarkers(g, plot);

        g.restoreState();

        // Axis labels (outside clipped plot area)
        drawAxisLabels(g, plot);

        // Subtle interactive drag hint in top-right
        g.setColour(Theme::textMuted.withAlpha(0.8f));
        g.setFont(Theme::fontLabel(10.0f));
        const juce::String bandHint = activeBandHint();
        g.drawText(bandHint, static_cast<int>(plot.getRight()) - 280, static_cast<int>(outer.getY()) + 6,
                   268, 18, juce::Justification::centredRight, true);
    }

    // Interactive band edge dragging directly on the spectrum display!
    void mouseMove(const juce::MouseEvent& e) override {
        const auto mode = hitTestBand(e.position);
        if (mode == DragMode::LeftEdge || mode == DragMode::RightEdge)
            setMouseCursor(juce::MouseCursor::LeftRightResizeCursor);
        else if (mode == DragMode::WholeBand)
            setMouseCursor(juce::MouseCursor::DraggingHandCursor);
        else
            setMouseCursor(juce::MouseCursor::NormalCursor);
    }

    void mouseDown(const juce::MouseEvent& e) override {
        dragMode_ = hitTestBand(e.position);
        if (dragMode_ == DragMode::None) return;

        auto [loId, hiId] = activeBandParamIds();
        if (loId.isEmpty() || hiId.isEmpty()) { dragMode_ = DragMode::None; return; }

        dragStartFreq_ = xToFreq(e.position.x, plotArea());
        dragInitLo_ = getRawParam(loId);
        dragInitHi_ = getRawParam(hiId);

        if (auto* pLo = apvts_.getParameter(loId)) pLo->beginChangeGesture();
        if (auto* pHi = apvts_.getParameter(hiId)) pHi->beginChangeGesture();
    }

    void mouseDrag(const juce::MouseEvent& e) override {
        if (dragMode_ == DragMode::None) return;
        auto [loId, hiId] = activeBandParamIds();
        if (loId.isEmpty() || hiId.isEmpty()) return;

        const auto plot = plotArea();
        const float curFreq = xToFreq(juce::jlimit(plot.getX(), plot.getRight(), e.position.x), plot);

        if (dragMode_ == DragMode::LeftEdge) {
            const float newLo = juce::jlimit(40.0f, dragInitHi_ - 150.0f, curFreq);
            setRawParam(loId, newLo);
        } else if (dragMode_ == DragMode::RightEdge) {
            const float newHi = juce::jlimit(dragInitLo_ + 150.0f, 20000.0f, curFreq);
            setRawParam(hiId, newHi);
        } else if (dragMode_ == DragMode::WholeBand) {
            const float ratio = curFreq / std::max(20.0f, dragStartFreq_);
            float newLo = dragInitLo_ * ratio;
            float newHi = dragInitHi_ * ratio;
            if (newLo < 60.0f) {
                const float scale = 60.0f / std::max(1.0f, newLo);
                newLo *= scale; newHi *= scale;
            }
            if (newHi > 19800.0f) {
                const float scale = 19800.0f / newHi;
                newLo *= scale; newHi *= scale;
            }
            setRawParam(loId, newLo);
            setRawParam(hiId, newHi);
        }
        repaint();
    }

    void mouseUp(const juce::MouseEvent&) override {
        if (dragMode_ == DragMode::None) return;
        auto [loId, hiId] = activeBandParamIds();
        if (auto* pLo = apvts_.getParameter(loId)) pLo->endChangeGesture();
        if (auto* pHi = apvts_.getParameter(hiId)) pHi->endChangeGesture();
        dragMode_ = DragMode::None;
    }

private:
    enum class DragMode { None, LeftEdge, RightEdge, WholeBand };

    static constexpr float kMinFreq = 20.0f;
    static constexpr float kMaxFreq = 20000.0f;
    static constexpr float kMinDb   = -90.0f;
    static constexpr float kMaxDb   = 6.0f;

    juce::Rectangle<float> plotArea() const noexcept {
        return getLocalBounds().toFloat().withTrimmedLeft(34.0f).withTrimmedRight(30.0f)
                                         .withTrimmedTop(28.0f).withTrimmedBottom(22.0f);
    }

    static float freqToX(float hz, juce::Rectangle<float> plot) noexcept {
        const float f = juce::jlimit(kMinFreq, kMaxFreq, hz);
        const float norm = std::log(f / kMinFreq) / std::log(kMaxFreq / kMinFreq);
        return plot.getX() + norm * plot.getWidth();
    }

    static float xToFreq(float x, juce::Rectangle<float> plot) noexcept {
        const float norm = juce::jlimit(0.0f, 1.0f, (x - plot.getX()) / std::max(1.0f, plot.getWidth()));
        return kMinFreq * std::pow(kMaxFreq / kMinFreq, norm);
    }

    static float dbToY(float db, juce::Rectangle<float> plot) noexcept {
        const float norm = juce::jlimit(0.0f, 1.0f, (db - kMinDb) / (kMaxDb - kMinDb));
        return plot.getBottom() - norm * plot.getHeight();
    }

    std::pair<juce::String, juce::String> activeBandParamIds() const {
        switch (activeTab_) {
            case 0: return {ParamID::startHz, ParamID::endHz};
            case 1: return {ParamID::deqStartHz, ParamID::deqEndHz};
            case 2: return {ParamID::swishStartHz, ParamID::swishEndHz};
            default: return {{}, {}};
        }
    }

    juce::Colour activeBandColour() const {
        switch (activeTab_) {
            case 0: return Theme::accentCyan;
            case 1: return Theme::accentAmber;
            case 2: return Theme::accentViolet;
            case 3: return Theme::accentIndigo;
            case 4: return Theme::accentEmerald;
            default: return Theme::accentCoral;
        }
    }

    juce::String activeBandHint() const {
        switch (activeTab_) {
            case 0: return "DRAG SHIMMER BAND (" + juce::String(params_.startHz / 1000.0f, 1) + "-" + juce::String(params_.endHz / 1000.0f, 1) + " kHz)";
            case 1: return "DRAG DE-RES BAND (" + juce::String(static_cast<int>(params_.deqStartHz)) + " Hz-" + juce::String(params_.deqEndHz / 1000.0f, 1) + " kHz)";
            case 2: return "DRAG SWISH BAND (" + juce::String(params_.swishStartHz / 1000.0f, 1) + "-" + juce::String(params_.swishEndHz / 1000.0f, 1) + " kHz)";
            case 3: return "TONAL HARMONIC FIELD & HF RESYNTHESIS";
            case 4: return "SOUND GOODIZER 5-BAND PERCEPTUAL EQ & MONO SUB";
            default: return "MASTERING SUBSONIC HPF & TRUE-PEAK CEILING";
        }
    }

    float getRawParam(const juce::String& id) const {
        if (auto* v = apvts_.getRawParameterValue(id)) return v->load();
        return 0.0f;
    }

    void setRawParam(const juce::String& id, float raw) {
        if (auto* p = apvts_.getParameter(id))
            p->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, p->convertTo0to1(raw)));
    }

    DragMode hitTestBand(juce::Point<float> pt) const {
        const auto plot = plotArea();
        if (!plot.contains(pt)) return DragMode::None;
        auto [loId, hiId] = activeBandParamIds();
        if (loId.isEmpty()) return DragMode::None;

        const float x0 = freqToX(getRawParam(loId), plot);
        const float x1 = freqToX(getRawParam(hiId), plot);
        constexpr float kEdgeTol = 8.0f;
        if (std::abs(pt.x - x0) <= kEdgeTol) return DragMode::LeftEdge;
        if (std::abs(pt.x - x1) <= kEdgeTol) return DragMode::RightEdge;
        if (pt.x > x0 + kEdgeTol && pt.x < x1 - kEdgeTol && pt.y < plot.getY() + 34.0f)
            return DragMode::WholeBand;
        return DragMode::None;
    }

    void drawGrid(juce::Graphics& g, juce::Rectangle<float> plot) const {
        constexpr int freqLines[] = {
            30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 8000, 10000, 16000
        };
        for (int f : freqLines) {
            const float x = freqToX(static_cast<float>(f), plot);
            const bool major = (f == 100 || f == 1000 || f == 5000 || f == 10000);
            g.setColour(major ? Theme::gridLineMajor : Theme::gridLine);
            g.drawVerticalLine(static_cast<int>(std::lround(x)), plot.getY(), plot.getBottom());
        }

        constexpr int dbLines[] = {0, -12, -24, -36, -48, -60, -72, -84};
        for (int db : dbLines) {
            const float y = dbToY(static_cast<float>(db), plot);
            g.setColour((db == 0 || db == -24) ? Theme::gridLineMajor : Theme::gridLine);
            g.drawHorizontalLine(static_cast<int>(std::lround(y)), plot.getX(), plot.getRight());
        }
    }

    void drawActiveBandOverlay(juce::Graphics& g, juce::Rectangle<float> plot) const {
        const auto col = activeBandColour();

        auto [loId, hiId] = activeBandParamIds();
        if (loId.isNotEmpty() && hiId.isNotEmpty()) {
            const float loHz = getRawParam(loId);
            const float hiHz = getRawParam(hiId);
            const float x0 = freqToX(loHz, plot);
            const float x1 = freqToX(hiHz, plot);

            juce::ColourGradient bandGrad(col.withAlpha(0.14f), x0, plot.getY(),
                                          col.withAlpha(0.03f), x0, plot.getBottom(), false);
            g.setGradientFill(bandGrad);
            g.fillRect(x0, plot.getY(), std::max(2.0f, x1 - x0), plot.getHeight());

            // Crisp draggable edge lines + pill grab handles
            g.setColour(col.withAlpha(0.75f));
            g.drawVerticalLine(static_cast<int>(x0), plot.getY(), plot.getBottom());
            g.drawVerticalLine(static_cast<int>(x1), plot.getY(), plot.getBottom());

            g.setColour(col);
            g.fillRoundedRectangle(x0 - 2.5f, plot.getCentreY() - 14.0f, 5.0f, 28.0f, 2.5f);
            g.fillRoundedRectangle(x1 - 2.5f, plot.getCentreY() - 14.0f, 5.0f, 28.0f, 2.5f);
        } else if (activeTab_ == 4 && params_.bassMono) {
            // Mono Bass cutoff highlight
            const float xCut = freqToX(params_.bassMonoHz, plot);
            g.setColour(Theme::accentEmerald.withAlpha(0.10f));
            g.fillRect(plot.getX(), plot.getY(), xCut - plot.getX(), plot.getHeight());
            g.setColour(Theme::accentEmerald.withAlpha(0.8f));
            g.drawVerticalLine(static_cast<int>(xCut), plot.getY(), plot.getBottom());
        } else if (activeTab_ == 3 && params_.hfResynth) {
            const float xLp = freqToX(params_.hfLpHz, plot);
            g.setColour(Theme::accentIndigo.withAlpha(0.12f));
            g.fillRect(xLp, plot.getY(), plot.getRight() - xLp, plot.getHeight());
            g.setColour(Theme::accentIndigo.withAlpha(0.8f));
            g.drawVerticalLine(static_cast<int>(xLp), plot.getY(), plot.getBottom());
        } else if (activeTab_ == 5 && params_.masterEnabled) {
            if (params_.hpHz > 0.5f) {
                const float xHp = freqToX(params_.hpHz, plot);
                g.setColour(Theme::accentCoral.withAlpha(0.12f));
                g.fillRect(plot.getX(), plot.getY(), xHp - plot.getX(), plot.getHeight());
                g.setColour(Theme::accentCoral.withAlpha(0.8f));
                g.drawVerticalLine(static_cast<int>(xHp), plot.getY(), plot.getBottom());
            }
            const float yCeil = dbToY(params_.ceilingDbtp, plot);
            g.setColour(Theme::accentCoral.withAlpha(0.85f));
            g.drawHorizontalLine(static_cast<int>(yCeil), plot.getX(), plot.getRight());
        }
    }

    void drawSpectrumTrace(juce::Graphics& g,
                           juce::Rectangle<float> plot,
                           const std::array<float, TelemetryFrame::kSpectrumPoints>& specDb,
                           juce::Colour strokeCol,
                           juce::Colour fillCol,
                           float strokeWidth) const {
        constexpr int N = TelemetryFrame::kSpectrumPoints;
        juce::Path strokePath;
        for (int i = 0; i < N; ++i) {
            const float normX = static_cast<float>(i) / static_cast<float>(N - 1);
            const float x = plot.getX() + normX * plot.getWidth();
            const float y = dbToY(specDb[static_cast<size_t>(i)], plot);
            if (i == 0) strokePath.startNewSubPath(x, y);
            else        strokePath.lineTo(x, y);
        }

        if (!fillCol.isTransparent()) {
            juce::Path fillPath(strokePath);
            fillPath.lineTo(plot.getRight(), plot.getBottom());
            fillPath.lineTo(plot.getX(), plot.getBottom());
            fillPath.closeSubPath();

            juce::ColourGradient grad(fillCol, plot.getX(), plot.getY(),
                                      fillCol.withAlpha(0.0f), plot.getX(), plot.getBottom(), false);
            g.setGradientFill(grad);
            g.fillPath(fillPath);
        }

        g.setColour(strokeCol);
        g.strokePath(strokePath, juce::PathStrokeType(strokeWidth, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    void drawDashedCurve(juce::Graphics& g,
                         juce::Rectangle<float> plot,
                         const std::array<float, TelemetryFrame::kSpectrumPoints>& specDb,
                         juce::Colour col,
                         float width) const {
        constexpr int N = TelemetryFrame::kSpectrumPoints;
        juce::Path p;
        for (int i = 0; i < N; i += 2) {
            const float normX = static_cast<float>(i) / static_cast<float>(N - 1);
            const float x = plot.getX() + normX * plot.getWidth();
            const float y = dbToY(specDb[static_cast<size_t>(i)], plot);
            if (i == 0) p.startNewSubPath(x, y);
            else        p.lineTo(x, y);
        }
        juce::Path dashed;
        const float lengths[2] = {4.0f, 4.0f};
        juce::PathStrokeType(width).createDashedStroke(dashed, p, lengths, 2);
        g.setColour(col);
        g.fillPath(dashed);
    }

    void drawGainReductionRibbon(juce::Graphics& g, juce::Rectangle<float> plot) const {
        constexpr int N = TelemetryFrame::kSpectrumPoints;
        const float yZero = dbToY(0.0f, plot);
        const float maxDepthPx = plot.getHeight() * 0.45f; // 24 dB max GR ribbon depth

        bool anyGr = false;
        for (float v : frame_.gainRedDb)
            if (v > 0.15f) { anyGr = true; break; }
        if (!anyGr) return;

        juce::Path strokePath;
        for (int i = 0; i < N; ++i) {
            const float normX = static_cast<float>(i) / static_cast<float>(N - 1);
            const float x = plot.getX() + normX * plot.getWidth();
            const float grNorm = juce::jlimit(0.0f, 1.0f, frame_.gainRedDb[static_cast<size_t>(i)] / 24.0f);
            const float y = yZero + grNorm * maxDepthPx;
            if (i == 0) strokePath.startNewSubPath(x, y);
            else        strokePath.lineTo(x, y);
        }

        juce::Path fillPath(strokePath);
        fillPath.lineTo(plot.getRight(), yZero);
        fillPath.lineTo(plot.getX(), yZero);
        fillPath.closeSubPath();

        juce::ColourGradient grad(Theme::accentAmber.withAlpha(0.32f), plot.getX(), yZero,
                                  Theme::accentCoral.withAlpha(0.10f), plot.getX(), yZero + maxDepthPx, false);
        g.setGradientFill(grad);
        g.fillPath(fillPath);

        g.setColour(Theme::accentAmber.withAlpha(0.92f));
        g.strokePath(strokePath, juce::PathStrokeType(1.4f));
    }

    void drawEqCurve(juce::Graphics& g, juce::Rectangle<float> plot) const {
        bool anyEq = false;
        for (float v : frame_.eqCurveDb)
            if (std::abs(v) > 0.08f) { anyEq = true; break; }
        if (!anyEq && activeTab_ != 4) return;

        constexpr int N = TelemetryFrame::kSpectrumPoints;
        const float yCenter = dbToY(-24.0f, plot);
        const float pxPerDb = plot.getHeight() / 24.0f;

        juce::Path eqPath;
        for (int i = 0; i < N; ++i) {
            const float normX = static_cast<float>(i) / static_cast<float>(N - 1);
            const float x = plot.getX() + normX * plot.getWidth();
            const float y = yCenter - frame_.eqCurveDb[static_cast<size_t>(i)] * pxPerDb;
            if (i == 0) eqPath.startNewSubPath(x, y);
            else        eqPath.lineTo(x, y);
        }
        g.setColour(Theme::accentEmerald.withAlpha(activeTab_ == 4 ? 0.92f : 0.42f));
        g.strokePath(eqPath, juce::PathStrokeType(activeTab_ == 4 ? 2.0f : 1.25f,
                                                  juce::PathStrokeType::curved,
                                                  juce::PathStrokeType::rounded));
    }

    void drawWhineAndPartialMarkers(juce::Graphics& g, juce::Rectangle<float> plot) const {
        // Stationary whine diamonds from De-Resonator
        for (int i = 0; i < std::min(frame_.numWhines, 8); ++i) {
            const float f = frame_.whineFreqHz[static_cast<size_t>(i)];
            const float d = frame_.whineDepthDb[static_cast<size_t>(i)];
            if (f < kMinFreq || f > kMaxFreq) continue;
            const float x = freqToX(f, plot);
            const float y = dbToY(0.0f, plot) + juce::jlimit(6.0f, 65.0f, d * 4.5f);

            g.setColour(Theme::accentAmber.withAlpha(0.45f));
            g.drawVerticalLine(static_cast<int>(x), dbToY(0.0f, plot), y);

            juce::Path diam;
            diam.startNewSubPath(x, y - 4.0f);
            diam.lineTo(x + 4.0f, y);
            diam.lineTo(x, y + 4.0f);
            diam.lineTo(x - 4.0f, y);
            diam.closeSubPath();
            g.setColour(Theme::accentAmber);
            g.fillPath(diam);
        }

        // Tracked tonal partial pins (bottom edge glow ticks)
        const int nPart = std::min(frame_.numPartials, 16);
        for (int i = 0; i < nPart; ++i) {
            const float f = frame_.partialFreqHz[static_cast<size_t>(i)];
            const float shift = frame_.partialShiftCents[static_cast<size_t>(i)];
            if (f < kMinFreq || f > kMaxFreq) continue;
            const float x = freqToX(f, plot);
            const bool corrected = std::abs(shift) > 0.2f;
            g.setColour(corrected ? Theme::accentViolet : Theme::accentIndigo.withAlpha(0.45f));
            g.fillEllipse(x - 2.5f, plot.getBottom() - 7.0f, 5.0f, 5.0f);
        }
    }

    void drawAxisLabels(juce::Graphics& g, juce::Rectangle<float> plot) const {
        g.setFont(Theme::fontMono(9.5f));
        g.setColour(Theme::textMuted);

        // Frequency labels along bottom
        struct FreqTick { float hz; const char* text; };
        constexpr FreqTick ticks[] = {
            {50, "50"}, {100, "100"}, {200, "200"}, {500, "500"},
            {1000, "1k"}, {2000, "2k"}, {3000, "3k"}, {5000, "5k"},
            {8000, "8k"}, {10000, "10k"}, {16000, "16k"}
        };
        for (const auto& t : ticks) {
            const float x = freqToX(t.hz, plot);
            g.drawText(t.text, static_cast<int>(x) - 18, static_cast<int>(plot.getBottom()) + 3,
                       36, 14, juce::Justification::centred, false);
        }

        // Left dB scale
        constexpr float dbTicks[] = {0, -12, -24, -48, -72};
        for (float db : dbTicks) {
            const float y = dbToY(db, plot);
            g.drawText(juce::String(static_cast<int>(db)), 3, static_cast<int>(y) - 6,
                       27, 12, juce::Justification::centredRight, false);
        }

        // Right Gain Reduction scale (0 .. -24 dB)
        const float yZero = dbToY(0.0f, plot);
        const float maxDepthPx = plot.getHeight() * 0.45f;
        g.setColour(Theme::accentAmber.withAlpha(0.7f));
        g.drawText("0", static_cast<int>(plot.getRight()) + 3, static_cast<int>(yZero) - 6, 24, 12, juce::Justification::centredLeft, false);
        g.drawText("-12", static_cast<int>(plot.getRight()) + 3, static_cast<int>(yZero + maxDepthPx * 0.5f) - 6, 24, 12, juce::Justification::centredLeft, false);
        g.drawText("-24", static_cast<int>(plot.getRight()) + 3, static_cast<int>(yZero + maxDepthPx) - 6, 24, 12, juce::Justification::centredLeft, false);
    }

    juce::AudioProcessorValueTreeState& apvts_;
    TelemetryFrame frame_{};
    EngineParams params_{};
    int activeTab_ = 0;

    DragMode dragMode_ = DragMode::None;
    float dragStartFreq_ = 1000.0f;
    float dragInitLo_ = 5100.0f;
    float dragInitHi_ = 7200.0f;

    juce::TextButton btnPre_, btnPost_, btnDelta_, btnMask_, btnGr_;
};

} // namespace deshimmer::ui
