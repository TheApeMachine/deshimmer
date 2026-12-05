#pragma once

#include "../Telemetry.h"
#include "Theme.h"
#include <juce_gui_basics/juce_gui_basics.h>
#include <algorithm>
#include <cmath>

namespace deshimmer::ui {

// ============================================================================
// Precision Studio Metering & Forensic Telemetry Strip (Right Sidebar)
//   - Stereo IN / OUT Peak + RMS meters with ballistic decay & peak hold
//   - Spectral GR + Limiter GR meters
//   - Live ITU-R BS.1770 LUFS (M / S / I) & True Peak (dBTP) tiles
//   - Stereo Phase Correlation (-1..+1) bar + L/R Delay Align readout
//   - Live Flatness / Flux / Tonal Field telemetry badges
// ============================================================================
class MeterStrip : public juce::Component {
public:
    void updateTelemetry(const TelemetryFrame& f) noexcept {
        tel_ = f;
        auto smooth = [](float& cur, float target) noexcept {
            cur = (target > cur) ? (0.35f * cur + 0.65f * target) : (0.86f * cur + 0.14f * target);
        };
        smooth(inPkL_,  linToNorm(f.inPeakL));
        smooth(inPkR_,  linToNorm(f.inPeakR));
        smooth(inRmsL_, linToNorm(f.inRmsL));
        smooth(inRmsR_, linToNorm(f.inRmsR));
        smooth(outPkL_,  linToNorm(f.outPeakL));
        smooth(outPkR_,  linToNorm(f.outPeakR));
        smooth(outRmsL_, linToNorm(f.outRmsL));
        smooth(outRmsR_, linToNorm(f.outRmsR));
        smooth(specGr_, juce::jlimit(0.0f, 1.0f, f.spectralGrDb / 24.0f));
        smooth(limGr_,  juce::jlimit(0.0f, 1.0f, f.limiterGrDb / 18.0f));

        auto updateHold = [](float val, float& hold, int& timer) noexcept {
            if (val >= hold) { hold = val; timer = 45; }
            else if (timer > 0) --timer;
            else hold = std::max(val, hold - 0.012f);
        };
        updateHold(inPkL_, inHoldL_, inHoldTimerL_);
        updateHold(inPkR_, inHoldR_, inHoldTimerR_);
        updateHold(outPkL_, outHoldL_, outHoldTimerL_);
        updateHold(outPkR_, outHoldR_, outHoldTimerR_);
        repaint();
    }

    void paint(juce::Graphics& g) override {
        const auto outer = getLocalBounds().toFloat();
        g.setColour(Theme::bgCard);
        g.fillRoundedRectangle(outer, 8.0f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(outer.reduced(0.5f), 8.0f, 1.0f);

        auto area = getLocalBounds().reduced(10, 8);

        // Section 1: Stereo IN / OUT + GR vertical meters (top ~52%)
        auto meterBox = area.removeFromTop(148);
        drawVerticalMeters(g, meterBox);

        area.removeFromTop(6);

        // Section 2: LUFS (M, S, I) + True Peak (dBTP) 2x2 grid
        auto lufsBox = area.removeFromTop(54);
        drawLufsGrid(g, lufsBox);

        area.removeFromTop(6);

        // Section 3: Phase Correlation bar (-1..+1) + L/R Lag
        auto corrBox = area.removeFromTop(30);
        drawPhaseCorrelation(g, corrBox);

        area.removeFromTop(5);

        // Section 4: Compact Forensic Telemetry footer
        drawForensicPills(g, area);
    }

private:
    static float linToNorm(float lin) noexcept {
        const float db = 20.0f * std::log10(std::max(lin, 1.0e-5f));
        return juce::jlimit(0.0f, 1.0f, (db + 60.0f) / 60.0f);
    }

    void drawVerticalMeters(juce::Graphics& g, juce::Rectangle<int> box) const {
        auto header = box.removeFromTop(14);
        g.setFont(Theme::fontSection(9.5f));
        g.setColour(Theme::textMuted);

        const int colW = box.getWidth() / 4;
        auto cIn   = box.removeFromLeft(colW);
        auto cOut  = box.removeFromLeft(colW);
        auto cSpGr = box.removeFromLeft(colW);
        auto cLmGr = box;

        g.drawText("IN",     header.removeFromLeft(colW), juce::Justification::centred);
        g.drawText("OUT",    header.removeFromLeft(colW), juce::Justification::centred);
        g.drawText("DSP GR", header.removeFromLeft(colW), juce::Justification::centred);
        g.drawText("LIM GR", header,                      juce::Justification::centred);

        auto drawStereoBar = [&](juce::Rectangle<int> r, float pkL, float pkR, float rmsL, float rmsR,
                                 float holdL, float holdR, juce::Colour topCol, juce::Colour botCol) {
            auto inner = r.reduced(7, 2);
            const int barW = std::max(5, (inner.getWidth() - 3) / 2);
            auto bL = inner.removeFromLeft(barW).toFloat();
            inner.removeFromLeft(3);
            auto bR = inner.removeFromLeft(barW).toFloat();

            auto drawOne = [&](juce::Rectangle<float> bar, float pk, float rms, float hold) {
                g.setColour(Theme::bgDeep);
                g.fillRoundedRectangle(bar, 2.0f);
                g.setColour(Theme::borderSubtle.withAlpha(0.6f));
                g.drawRoundedRectangle(bar, 2.0f, 0.7f);

                if (pk > 0.005f) {
                    const float h = bar.getHeight() * pk;
                    juce::ColourGradient grad(topCol, bar.getX(), bar.getY(),
                                              botCol, bar.getX(), bar.getBottom(), false);
                    g.setGradientFill(grad);
                    g.fillRoundedRectangle(bar.getX() + 1.0f, bar.getBottom() - h, bar.getWidth() - 2.0f, h, 1.5f);
                }
                if (rms > 0.005f) {
                    const float hR = bar.getHeight() * rms;
                    g.setColour(juce::Colours::white.withAlpha(0.22f));
                    g.fillRect(bar.getX() + 1.0f, bar.getBottom() - hR, bar.getWidth() - 2.0f, hR);
                }
                if (hold > 0.01f) {
                    const float hy = bar.getBottom() - bar.getHeight() * hold;
                    g.setColour(hold > 0.96f ? Theme::accentCoral : Theme::textPrimary);
                    g.fillRect(bar.getX() + 1.0f, hy - 1.0f, bar.getWidth() - 2.0f, 2.0f);
                }
            };
            drawOne(bL, pkL, rmsL, holdL);
            drawOne(bR, pkR, rmsR, holdR);
        };

        auto drawGrBar = [&](juce::Rectangle<int> r, float grNorm, float grDb, juce::Colour col) {
            auto valRect = r.removeFromBottom(14);
            auto bar = r.reduced(13, 2).toFloat();
            g.setColour(Theme::bgDeep);
            g.fillRoundedRectangle(bar, 2.0f);
            g.setColour(Theme::borderSubtle.withAlpha(0.6f));
            g.drawRoundedRectangle(bar, 2.0f, 0.7f);

            if (grNorm > 0.005f) {
                const float h = bar.getHeight() * grNorm;
                g.setColour(col);
                g.fillRoundedRectangle(bar.getX() + 1.0f, bar.getY() + 1.0f, bar.getWidth() - 2.0f, std::max(2.0f, h - 1.0f), 1.5f);
            }
            g.setFont(Theme::fontMono(9.5f));
            g.setColour(grDb > 0.2f ? col : Theme::textMuted);
            g.drawText(grDb > 0.05f ? ("-" + juce::String(grDb, 1)) : "0.0", valRect, juce::Justification::centred);
        };

        drawStereoBar(cIn,  inPkL_,  inPkR_,  inRmsL_,  inRmsR_,  inHoldL_,  inHoldR_,
                      Theme::textSecondary, Theme::textMuted);
        drawStereoBar(cOut, outPkL_, outPkR_, outRmsL_, outRmsR_, outHoldL_, outHoldR_,
                      Theme::accentCyan, Theme::accentEmerald);
        drawGrBar(cSpGr, specGr_, tel_.spectralGrDb, Theme::accentAmber);
        drawGrBar(cLmGr, limGr_,  tel_.limiterGrDb,  Theme::accentCoral);
    }

    void drawLufsGrid(juce::Graphics& g, juce::Rectangle<int> box) const {
        auto row1 = box.removeFromTop(25);
        box.removeFromTop(4);
        auto row2 = box.removeFromTop(25);

        auto drawTile = [&](juce::Rectangle<int> r, const juce::String& label, const juce::String& val, juce::Colour col) {
            const auto rf = r.toFloat();
            g.setColour(Theme::bgWell);
            g.fillRoundedRectangle(rf, 4.0f);
            g.setColour(Theme::borderSubtle);
            g.drawRoundedRectangle(rf, 4.0f, 0.8f);

            g.setFont(Theme::fontSection(9.0f));
            g.setColour(Theme::textMuted);
            g.drawText(label, r.reduced(5, 0), juce::Justification::centredLeft);

            g.setFont(Theme::fontMono(10.5f, true));
            g.setColour(col);
            g.drawText(val, r.reduced(5, 0), juce::Justification::centredRight);
        };

        const int halfW = (row1.getWidth() - 4) / 2;
        auto fmtLufs = [](float v) { return (v <= -69.5f) ? "-inf" : juce::String(v, 1); };
        auto fmtTp   = [](float v) { return (v <= -95.0f) ? "-inf" : juce::String(v, 1); };

        drawTile(row1.removeFromLeft(halfW), "LUFS M", fmtLufs(tel_.lufsMomentary), Theme::accentCyan);
        row1.removeFromLeft(4);
        drawTile(row1,                       "LUFS S", fmtLufs(tel_.lufsShortTerm), Theme::textPrimary);

        drawTile(row2.removeFromLeft(halfW), "LUFS I", fmtLufs(tel_.lufsIntegrated), Theme::accentEmerald);
        row2.removeFromLeft(4);
        const bool hotTp = tel_.truePeakDb > -0.95f;
        drawTile(row2,                       "dBTP",   fmtTp(tel_.truePeakDb), hotTp ? Theme::accentCoral : Theme::textPrimary);
    }

    void drawPhaseCorrelation(juce::Graphics& g, juce::Rectangle<int> box) const {
        auto hdr = box.removeFromTop(12);
        g.setFont(Theme::fontSection(9.0f));
        g.setColour(Theme::textMuted);
        g.drawText("PHASE CORR", hdr, juce::Justification::centredLeft);

        g.setFont(Theme::fontMono(9.0f));
        const juce::String lagStr = juce::String("L/R ") + (tel_.detectedLrLagSamples >= 0 ? "+" : "")
                                  + juce::String(tel_.detectedLrLagSamples) + "sm";
        g.setColour(tel_.detectedLrLagSamples != 0 ? Theme::accentAmber : Theme::textMuted);
        g.drawText(lagStr, hdr, juce::Justification::centredRight);

        box.removeFromTop(3);
        const auto bar = box.removeFromTop(10).toFloat();
        g.setColour(Theme::bgDeep);
        g.fillRoundedRectangle(bar, 3.0f);
        g.setColour(Theme::borderSubtle);
        g.drawRoundedRectangle(bar, 3.0f, 0.8f);

        const float cx = bar.getCentreX();
        g.setColour(Theme::borderBright);
        g.drawVerticalLine(static_cast<int>(cx), bar.getY(), bar.getBottom());

        const float corr = juce::jlimit(-1.0f, 1.0f, tel_.phaseCorrelation);
        const float xVal = bar.getX() + (corr + 1.0f) * 0.5f * bar.getWidth();
        const auto col = (corr >= 0.25f) ? Theme::accentEmerald
                       : (corr >= 0.0f ? Theme::accentAmber : Theme::accentCoral);

        const float x0 = std::min(cx, xVal);
        const float x1 = std::max(cx, xVal);
        g.setColour(col.withAlpha(0.75f));
        g.fillRoundedRectangle(x0, bar.getY() + 1.5f, std::max(2.0f, x1 - x0), bar.getHeight() - 3.0f, 2.0f);

        g.setColour(col.brighter(0.3f));
        g.fillRect(xVal - 1.2f, bar.getY() + 0.5f, 2.4f, bar.getHeight() - 1.0f);
    }

    void drawForensicPills(juce::Graphics& g, juce::Rectangle<int> box) const {
        if (box.getHeight() < 12) return;
        g.setFont(Theme::fontMono(9.5f));
        const int w = box.getWidth() / 3;
        auto drawStat = [&](juce::Rectangle<int> r, const juce::String& k, const juce::String& v, juce::Colour c) {
            g.setColour(Theme::textMuted);
            g.drawText(k + " ", r.removeFromTop(11), juce::Justification::centred);
            g.setColour(c);
            g.drawText(v, r, juce::Justification::centred);
        };
        drawStat(box.removeFromLeft(w), "FLAT",  juce::String(tel_.spectralFlatness, 2), Theme::accentCyan);
        drawStat(box.removeFromLeft(w), "FLUX",  juce::String(tel_.transientFlux, 1) + "dB", Theme::accentAmber);
        drawStat(box,                   "TONAL", juce::String(tel_.numFamilies) + "F/" + juce::String(tel_.numPartials) + "P",
                 tel_.numFamilies > 0 ? Theme::accentViolet : Theme::textMuted);
    }

    TelemetryFrame tel_{};
    float inPkL_ = 0.0f, inPkR_ = 0.0f, inRmsL_ = 0.0f, inRmsR_ = 0.0f;
    float outPkL_ = 0.0f, outPkR_ = 0.0f, outRmsL_ = 0.0f, outRmsR_ = 0.0f;
    float specGr_ = 0.0f, limGr_ = 0.0f;
    float inHoldL_ = 0.0f, inHoldR_ = 0.0f, outHoldL_ = 0.0f, outHoldR_ = 0.0f;
    int inHoldTimerL_ = 0, inHoldTimerR_ = 0, outHoldTimerL_ = 0, outHoldTimerR_ = 0;
};

} // namespace deshimmer::ui
