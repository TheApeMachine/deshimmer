# Deshimmer Real-Time VST3 / AU / Standalone Plugin

A native C++20 / JUCE 9 real-time streaming audio restoration, tonal stabilization, Sound Goodizer, and mastering plugin porting **every offline DSP engine** from Deshimmer into a zero-allocation, sample-accurate VST3 plugin with a 60 fps forensic studio UI.

## Real-Time DSP Architecture

| Offline Deshimmer Engine | Real-Time Streaming Port (`vst3/src/dsp/`) |
|---|---|
| `spatial.py` (`align_lr_delay`, `balance_lr_spectrum`, `dynamic_spectral_carver`) | `SpatialProcessor.h` — causal ±3 ms cross-correlation aligner with clickless crossfade, EMA L/R spectral balancer (±3 dB), and frame-level Dynamic Spectral Carver |
| `psychoacoustic.py` (ATH, Bark spreading, temporal decay) | `Psychoacoustic.h` — Terhardt ATH, precomputed banded Bark spreading matrix (`-25/-10 dB/Bark`, `-18 dB` SMR), and flatness-gated forward temporal masking decay |
| `hpss.py` (2D median HPSS) | `CausalHpss.h` — causal temporal/spectral median ring buffer producing Wiener soft harmonic/percussive masks |
| `stages/expander.py` | `SpectralStages.h::ExpanderStageRT` — sub-threshold HF downward expander |
| `stages/denoise.py` | `SpectralStages.h::SmartDenoiseStageRT` — Martin-style sliding sub-block minimum statistics + Decision-Directed (`α=0.98`) Wiener gain |
| `stages/deresonator.py` | `SpectralStages.h::DeResonatorStageRT` — median-baseline resonance notch, persistence EMA, stationary Time-Floor detector, magnitude inpainting, live whine telemetry |
| `stages/shimmer.py` | `SpectralStages.h::ShimmerStageRT` — dual-threshold flatness/density-gated shimmer suppressor with magnitude inpainting |
| `stages/gain.py` | `SpectralStages.h::GainApplicationStageRT` — combined attenuation cap / nuclear mode, psychoacoustic masking floor, phase-preserving M/S side scaling |
| `stages/noise_resynth.py` | `SpectralStages.h::NoiseResynthStageRT` — random-phase texture de-crystallization |
| `stages/phase_blur.py` | `SpectralStages.h::PhaseBlurStageRT` — HPSS-gated high-Q phase dispersion |
| `stages/swish.py` + `measurements.py` | `SpectralStages.h::SwishRepairStageRT` — causal phase instability detector + weighted inter-frame & inter-bin phasor smoothing |
| `stages/decorrelation.py` | `SpectralStages.h::HfDecorrelationStageRT` — coherence-gated upper-band L/R phase de-lock |
| `stages/low_end.py`, `tonal_balance.py`, `transient_punch.py`, `stereo_translation.py`, `harmonic_enhance.py` | `SpectralStages.h` — complete 5-stage Sound Goodizer suite (Mono Bass + Boom Tighten, 5-Band Log-Gaussian EQ, Microdynamic Punch, Mono-Invariant Safe Stereo Width, Phase-Coherent 2nd/3rd/4th Overtone Sheen) |
| `resynth.py` | `HfResynth.h` — causal LR4 crossover + Butterworth BP + `tanh` harmonic exciter + tilt filter + artifact-confidence blend |
| `tonal/{tracking,harmonic_field,repair}.py` | `TonalRepairRT.h` — real-time zero-padded Hann QIFFT partial tracker (Hann-lobe residual <= 0.15) + online alternating-median HarmonicField + continuous-phase Cubic Hermite sinusoidal residual replacement |
| `mastering.py` | `MasteringChain.h` — DC blocker, Butterworth subsonic HPF, exact ITU-R BS.1770-4 K-weighted LUFS (M/S/I) + Auto-Leveler, 4x polyphase True-Peak Lookahead PDR Limiter |
| `autotune/analyzer.py` | `AutoLearn.h` — real-time 3.5-second **AUTO LEARN** scene analyzer configuring shimmer, whine, denoise, swish, tonal balance, punch, mono bass, and stereo safety live |

## Mathematical Guarantees

- **Exact COLA Reconstruction**: 75%-overlap periodic $\sqrt{\text{Hann}}$ WOLA guarantees bit-exact unity pass-through (`< 1e-6` error) with exact PDC latency reported to the DAW (`n_fft + 512 + lookahead`).
- **Exact Bypass & Forensic Delta Contracts**: Sample-accurate dry delay lines guarantee `mix = 0` null pass-through and algebraic residual invertibility (`output + delta == dry_aligned`), plus **Repair-Only Diff** monitoring.

## Build, Test & Install

```bash
# Build Release VST3, AU, and Standalone
make vst3

# Run all 25 C++ DSP tests + live VST3 host bundle validation
make vst3-test

# Install Deshimmer.vst3 and Deshimmer.component into ~/Library/Audio/Plug-Ins/
make vst3-install
```

Built bundles are located at:
- **VST3**: `vst3/build/Deshimmer_artefacts/Release/VST3/Deshimmer.vst3`
- **AU**: `vst3/build/Deshimmer_artefacts/Release/AU/Deshimmer.component`
- **Standalone**: `vst3/build/Deshimmer_artefacts/Release/Standalone/Deshimmer.app`
