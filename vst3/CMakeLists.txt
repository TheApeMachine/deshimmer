cmake_minimum_required(VERSION 3.22)
project(DeshimmerVST3 VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Keep macOS deployment target modern and clean
if(APPLE)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum macOS deployment version")
endif()

include(FetchContent)

# Fetch JUCE 9.0.6 via release tarball (deterministic, no git invocation required)
FetchContent_Declare(
    JUCE
    URL https://github.com/juce-framework/JUCE/archive/refs/tags/9.0.6.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(JUCE)

set(DESHIMMER_CORE_HEADERS
    src/PluginParams.h
    src/PluginPresets.h
    src/Telemetry.h
    src/dsp/DspUtils.h
    src/dsp/Psychoacoustic.h
    src/dsp/SpatialProcessor.h
    src/dsp/CausalHpss.h
    src/dsp/SpectralStages.h
    src/dsp/HfResynth.h
    src/dsp/TonalRepairRT.h
    src/dsp/MasteringChain.h
    src/dsp/AutoLearn.h
    src/dsp/DeshimmerEngine.h
)

set(DESHIMMER_UI_HEADERS
    src/ui/Theme.h
    src/ui/DeshimmerLookAndFeel.h
    src/ui/ControlComponents.h
    src/ui/SpectrumDisplay.h
    src/ui/MeterStrip.h
    src/ui/ModulePanels.h
    src/ui/PluginEditor.h
)

juce_add_plugin(Deshimmer
    COMPANY_NAME "TheApeMachine"
    COMPANY_WEBSITE "https://github.com/theapemachine/deshimmer"
    PLUGIN_MANUFACTURER_CODE TApM
    PLUGIN_CODE Dshm
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES "Fx" "Restoration" "Mastering" "Analyzer"
    FORMATS VST3 AU Standalone
    PRODUCT_NAME "Deshimmer"
)

target_sources(Deshimmer
    PRIVATE
        src/PluginProcessor.cpp
        src/ui/PluginEditor.cpp
        ${DESHIMMER_CORE_HEADERS}
        ${DESHIMMER_UI_HEADERS}
)

target_include_directories(Deshimmer
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(Deshimmer
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        DONT_SET_USING_JUCE_NAMESPACE=1
)

target_link_libraries(Deshimmer
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
        juce::juce_gui_basics
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags
)

# ---------------------------------------------------------------------------
# C++ DSP & Plugin Verification Suite
# ---------------------------------------------------------------------------
enable_testing()

juce_add_console_app(deshimmer_dsp_tests
    PRODUCT_NAME "DeshimmerDSPTests"
)

target_sources(deshimmer_dsp_tests
    PRIVATE
        tests/test_dsp.cpp
        src/PluginProcessor.cpp
        ${DESHIMMER_CORE_HEADERS}
)

target_include_directories(deshimmer_dsp_tests
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(deshimmer_dsp_tests
    PRIVATE
        DESHIMMER_HEADLESS_TEST=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        DONT_SET_USING_JUCE_NAMESPACE=1
)

target_link_libraries(deshimmer_dsp_tests
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
    PUBLIC
        juce::juce_recommended_config_flags
)

add_test(NAME DeshimmerDSPTests COMMAND deshimmer_dsp_tests)

# ---------------------------------------------------------------------------
# Offscreen UI Snapshot Renderer (for visual QA of every tab)
# ---------------------------------------------------------------------------
juce_add_gui_app(deshimmer_ui_snapshot
    PRODUCT_NAME "DeshimmerUISnapshot"
)

target_sources(deshimmer_ui_snapshot
    PRIVATE
        tests/render_ui_snapshots.cpp
        src/PluginProcessor.cpp
        src/ui/PluginEditor.cpp
        ${DESHIMMER_CORE_HEADERS}
        ${DESHIMMER_UI_HEADERS}
)

target_include_directories(deshimmer_ui_snapshot
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_definitions(deshimmer_ui_snapshot
    PRIVATE
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        DONT_SET_USING_JUCE_NAMESPACE=1
)

target_link_libraries(deshimmer_ui_snapshot
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
        juce::juce_gui_basics
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
)

# ---------------------------------------------------------------------------
# VST3 Host Validation Tool (loads compiled Deshimmer.vst3 and exercises it)
# ---------------------------------------------------------------------------
juce_add_console_app(deshimmer_vst3_validator
    PRODUCT_NAME "DeshimmerVST3Validator"
)

target_sources(deshimmer_vst3_validator
    PRIVATE
        tests/validate_vst3.cpp
)

target_compile_definitions(deshimmer_vst3_validator
    PRIVATE
        JUCE_PLUGINHOST_VST3=1
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        DONT_SET_USING_JUCE_NAMESPACE=1
)

target_link_libraries(deshimmer_vst3_validator
    PRIVATE
        juce::juce_audio_processors
        juce::juce_audio_utils
    PUBLIC
        juce::juce_recommended_config_flags
)
