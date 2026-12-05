.PHONY: all run ui cli test clean help install vst3 vst3-test vst3-install

# Default shell
SHELL := /usr/bin/env bash

# Python & UV configuration
VENV ?= .venv
PYTHON ?= $(VENV)/bin/python
DESHIMMER_UI ?= $(VENV)/bin/deshimmer-ui
DESHIMMER_CLI ?= $(VENV)/bin/deshimmer-cli
UV := $(shell command -v uv 2>/dev/null)
MPLCONFIGDIR ?= $(CURDIR)/.matplotlib_cache

# Default target
all: help

## install: Set up virtual environment and install all dependencies
install:
	@mkdir -p $(MPLCONFIGDIR)
	@if [ ! -d "$(VENV)" ]; then \
		echo "==> Creating virtual environment..."; \
		if [ -n "$(UV)" ]; then \
			$(UV) venv $(VENV) && $(UV) pip install -e ".[dev]"; \
		else \
			python3 -m venv $(VENV) && $(PYTHON) -m pip install -e ".[dev]"; \
		fi \
	fi
	@if [ ! -f "$(DESHIMMER_UI)" ]; then \
		if [ -n "$(UV)" ]; then \
			$(UV) pip install -e ".[dev]"; \
		else \
			$(PYTHON) -m pip install -e ".[dev]"; \
		fi \
	fi

## run: Start the interactive Gradio Web UI (bootstrapping dependencies if needed)
run: install
	@echo "==> Launching Deshimmer Gradio Web UI at http://localhost:7860 ..."
	@MPLCONFIGDIR="$(MPLCONFIGDIR)" $(PYTHON) -m deshimmer.ui.app

## ui: Alias for make run
ui: run

## cli: Run the Deshimmer CLI (use ARGS="..." to pass flags)
cli: install
	@MPLCONFIGDIR="$(MPLCONFIGDIR)" $(PYTHON) -m deshimmer.cli $(ARGS)

## test: Run automated unit and regression tests
test: install
	@echo "==> Running test suite..."
	@MPLCONFIGDIR="$(MPLCONFIGDIR)" $(VENV)/bin/pytest tests

## vst3: Build the real-time C++20/JUCE VST3, AU, and Standalone plugin (Release)
vst3:
	@cmake -S vst3 -B vst3/build -G Ninja -DCMAKE_BUILD_TYPE=Release
	@cmake --build vst3/build -j
	@echo "==> Built VST3 bundle: vst3/build/Deshimmer_artefacts/Release/VST3/Deshimmer.vst3"

## vst3-test: Run C++ real-time DSP tests and live VST3 host validation
vst3-test: vst3
	@./vst3/build/deshimmer_dsp_tests_artefacts/Release/deshimmer_dsp_tests
	@./vst3/build/deshimmer_vst3_validator_artefacts/Release/deshimmer_vst3_validator ./vst3/build/Deshimmer_artefacts/Release/VST3/Deshimmer.vst3

## vst3-install: Install Deshimmer.vst3 and Deshimmer.component into user macOS Plug-Ins folders
vst3-install: vst3
	@mkdir -p "$(HOME)/Library/Audio/Plug-Ins/VST3" "$(HOME)/Library/Audio/Plug-Ins/Components"
	@rm -rf "$(HOME)/Library/Audio/Plug-Ins/VST3/Deshimmer.vst3" "$(HOME)/Library/Audio/Plug-Ins/Components/Deshimmer.component"
	@cp -R vst3/build/Deshimmer_artefacts/Release/VST3/Deshimmer.vst3 "$(HOME)/Library/Audio/Plug-Ins/VST3/"
	@cp -R vst3/build/Deshimmer_artefacts/Release/AU/Deshimmer.component "$(HOME)/Library/Audio/Plug-Ins/Components/"
	@echo "==> Installed Deshimmer.vst3 and Deshimmer.component"

## clean: Remove build artifacts, bytecode, and cache directories
clean:
	@echo "==> Cleaning caches and artifacts..."
	@rm -rf build/ dist/ *.egg-info .pytest_cache .uv_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.py[cod]" -delete 2>/dev/null || true

## help: Display this help message
help:
	@echo "Deshimmer - Audio Artifact Reconstruction & Spectral Repair"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "Targets:"
	@grep -E '^## ' $(MAKEFILE_LIST) | sed -e 's/## //g' | awk 'BEGIN {FS = ":"}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'
