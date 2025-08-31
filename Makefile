# Makefile for VDP system

.PHONY: setup simulate label features train evaluate pipeline lint test clean help

# Default target
help:
	@echo "VDP System - Available commands:"
	@echo "  setup     - Install dependencies and setup pre-commit"
	@echo "  simulate  - Generate synthetic data"
	@echo "  label     - Construct visit duration labels"
	@echo "  features  - Build features for modeling"
	@echo "  train     - Train VDP models"
	@echo "  evaluate  - Evaluate model performance"
	@echo "  pipeline  - Run complete end-to-end pipeline"
	@echo "  lint      - Run code formatting and linting"
	@echo "  test      - Run tests"
	@echo "  clean     - Clean generated files"

# Setup
setup:
	pip install -e .
	pre-commit install
	@echo "Setup completed"

# Data pipeline
simulate:
	vdp simulate --config src/vdp/config/defaults.yaml --outdir data/raw

label:
	vdp label --raw data/raw --outdir data/interim --methods clean,prop,em

features:
	vdp features --interim data/interim --outdir data/processed

# Modeling
train:
	vdp train --config src/vdp/config/defaults.yaml --model glm --outdir models
	vdp train --config src/vdp/config/defaults.yaml --model lgbm_quantile --outdir models

evaluate:
	vdp evaluate --processed data/processed --models models --report reports/experiments/exp_001

# End-to-end pipeline
pipeline:
	vdp pipeline --config src/vdp/config/defaults.yaml

# Code quality
lint:
	black src/ tests/
	isort src/ tests/
	ruff check src/ tests/

test:
	pytest tests/ -v

# Cleanup
clean:
	rm -rf data/raw/*.parquet
	rm -rf data/interim/*.parquet
	rm -rf data/processed/*.parquet
	rm -rf models/*.pkl
	rm -rf reports/experiments/*
	@echo "Cleaned generated files"
