.PHONY: help setup model test test-cache test-quick

PYTHON = CUDA_VISIBLE_DEVICES="" PYTHONPATH=$(PWD) venv/bin/python

help:
	@echo "Targets:"
	@echo "  make setup       Create venv, install deps, and generate the pose model"
	@echo "  make model       (Re)generate the exact known-good pose model (yolov8n-pose-416x640.onnx)"
	@echo "  make test        Run acceptance tests (uses cached poses - fast)"
	@echo "  make test-cache  Regenerate pose cache (slow - after changing pose detection)"
	@echo "  make test-quick VIDEO=name.mp4   Run detection on a single fixture"

# One-shot setup for a fresh clone: venv + runtime/dev deps + pinned model.
setup:
	uv venv venv --python 3.11
	uv pip install --python venv/bin/python -r requirements-dev.txt
	$(MAKE) model

# Reproduce the exact working pose model. The model is gitignored, so this is how
# the "setup that was working last time" is pinned. Export toolchain is pinned in
# requirements-export.txt; the source checkpoint sha256 is asserted in the script.
model:
	uv pip install --python venv/bin/python -r requirements-export.txt
	$(PYTHON) scripts/export_model.py

# Run all acceptance tests (uses cached poses - fast)
test:
	$(PYTHON) tests/test_jump_detection.py

# Regenerate pose cache for all videos (slow - runs YOLO inference)
# Run this after changing pose detection algorithm
test-cache:
	$(PYTHON) tests/test_jump_detection.py --cache

# Run quick test on a single video (specify VIDEO=filename.mp4)
test-quick:
	$(PYTHON) -c "from tests.test_jump_detection import process_video; from pathlib import Path; print(process_video(Path('tests/fixtures/$(VIDEO)')))"
