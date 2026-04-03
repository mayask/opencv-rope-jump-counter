#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD"

# Run everything in one Python process for reliability
venv/bin/python -c "
import cv2, time, numpy as np, sys, re
sys.path.insert(0, '.')

# --- Phase 1: Inference benchmark ---
from src.detection.pose import PoseDetector

cap = cv2.VideoCapture('tests/fixtures/7-jumps.mp4')
ret, frame = cap.read()
cap.release()

det = PoseDetector()

# Warmup (more iterations for stable measurements)
for _ in range(15):
    det.process_frame(frame)

# Benchmark (30 iterations for better median)
times = []
for i in range(30):
    start = time.time()
    det.process_frame(frame)
    elapsed = time.time() - start
    times.append(elapsed * 1000)

times.sort()
median_ms = times[len(times)//2]
mean_ms = sum(times) / len(times)
uses_torch = 1 if 'torch' in sys.modules else 0

print(f'Inference: median={median_ms:.1f}ms mean={mean_ms:.1f}ms uses_torch={uses_torch}')
print(f'METRIC inference_ms={median_ms:.1f}')
print(f'METRIC uses_torch={uses_torch}')
" 2>&1

# --- Phase 2: Accuracy tests ---
TEST_OUTPUT=$(venv/bin/python tests/test_jump_detection.py 2>&1) || true
echo "$TEST_OUTPUT" | tail -20

# Parse test results in a separate Python call, passing via file
TMPFILE=$(mktemp)
echo "$TEST_OUTPUT" > "$TMPFILE"

venv/bin/python -c "
import re, sys

with open('$TMPFILE') as f:
    output = f.read()

results = []
for line in output.split('\n'):
    m = re.match(r'  ([✓✗]) (.+?): expected (\S+), got (\d+)', line)
    if m:
        passed = m.group(1) == '✓'
        name = m.group(2)
        expected_str = m.group(3)
        detected = int(m.group(4))
        if '-' in expected_str:
            parts = expected_str.split('-')
            min_exp, max_exp = int(parts[0]), int(parts[1])
        else:
            min_exp = max_exp = int(expected_str)
        results.append((name, min_exp, max_exp, detected, passed))

tests_passed = sum(1 for r in results if r[4])
false_positives = sum(r[3] for r in results if r[1] == 0 and r[2] == 0 and r[3] > 0)
total_error = 0
for name, min_exp, max_exp, detected, passed in results:
    if detected < min_exp:
        total_error += min_exp - detected
    elif detected > max_exp:
        total_error += detected - max_exp

print(f'METRIC tests_passed={tests_passed}')
print(f'METRIC false_positives={false_positives}')
print(f'METRIC total_error={total_error}')
"

rm -f "$TMPFILE"
