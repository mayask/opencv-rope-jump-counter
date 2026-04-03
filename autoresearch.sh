#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD"

# Measure inference time on a representative frame
INFERENCE_OUTPUT=$(venv/bin/python -c "
import cv2, time, numpy as np, sys
sys.path.insert(0, '.')
from src.detection.pose import PoseDetector

cap = cv2.VideoCapture('tests/fixtures/7-jumps.mp4')
ret, frame = cap.read()
cap.release()

det = PoseDetector()

# Warmup
for _ in range(5):
    det.process_frame(frame)

# Benchmark (20 iterations for stability)
times = []
for i in range(20):
    start = time.time()
    det.process_frame(frame)
    elapsed = time.time() - start
    times.append(elapsed * 1000)

# Report median for stability
times.sort()
median = times[len(times)//2]
mean = sum(times) / len(times)
print(f'inference_median_ms={median:.1f}')
print(f'inference_mean_ms={mean:.1f}')

# Check if torch is imported (GPU dependency indicator)
import sys as _sys
uses_torch = 'torch' in _sys.modules
print(f'uses_torch={1 if uses_torch else 0}')
" 2>&1) || {
    echo "Inference benchmark failed"
    echo "$INFERENCE_OUTPUT"
    echo "METRIC inference_ms=9999"
    echo "METRIC tests_passed=0"
    exit 1
}

echo "$INFERENCE_OUTPUT"

# Extract inference time
INFERENCE_MS=$(echo "$INFERENCE_OUTPUT" | grep 'inference_median_ms=' | cut -d= -f2)
USES_TORCH=$(echo "$INFERENCE_OUTPUT" | grep 'uses_torch=' | cut -d= -f2)

# Run accuracy tests
TEST_OUTPUT=$(venv/bin/python tests/test_jump_detection.py 2>&1) || true

echo "$TEST_OUTPUT" | tail -20

# Parse test results
venv/bin/python -c "
import re, sys

output = '''$(echo "$TEST_OUTPUT" | sed "s/'/\\\\'/g")'''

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

print(f'METRIC inference_ms=${INFERENCE_MS}')
print(f'METRIC tests_passed={tests_passed}')
print(f'METRIC false_positives={false_positives}')
print(f'METRIC total_error={total_error}')
print(f'METRIC uses_torch=${USES_TORCH}')
"
