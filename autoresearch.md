# Autoresearch: CPU-Optimized Pose Detection with Improved Accuracy

## Objective
Optimize the rope-skipping jump detection system to work without expensive GPU while maintaining or improving accuracy. Currently uses YOLOv8n-pose with PyTorch (~3.3M params, ~44ms/frame on CPU). Explore ONNX Runtime, input resolution tuning, algorithm improvements, and lightweight alternatives to eliminate the PyTorch/CUDA dependency while detecting more jumps correctly.

## Metrics
- **Primary**: `inference_ms` (ms, lower is better) — median CPU inference time per frame
- **Secondary**: 
  - `tests_passed` — number of tests passing out of 11 (MUST stay at 11)
  - `false_positives` — false positive jumps across all 0-expected videos (MUST stay at 0)
  - `total_error` — sum of absolute errors across all test videos
  - `uses_torch` — 1 if PyTorch is loaded, 0 if eliminated (goal: 0)

## How to Run
`./autoresearch.sh` — outputs `METRIC name=number` lines.

## Files in Scope
- `src/detection/pose.py` — pose extraction, YOLO model loading, keypoint processing, person tracking
- `src/detection/jump.py` — jump detection from pose data, rhythm/amplitude/drift validation
- `requirements.txt` — dependencies (goal: remove torch dependency)
- `Makefile` — test commands

## Off Limits
- `tests/test_jump_detection.py` — test harness (do not modify to game results)
- `tests/fixtures/` — test videos and cached poses (do not modify caches directly)
- `tests/fixtures/.cache/` — cached pose data (regenerate only via `make test-cache`)
- Test video filenames and expected counts — these are ground truth

## Constraints
- All 11 tests must pass — discard ANY run where tests_passed < 11
- Changes to pose.py that affect pose detection require regenerating cache (`make test-cache`)
- Changes to jump.py only need `make test`
- No overfitting to benchmarks — changes should be principled, not threshold hacking
- Use CPU-only inference (CUDA_VISIBLE_DEVICES="")

## Architecture Notes
- `pose.py` extracts body positions from video frames using YOLO → used during live inference and cache generation
- `jump.py` processes body position timeseries to detect jumps → used during both live and cached tests
- Tests use cached pose detections from `.cache/` dir; pose.py changes need `make test-cache`
- Test clock is simulated based on video FPS, patches `time.time` in jump.py
- ONNX models already exported: yolov8n-pose-{320,416,480,640}.onnx

## Key Performance Data
- PyTorch YOLOv8n-pose 640px: ~44ms/frame CPU
- ONNX Runtime 640px: ~45ms/frame (same speed, but no torch dep!)
- ONNX Runtime 480px: ~28ms/frame
- ONNX Runtime 416px: ~24ms/frame
- ONNX Runtime 320px: ~17ms/frame
- Frame resize from 1920x1080 to 640px already happens in pose.py

## What's Been Tried

### Baseline (40.8ms)
- YOLOv8n-pose with PyTorch, 640px input
- Uses torch: yes (1.5GB+ dependency)

### ONNX Runtime 640px (47-48ms) — WORSE
- Same resolution as PyTorch but ONNX inference is ~5ms slower
- Preprocessing overhead adds ~3ms more
- Dead end at same resolution

### ONNX Runtime 416x640 aspect-ratio-matched (29.8ms) — WIN
- 16:9 video at 640×640 wastes 40% compute on padding
- 416×640 matches aspect ratio, only 56px padding
- Same X resolution (640), still passes all tests

### ONNX Runtime FP16 416x640 (27.6ms) — WIN
- FP16 model saves ~2ms over FP32 on same resolution
- Model size 3.5MB vs 12.8MB

### OpenVINO backend (22.6ms) — WIN  
- OpenVINO 5ms faster than ORT on AMD Ryzen
- Falls back to ORT if OpenVINO not installed

### OpenVINO uint8 preprocessing (21.4ms) — WIN
- Pass uint8 directly to OV's C++ preprocessing
- Avoids Python float conversion overhead

### YOLO11n-pose model (20.1ms) — WIN
- Newer architecture, same output format
- 12% faster inference, identical accuracy

### Performance breakdown (current best ~19.7ms)
- _infer (OpenVINO): 18.9ms (96%)
- Python tracking/head: 0.59ms (3%)
- _preprocess: 0.15ms (<1%)
- _postprocess: 0.09ms (<1%)

### Dead ends
- 384x640: false positives or off-by-one at lower resolution
- Dynamic int8 quantization (ORT): slower on Ryzen 3700X (no VNNI)
- Static INT8 (NNCF/OV): only 2% faster on this CPU
- cv2.dnn backend: 89ms, much slower
- IO binding: <0.2ms savings, not significant
- OpenVINO model caching: only helps startup, not per-frame
- OpenVINO internal resize: slower (processes full 1920x1080 frame)
- INT4 weight compression: no benefit without VNNI
- Different ONNX opset versions: <0.5ms differences
