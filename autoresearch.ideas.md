# Autoresearch Ideas

## Promising Optimizations (Remaining)
- **Frame skipping**: Process every Nth frame in live mode, interpolate positions. Won't help per-frame latency but reduces CPU load
- **VNNI/AVX-512 CPU**: INT8 quantization would give ~2x speedup on supported CPUs (Intel 10th gen+)
- **Custom lighter model**: Train a specialized head-tracking model with only 5 keypoints instead of 17
- **Model distillation**: Distill YOLO11n-pose into an even smaller custom architecture
- **Batch inference**: Process 2+ frames in one model call when running from video file
- **ARM/NEON optimization**: For Raspberry Pi deployment, XNNPACK provider would help

## Dead Ends
- Dynamic int8 quantization (ORT): 57ms vs 30ms FP32 — slower on Ryzen 3700X (no VNNI)
- Static INT8 quantization (NNCF/OpenVINO): 18.5ms vs 18.9ms FP32 — only 2% faster, no VNNI
- cv2.dnn backend: 89ms — much slower than ONNX Runtime
- ONNX 640x640: Can't beat PyTorch at same resolution (46-48ms vs 40.8ms)
- Preprocessing optimization (transpose-first vs float-first): <0.5ms difference, below noise floor
- 384×640 (both YOLO11 and YOLOv8): too low resolution, causes false positives or off-by-one
- OpenVINO internal resize: 23ms vs 20ms — slower due to processing full 1920×1080 frame
- Async inference: adds overhead for single-frame latency measurement
