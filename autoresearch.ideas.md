# Autoresearch Ideas

## Promising Optimizations (Not Yet Tried)
- **ONNX IO Binding**: Use ORT's IOBinding API to avoid memory copies between Python and ORT
- **Pre-allocated blob buffer**: Reuse the same numpy array for input blob across frames
- **Vectorized NMS**: Use numpy vectorized ops more aggressively in NMS
- **Skip non-person frames**: After seeing no person for N frames, skip every 2nd frame
- **Static quantization with calibration**: Use real frames as calibration data for int8 quant (need VNNI CPU for benefit)
- **ONNX Runtime mobile/web**: Try onnxruntime-mobile for even smaller deployment
- **Batch preprocessing**: If processing video, batch multiple frames
- **Reduce confidence threshold carefully**: Lower min_confidence slightly to catch more borderline detections
- **384x640 FP16**: 2ms faster but caused 10→11 detection on one video with FP32. FP16 might differ.

## Dead Ends
- Dynamic int8 quantization: 57ms vs 30ms FP32 — slower on Ryzen 3700X (no VNNI)
- cv2.dnn backend: 89ms — much slower than ONNX Runtime
- ONNX 640x640: Can't beat PyTorch at same resolution (46-48ms vs 40.8ms)
- Preprocessing optimization (transpose-first vs float-first): <0.5ms difference, below noise floor
