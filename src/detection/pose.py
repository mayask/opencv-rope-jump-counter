import logging
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try OpenVINO first (fastest), fall back to ONNX Runtime
_BACKEND = None
try:
    import openvino as ov
    _BACKEND = "openvino"
except ImportError:
    try:
        import onnxruntime as ort
        _BACKEND = "onnxruntime"
    except ImportError:
        pass


@dataclass
class BodyPosition:
    """Represents tracked body position for jump detection."""

    x: float  # Normalized X position (0=left, 1=right)
    y: float  # Normalized Y position (0=top, 1=bottom)
    confidence: float
    landmark_name: str
    bbox_height: float = 0.0  # Bounding box height as fraction of frame (for amplitude normalization)
    bbox_width: float = 0.0  # Bounding box width as fraction of frame (for drift normalization)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """Non-maximum suppression. boxes: (N, 4) as x1,y1,x2,y2. scores: (N,)."""
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


class PoseDetector:
    """YOLOv8-pose detector using OpenVINO or ONNX Runtime for CPU inference.

    Eliminates PyTorch/CUDA dependency while maintaining full accuracy.
    Uses 416x640 input optimized for 16:9 video aspect ratio.
    """

    # YOLO pose keypoint indices
    NOSE = 0
    LEFT_EYE = 1
    RIGHT_EYE = 2
    LEFT_EAR = 3
    RIGHT_EAR = 4
    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10
    LEFT_HIP = 11
    RIGHT_HIP = 12
    LEFT_KNEE = 13
    RIGHT_KNEE = 14
    LEFT_ANKLE = 15
    RIGHT_ANKLE = 16

    def __init__(
        self,
        model_complexity: int = 1,  # Ignored, kept for API compatibility
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,  # Ignored, kept for API compatibility
        track_point: str = "nose",
    ):
        model_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        # Find best available ONNX model
        onnx_path = None
        for candidate in [
            "yolo11n-pose-416x640.onnx",
            "yolov8n-pose-416x640-fp16.onnx",
            "yolov8n-pose-416x640.onnx",
            "yolov8n-pose-640.onnx",
            "yolov8n-pose.onnx",
        ]:
            p = os.path.join(model_dir, candidate)
            if os.path.exists(p):
                onnx_path = p
                break

        if onnx_path is None:
            pt_path = os.path.join(model_dir, "yolov8n-pose.pt")
            if os.path.exists(pt_path):
                logger.info(f"ONNX model not found, exporting from {pt_path}...")
                from ultralytics import YOLO
                model = YOLO(pt_path)
                model.export(format='onnx', imgsz=[416, 640], simplify=True, half=True)
                onnx_path = os.path.join(model_dir, "yolov8n-pose.onnx")
            else:
                raise FileNotFoundError("No ONNX or PT model found")

        # Load with best available backend
        self._backend = _BACKEND
        self._ov_uses_u8 = False
        if self._backend == "openvino":
            # OpenVINO works best with FP32 ONNX
            # If FP16 model selected, try FP32 fallback for OV
            ov_path = onnx_path
            if "fp16" in os.path.basename(onnx_path):
                fp32_path = onnx_path.replace("-fp16", "")
                if os.path.exists(fp32_path):
                    ov_path = fp32_path
            try:
                core = ov.Core()
                logger.info(f"Loading model with OpenVINO: {ov_path}")
                # Use OV preprocessing for uint8 input (faster, avoids Python float conversion)
                from openvino.preprocess import PrePostProcessor
                ov_model = core.read_model(ov_path)
                # Read input shape BEFORE PPP modifies the model
                orig_shape = ov_model.input(0).shape  # [N, C, H, W]
                self.input_h = int(orig_shape[2])
                self.input_w = int(orig_shape[3])
                # Set up preprocessing: accept NHWC uint8, convert to NCHW float32 internally
                ppp = PrePostProcessor(ov_model)
                ppp.input().tensor() \
                    .set_element_type(ov.Type.u8) \
                    .set_layout(ov.Layout('NHWC')) \
                    .set_spatial_static_shape(self.input_h, self.input_w)
                ppp.input().model().set_layout(ov.Layout('NCHW'))
                ppp.input().preprocess() \
                    .convert_element_type(ov.Type.f32) \
                    .scale(255.0)
                self._ov_model = core.compile_model(ppp.build(), 'CPU')
                self._ov_input = self._ov_model.input(0)
                self._ov_output = self._ov_model.output(0)
                self._ov_uses_u8 = True
            except Exception as e:
                logger.warning(f"OpenVINO failed: {e}, falling back to ONNX Runtime")
                self._backend = "onnxruntime"
                self._init_ort(onnx_path)
        else:
            self._init_ort(onnx_path)

        if self._backend is None:
            raise ImportError("No inference backend available. Install openvino or onnxruntime.")

        self.min_confidence = min_detection_confidence
        self.min_head_confidence = 0.3
        self.track_point = track_point

        # Pre-compute letterbox parameters
        self._lb_scale = None
        self._lb_pad_w = 0
        self._lb_pad_h = 0
        self._lb_new_w = 0
        self._lb_new_h = 0

        # For debug visualization
        self.last_results = None
        self.last_rejection_reason = None
        self.last_keypoints = None
        self.last_bbox = None
        self.all_keypoints = []
        self.all_bboxes = []
        self.last_best_idx = 0

        # Person tracking
        self._tracked_position: Optional[tuple[float, float]] = None
        self._tracking_active = False

        # Motion tracking
        self._position_history: list[tuple[float, float]] = []
        self._has_seen_movement = False
        self._log_counter = 0

        logger.info(
            f"Initialized PoseDetector: backend={self._backend}, "
            f"input={self.input_h}x{self.input_w}, min_conf={min_detection_confidence}"
        )

    def _init_ort(self, onnx_path: str) -> None:
        """Initialize ONNX Runtime session."""
        import onnxruntime as ort
        logger.info(f"Loading model with ONNX Runtime: {onnx_path}")
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 12
        sess_opts.inter_op_num_threads = 1
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._ort_session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=['CPUExecutionProvider']
        )
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        shape = self._ort_session.get_inputs()[0].shape
        self.input_h, self.input_w = shape[2], shape[3]
        self._backend = "onnxruntime"

    def _compute_letterbox_params(self, h: int, w: int) -> None:
        """Pre-compute letterbox parameters for given input dimensions."""
        self._lb_scale = min(self.input_w / w, self.input_h / h)
        self._lb_new_w = int(w * self._lb_scale)
        self._lb_new_h = int(h * self._lb_scale)
        self._lb_pad_w = (self.input_w - self._lb_new_w) // 2
        self._lb_pad_h = (self.input_h - self._lb_new_h) // 2
        self._lb_padded = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Letterbox frame for inference. Returns NCHW float32 or NHWC uint8 depending on backend."""
        h, w = frame.shape[:2]
        if self._lb_scale is None:
            self._compute_letterbox_params(h, w)

        roi = self._lb_padded[self._lb_pad_h:self._lb_pad_h + self._lb_new_h,
                               self._lb_pad_w:self._lb_pad_w + self._lb_new_w]
        cv2.resize(frame, (self._lb_new_w, self._lb_new_h), dst=roi)

        if self._backend == "openvino" and self._ov_uses_u8:
            # OpenVINO with preprocessing: pass uint8 NHWC directly
            return self._lb_padded[np.newaxis]  # (1, H, W, 3) uint8
        else:
            # Standard: convert to float32 NCHW
            blob = self._lb_padded.astype(np.float32) * (1.0 / 255.0)
            return np.ascontiguousarray(blob.transpose(2, 0, 1)[np.newaxis])

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        """Run inference using available backend."""
        if self._backend == "openvino":
            result = self._ov_model(blob)
            return result[self._ov_output]
        else:
            return self._ort_session.run(None, {self._ort_input_name: blob})[0]

    def _postprocess(self, output: np.ndarray,
                     orig_w: int, orig_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Parse model output into boxes, confidences, and keypoints."""
        raw = output[0].T  # (num_anchors, 56)

        confs = raw[:, 4]
        mask = confs > self.min_confidence
        raw = raw[mask]
        confs = confs[mask]

        if len(raw) == 0:
            return np.empty((0, 4)), np.empty(0), np.empty((0, 17, 3))

        cx, cy, bw, bh = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        half_w, half_h = bw * 0.5, bh * 0.5
        boxes = np.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], axis=1)

        keep = _nms(boxes, confs, iou_threshold=0.45)
        boxes = boxes[keep]
        confs = confs[keep]
        raw = raw[keep]

        kpts_raw = raw[:, 5:].reshape(-1, 17, 3)

        inv_scale = 1.0 / self._lb_scale
        pad_w, pad_h = self._lb_pad_w, self._lb_pad_h
        boxes[:, 0] = (boxes[:, 0] - pad_w) * inv_scale
        boxes[:, 1] = (boxes[:, 1] - pad_h) * inv_scale
        boxes[:, 2] = (boxes[:, 2] - pad_w) * inv_scale
        boxes[:, 3] = (boxes[:, 3] - pad_h) * inv_scale

        kpts_raw[:, :, 0] = (kpts_raw[:, :, 0] - pad_w) * inv_scale
        kpts_raw[:, :, 1] = (kpts_raw[:, :, 1] - pad_h) * inv_scale

        np.clip(boxes[:, 0], 0, orig_w, out=boxes[:, 0])
        np.clip(boxes[:, 1], 0, orig_h, out=boxes[:, 1])
        np.clip(boxes[:, 2], 0, orig_w, out=boxes[:, 2])
        np.clip(boxes[:, 3], 0, orig_h, out=boxes[:, 3])

        return boxes, confs, kpts_raw

    def process_frame(self, frame: np.ndarray) -> Optional[BodyPosition]:
        """Process a frame and extract body position."""
        orig_h, orig_w = frame.shape[:2]

        blob = self._preprocess(frame)
        output = self._infer(blob)
        boxes_xyxy, confs, all_kpts = self._postprocess(output, orig_w, orig_h)

        # Reset debug state
        self.last_results = None
        self.last_rejection_reason = None
        self.last_keypoints = None
        self.last_bbox = None
        self.all_keypoints = []
        self.all_bboxes = []
        self._log_counter += 1

        num_detections = len(confs)
        if num_detections == 0:
            self.last_rejection_reason = "No person detected"
            return None

        head_positions = []
        for i in range(num_detections):
            kpts_i = all_kpts[i, :, :2]
            self.all_keypoints.append(kpts_i)
            self.all_bboxes.append(boxes_xyxy[i])

            head_x, head_y, head_conf = self._get_head_position(kpts_i, orig_w, orig_h)
            if head_x is not None:
                head_positions.append((i, head_x, head_y, head_conf, float(confs[i])))

        if not head_positions:
            self.last_rejection_reason = "No valid head positions"
            return None

        # Choose which person to track
        if self._tracking_active and self._tracked_position is not None:
            tracked_x, tracked_y = self._tracked_position
            best_idx = None
            best_dist = float('inf')

            for idx, hx, hy, hconf, pconf in head_positions:
                dist = ((hx - tracked_x) ** 2 + (hy - tracked_y) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                    person_conf = pconf

            if best_dist > 0.2:
                best_idx = max(head_positions, key=lambda x: x[4])[0]
                person_conf = max(head_positions, key=lambda x: x[4])[4]
        else:
            best_idx = max(head_positions, key=lambda x: x[4])[0]
            person_conf = max(head_positions, key=lambda x: x[4])[4]

        kpts = all_kpts[best_idx, :, :2]
        kpts_conf = all_kpts[best_idx, :, 2]

        self.last_keypoints = kpts
        self.last_best_idx = best_idx

        bbox = boxes_xyxy[best_idx]
        self.last_bbox = bbox
        bbox_height_norm = (bbox[3] - bbox[1]) / orig_h
        bbox_width_norm = (bbox[2] - bbox[0]) / orig_w

        # Head center from visible keypoints
        head_keypoint_indices = [self.NOSE, self.LEFT_EYE, self.RIGHT_EYE, self.LEFT_EAR, self.RIGHT_EAR]
        visible_points = []
        total_conf = 0.0

        for idx in head_keypoint_indices:
            x, y = kpts[idx]
            if x > 0 and y > 0:
                conf = float(kpts_conf[idx])
                visible_points.append((x, y, conf))
                total_conf += conf

        if not visible_points:
            self.last_rejection_reason = "No head keypoints visible"
            return None

        head_x = sum(p[0] * p[2] for p in visible_points) / total_conf
        head_y = sum(p[1] * p[2] for p in visible_points) / total_conf
        avg_conf = total_conf / len(visible_points)

        if avg_conf < self.min_head_confidence:
            self.last_rejection_reason = f"Low head confidence ({avg_conf:.2f} < {self.min_head_confidence})"
            if self._log_counter % 30 == 0:
                logger.debug(f"Rejected - low head confidence: {avg_conf:.2f}")
            return None

        norm_x = head_x / orig_w
        norm_y = head_y / orig_h

        # Motion filter
        self._position_history.append((norm_x, norm_y))
        if len(self._position_history) > 30:
            self._position_history.pop(0)

        if len(self._position_history) < 15:
            self.last_rejection_reason = f"Warming up ({len(self._position_history)}/15)"
            return None

        y_vals = [p[1] for p in self._position_history]
        y_range = max(y_vals) - min(y_vals)

        if y_range >= 0.02:
            self._has_seen_movement = True

        if not self._has_seen_movement:
            self.last_rejection_reason = f"No movement yet (y_range={y_range:.3f})"
            if self._log_counter % 30 == 0:
                logger.debug(f"Rejected - no movement: y_range={y_range:.3f}")
            return None

        if y_range < 0.01:
            self.last_rejection_reason = f"Static (y_range={y_range:.3f})"
            return None

        if self._log_counter % 30 == 0:
            logger.debug(f"Detected: head=({norm_x:.2f}, {norm_y:.2f}), conf={avg_conf:.2f}, person_conf={person_conf:.2f}")

        self._tracked_position = (norm_x, norm_y)
        self._tracking_active = True

        return BodyPosition(
            x=norm_x,
            y=norm_y,
            confidence=avg_conf,
            landmark_name="head_center",
            bbox_height=bbox_height_norm,
            bbox_width=bbox_width_norm,
        )

    def _get_head_position(self, kpts: np.ndarray, orig_w: int, orig_h: int) -> tuple[Optional[float], Optional[float], float]:
        """Get normalized head position from keypoints."""
        head_keypoint_indices = [self.NOSE, self.LEFT_EYE, self.RIGHT_EYE, self.LEFT_EAR, self.RIGHT_EAR]
        visible_points = []
        total_conf = 0.0

        for idx in head_keypoint_indices:
            x, y = kpts[idx]
            if x > 0 and y > 0:
                visible_points.append((x, y, 0.5))
                total_conf += 0.5

        if not visible_points:
            return None, None, 0.0

        head_x = sum(p[0] * p[2] for p in visible_points) / total_conf
        head_y = sum(p[1] * p[2] for p in visible_points) / total_conf
        avg_conf = total_conf / len(visible_points)

        return head_x / orig_w, head_y / orig_h, avg_conf

    def close(self) -> None:
        """Release resources."""
        pass
