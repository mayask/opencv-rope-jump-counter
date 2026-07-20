# Algorithm Changelog

Document all algorithm changes, bugs, and findings with timestamps.

---

## 2026-07-20

### Tuned: Recover subtle and early jumps (garage clip 94 -> 102)
- **Test case**: `102-104-garage-jump.mp4` (~103 true jumps) - was detecting 94
- **Root cause analysis**: Peak detection was already finding ~106 head oscillations, but two things dropped real jumps:
  1. Many valid jumps had head amplitude just below the 6% floor (median ~7% of bbox height, with a long tail at 4-6%), so `min_amplitude=0.06` rejected them.
  2. The pose motion filter's 15-frame warmup swallowed the first ~0.5s of the clip, dropping the first 1-2 jumps before tracking engaged.
- **Fix**:
  - `jump.py`: lowered `min_amplitude` 0.06 -> 0.04.
  - `pose.py`: lowered motion-filter warmup 15 -> 8 frames.
- **Result**: 102 jumps (within 102-104). Verified the ~101 head-oscillation ceiling independently across 5 pose models (yolov8n/s, yolo11s, 416x640 & 640x640) and 7 tracking points - all agree, so the remaining margin comes from the warmup, not the amplitude filter.
- **Trade-offs / risk**: Both changes widen acceptance and can reintroduce false positives (the `min_amplitude` floor and the warmup were part of the static/false-positive guards - see 2025-12-27/28). The `has_seen_movement` (y_range>=0.02) and static (y_range<0.01) gates still apply. NOT yet validated against the `0-*false-positive*` fixtures (not available in this environment); revisit once those clips are added.

### Finding: Pose model is not pinned and dominates accuracy
- **Issue**: `*.onnx`/`*.pt` are gitignored, so the repo does not pin a model; accuracy depends on whichever file is present.
- **Data**: On the garage clip, a freshly-exported YOLO11n counted 46 (895/1201 poses, median amplitude 0.055) vs YOLOv8n's 94 (1167/1201 poses, median 0.071) with identical code.
- **Recommendation**: Pin the intended model (e.g. commit `yolov8n-pose-416x640.onnx` via Git LFS or a checksummed download step). Note `pose.py` prefers `yolo11n-pose-416x640.onnx` if present.

---

## 2026-01-04

### Added: Position-based person tracking
- **Issue**: When multiple people in frame, YOLO picks highest confidence which may not be the jumper
- **Fix**: Pose detector now tracks position continuity - prefers person closest to last tracked position
- **Location**: `pose.py` - added `_tracked_position` and proximity-based selection
- **Result**: Maintains tracking on jumper even when interferer has higher confidence

### Added: Person switch protection during active jumping
- **Issue**: When other people walk through the frame during jumping, YOLO switches to tracking them (higher confidence), causing rhythm reset and lost jump counts
- **Test case**: `100-117-jumps-other-people-interfering.mp4` - was detecting only 79 jumps
- **Fix**: Added `max_y_jump` check in `jump.py` - if Y position jumps more than 15% of bbox height between frames, ignore the detection (likely a different person)
- **Also added**: X position jump protection (30% of bbox width threshold)
- **Change**: Protection now active even after rhythm reset (not just when `rhythm_confirmed`)
- **Result**: Now detecting 110 jumps (up from 79)

### Improved: Debug overlay shows all detected people
- **Change**: Debug stream now draws all detected people, not just the selected one
- **Colors**: Green = tracked jumper, Gray = other people, Orange = ignored (person switch), Red = rejected
- **Location**: `app.py` - updated `generate_debug_frames()`

### Improved: Test cache script now incremental
- **Change**: `make test-cache` only caches new videos, skips existing cache files
- **Benefit**: Much faster when adding new test videos
- **Flag**: Use `--force` to regenerate all caches

---

## 2025-12-28

### Fixed: False positives from walking toward camera
- **Issue**: `0-false-positive-02.mp4` detected 6 jumps when person was just walking
- **Root Cause**: Y drift reached 24%, threshold was 35% - walking created rhythmic oscillation
- **Fix**: Tightened `max_y_drift` from 0.35 to 0.20 in `jump.py`

### Added: Pose caching for fast tests
- **Change**: Tests now cache pose detections to JSON files
- **Benefit**: Test runs reduced from minutes to seconds
- **Commands**: `make test` (uses cache), `make test-cache` (regenerates)

---

## 2025-12-27

### Fixed: 12 false positive jumps when no one present
- **Issue**: Camera running all day, detected 12 jumps with no one jumping
- **Incidents**:
  - 11:36:27-11:36:38: 8 jumps (head moving across frame)
  - 11:44:06-11:44:12: 4 jumps (extremely low confidence 0.04-0.05)
- **Root Cause**: Head keypoint confidence not being filtered
- **Fix**: Added `min_head_confidence = 0.3` in `pose.py:167-171`

### Tuned: Parameters for 34-35 jumps test video
- **Issue**: Only detecting 16-28 jumps instead of 35
- **Changes**:
  - `x_history`: 30 → 15 frames (1s window was too long, natural drift rejected)
  - `max_x_drift`: 8% → 25% (allow natural horizontal movement)
  - `max_y_drift`: 20% → 35% (allow variable speed jumping) *Note: reverted to 20% on 2025-12-28*
  - `rhythm_tolerance`: 50% → 60% (allow more interval variation)
  - Rhythm interval max: 0.7s → 0.9s (allow slower jumping)

---

## 2025-12-26

### Added: Motion filter for static object rejection
- **Issue**: Static objects (furniture, posters) detected as humans
- **Fix**: Track position history, require 2% Y movement before accepting
- **Location**: `pose.py:169-191`

### Added: Distance-independent detection
- **Change**: Normalize all measurements by person's bounding box
- **Implementation**:
  - Amplitude: normalized by `bbox_height`
  - X drift: normalized by `bbox_width`
  - Y drift: normalized by `bbox_height`
- **Benefit**: Works whether person is close or far from camera

---

## Initial Implementation

### Chose YOLOv8-pose over MediaPipe
- **Reason**: Much better at distinguishing real humans from objects
- **Model**: `yolov8n-pose.pt` (nano, optimized for speed)

### Head center tracking
- **Decision**: Track weighted average of head keypoints (nose, eyes, ears)
- **Reason**: More robust than single point when keypoints are occluded
- **Location**: `pose.py:161-163`

### Rhythm validation
- **Decision**: Require 4 consistent oscillations before counting
- **Parameters**:
  - `confirmation_jumps = 4`
  - `rhythm_tolerance = 0.6` (60% interval deviation allowed)
  - Interval range: 0.15s - 0.9s
- **Reason**: Filter random movements, only count intentional jumping

---

## Current Thresholds Reference

| Parameter | Value | File | Purpose |
|-----------|-------|------|---------|
| `min_head_confidence` | 0.3 | pose.py | Reject noisy detections |
| `min_amplitude` | 0.04 | jump.py | Min 4% of bbox height |
| `max_amplitude` | 0.25 | jump.py | Max 25% of bbox height |
| `max_x_drift` | 0.25 | jump.py | Max 25% of bbox width |
| `max_y_drift` | 0.20 | jump.py | Max 20% of bbox height |
| `max_y_jump` | 0.15 | jump.py | Max 15% Y change per frame (person switch protection) |
| tracking distance | 0.20 | pose.py | Max 20% distance to stay with tracked person |
| motion-filter warmup | 8 | pose.py | Frames of history before accepting detections |
| `confirmation_jumps` | 4 | jump.py | Oscillations before counting |
| `rhythm_tolerance` | 0.6 | jump.py | 60% interval deviation |
| `min_jump_gap` | 0.15 | jump.py | Min 0.15s between jumps |
| `max_jump_interval` | 1.5 | jump.py | Max 1.5s between jumps |
