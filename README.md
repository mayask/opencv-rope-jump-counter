# Rope Skipping Counter

Counts rope skipping jumps from an RTSP camera feed using YOLOv8 pose detection. Sends webhook notifications to Home Assistant on milestones.

![Demo](demo.gif)

## Features

- Real-time jump detection using head position tracking
- Rhythm validation to filter out walking/standing movements
- Distance-independent detection (works close or far from camera)
- Webhook notifications for milestone achievements
- Debug video stream with pose overlay

## Setup

### 1. Configure environment

Copy `.env.example` to `.env` and set:

```bash
# RTSP stream URL from your camera
RTSP_URL=rtsp://user:pass@camera-ip:554/stream

# Home Assistant webhook URL for notifications
WEBHOOK_URL=http://homeassistant.local:8123/api/webhook/your-webhook-id

# Announce every N jumps (default: 100)
MILESTONE_INTERVAL=100

# Timezone for daily reset
TZ=Europe/Amsterdam
```

### 2. Run with Docker Compose

```bash
# Production (real camera)
docker compose up -d rope-counter

# Test mode (loops a video file)
# Place your test video as camera-stream.mp4
docker compose --profile test up -d
```

Pre-built image available on Docker Hub: [raregoat8804/opencv-rope-jump-counter](https://hub.docker.com/r/raregoat8804/opencv-rope-jump-counter)

The Docker build exports the pose model itself (multi-stage build), so no model file needs to be present on the host.

### 2b. Or run natively (venv)

The pose model is **not** committed to git (large binary). A from-scratch native
setup is a single command — it creates the venv, installs deps, and generates the
exact known-good model (`yolov8n-pose-416x640.onnx`):

```bash
make setup          # venv + deps + pose model (see requirements-export.txt for pinned toolchain)
# then run the app (RTSP_URL from your .env or inline):
CUDA_VISIBLE_DEVICES="" PYTHONPATH=$PWD RTSP_URL="rtsp://localhost:8554/live" venv/bin/python -m src.main
```

Regenerate just the model at any time with `make model`. The exporter pins the
Ultralytics version and asserts the source checkpoint's sha256, so the model
version can't silently drift.

### 3. View debug page

Open `http://localhost:8080/debug` in a browser to see the live video stream with pose overlay, jump counters, and reset button.

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check |
| `GET /status` | Full system status |
| `GET /count` | Current jump counts |
| `GET /reset` | Reset all counters |
| `GET /snapshot` | Capture current frame |
| `GET /debug` | Debug page with video stream, stats, and controls |
| `GET /debug/stream` | Raw MJPEG stream with pose overlay |
| `POST /session/start` | Manually start session |
| `POST /session/stop` | Manually stop session |

## Webhook Payload

```json
{
  "event": "milestone",
  "count": 100,
  "milestone": 100,
  "session_jumps": 100,
  "daily_total": 250
}
```

## Detection Algorithm

1. YOLOv8-pose detects human and extracts keypoints
2. Head position tracked using weighted average of visible keypoints (nose, eyes, ears)
3. Jump amplitude normalized to person's bounding box height (distance-independent)
4. Rhythm validation ensures consistent oscillation pattern before counting
5. Horizontal stability check filters out walking/running
