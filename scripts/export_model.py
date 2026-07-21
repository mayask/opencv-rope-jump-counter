#!/usr/bin/env python3
"""Reproduce the exact known-good pose model.

Exports ``yolov8n-pose-416x640.onnx`` (the model ``PoseDetector`` looks for) from
the pinned Ultralytics ``yolov8n-pose.pt`` weights at the 416x640 input size the
app expects for 16:9 video.

The source checkpoint's sha256 is asserted so a silently-different upstream
checkpoint can't sneak in and change accuracy (this is what bit us before: the
model is gitignored, so the repo did not pin a version). Run via ``make model``.

Usage:
    python scripts/export_model.py            # export if missing
    python scripts/export_model.py --force     # always re-export
    python scripts/export_model.py --skip-checksum
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Last verified-working setup (see requirements-export.txt for the toolchain).
PT_NAME = "yolov8n-pose.pt"
TARGET_NAME = "yolov8n-pose-416x640.onnx"
IMGSZ = [416, 640]
# sha256 of the Ultralytics yolov8n-pose.pt release checkpoint (source of truth).
EXPECTED_PT_SHA256 = "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212"
# Reference sha256 of one ONNX export. ONNX serialization is NOT byte-reproducible
# (re-exporting the same weights yields different bytes), so this is only logged,
# never asserted. The .pt checksum above is the real pin on model behaviour.
KNOWN_ONNX_SHA256 = "ddd08a7f63fc7a675c7be1f56d6bba9d015844a5c24a264fe9fc9f7ead5dc906"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-export even if the ONNX already exists")
    parser.add_argument("--skip-checksum", action="store_true", help="do not verify the source checkpoint sha256")
    args = parser.parse_args()

    target = ROOT / TARGET_NAME
    if target.exists() and not args.force:
        print(f"[export_model] {TARGET_NAME} already present ({sha256(target)[:12]}...). Use --force to re-export.")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "[export_model] ultralytics is not installed. Install the export toolchain first:\n"
            "    uv pip install --python venv/bin/python -r requirements-export.txt",
            file=sys.stderr,
        )
        return 1

    pt_path = ROOT / PT_NAME
    # Ultralytics auto-downloads the checkpoint on first use if it is missing.
    model = YOLO(str(pt_path))

    if pt_path.exists():
        actual = sha256(pt_path)
        if actual != EXPECTED_PT_SHA256:
            msg = (
                f"[export_model] source checkpoint sha256 mismatch for {PT_NAME}:\n"
                f"    expected {EXPECTED_PT_SHA256}\n"
                f"    actual   {actual}\n"
                "The upstream weights differ from the last verified setup."
            )
            if args.skip_checksum:
                print(msg + " (continuing due to --skip-checksum)", file=sys.stderr)
            else:
                print(msg + " Re-run with --skip-checksum to override.", file=sys.stderr)
                return 1
        else:
            print(f"[export_model] verified {PT_NAME} sha256 OK")

    print(f"[export_model] exporting {PT_NAME} -> ONNX at imgsz={IMGSZ} ...")
    model.export(format="onnx", imgsz=IMGSZ, simplify=True)

    produced = ROOT / "yolov8n-pose.onnx"
    if not produced.exists():
        print(f"[export_model] expected export output {produced} not found", file=sys.stderr)
        return 1
    shutil.move(str(produced), str(target))

    onnx_sha = sha256(target)
    match = "matches reference export" if onnx_sha == KNOWN_ONNX_SHA256 else "differs (ONNX bytes are not reproducible; source .pt is pinned - OK)"
    print(f"[export_model] wrote {TARGET_NAME}")
    print(f"[export_model]   sha256={onnx_sha} ({match})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
