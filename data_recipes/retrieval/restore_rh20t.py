"""Reconstruct selected RH20T JPEGs from your locally authorized native RGB videos."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "videos", type=Path, help="Root of the extracted RH20T configuration folders"
)
parser.add_argument("destination", type=Path, help="RH20T dataset root")
args = parser.parse_args()
frames = json.loads(Path(__file__).with_name("rh20t-external-frames.json").read_text())
groups = defaultdict(dict)
for rel, record in frames.items():
    groups[Path(rel).parent][record["source_frame_index"]] = (rel, record)
for directory, records in groups.items():
    cfg, episode, camera = directory.parts[1:]
    candidates = [
        args.videos / config / episode / camera / "color.mp4"
        for config in (cfg, "RH20T_" + cfg)
    ]
    video = next((p for p in candidates if p.is_file()), None)
    if video is None:
        raise FileNotFoundError(candidates)
    if (
        hashlib.sha256(video.read_bytes()).hexdigest()
        != next(iter(records.values()))[1]["video_sha256"]
    ):
        raise ValueError(f"Original video checksum differs: {video}")
    capture = cv2.VideoCapture(str(video))
    try:
        for i in range(max(records) + 1):
            if not capture.grab():
                raise ValueError(f"Cannot decode {video} frame {i}")
            if i not in records:
                continue
            rel, record = records[i]
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(rel)
            if image.shape[:2] != (360, 640):
                image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok or hashlib.sha256(jpeg).hexdigest() != record["sha256"]:
                raise ValueError(
                    f"Output checksum differs for {rel}. Use opencv-python-headless==4.11.0.86."
                )
            out = args.destination / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(jpeg.tobytes())
    finally:
        capture.release()
print(f"Restored and verified {len(frames)} frames.")
