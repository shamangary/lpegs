"""Recreate the selected DROID PNGs from original ext1/ext2 videos."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2


def load(name):
    with gzip.open(Path(__file__).with_name(name), "rt") as stream:
        return json.load(stream)


def decode(videos, output, episode=None):
    recordings = load("droid-recordings.json.gz")
    frames = load("droid-frame-sha256.json.gz")
    if episode is not None and episode not in recordings:
        raise ValueError(f"Unknown DROID episode: {episode}")
    groups = defaultdict(dict)
    for rel, digest in frames.items():
        path = Path(rel)
        uid = path.parent.name
        camera, index = path.stem.split("_")
        if episode is None or uid == episode:
            groups[uid, camera][int(index)] = (path, digest)
    for (uid, camera), wanted in groups.items():
        filename = camera + ".mp4"
        video = videos / uid / filename
        with video.open("rb") as stream:
            if (
                hashlib.file_digest(stream, "sha256").hexdigest()
                != recordings[uid][filename]["sha256"]
            ):
                raise ValueError(f"Original video checksum differs: {video}")
        cap = cv2.VideoCapture(str(video))
        try:
            for i in range(max(wanted) + 1):
                if not cap.grab():
                    raise ValueError(f"Missing frame {i} in {video}")
                if i not in wanted:
                    continue
                rel, expected = wanted[i]
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {rel}")
                ok, png = cv2.imencode(".png", frame)
                if not ok or hashlib.sha256(png).hexdigest() != expected:
                    raise ValueError(f"Output checksum differs: {rel}")
                target = output / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"Existing image differs: {target}")
                else:
                    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                        tmp.write(png)
                    Path(tmp.name).replace(target)
        finally:
            cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "videos", type=Path, help="Parent of UUID/ext1.mp4 and UUID/ext2.mp4"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", help="Decode one selected episode")
    args = parser.parse_args()
    decode(args.videos, args.output, args.episode)
