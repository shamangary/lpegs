"""Decode all selected native RH20T images by matching original RGB timestamps."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
from timestamps import exact_indices, load_timestamps


def camera_dir(root, cfg, episode, camera):
    for name in (cfg, "RH20T_" + cfg):
        directory = root / name / episode / camera
        if directory.is_dir():
            return directory
    raise FileNotFoundError(root / cfg / episode / camera)


def decode(reference, native, output):
    with gzip.open(Path(__file__).with_name("rh20t-groups.json.gz"), "rt") as stream:
        groups = json.load(stream)
    with gzip.open(
        Path(__file__).with_name("rh20t-frame-sha256.json.gz"), "rt"
    ) as stream:
        hashes = json.load(stream)
    cameras = defaultdict(set)
    for group in groups:
        for name in group["candidates"] + [q["query"] for q in group["queries"]]:
            path = Path(name)
            cameras[path.parent].add(int(path.stem))
    for directory, labels in cameras.items():
        cfg, episode, camera = directory.parts[1:]
        ref = camera_dir(reference, cfg, episode, camera)
        src = camera_dir(native, cfg, episode, camera)
        times = load_timestamps(ref / "timestamps.npy", allow_pickled=True)
        native_times = load_timestamps(src / "timestamps.npy", allow_pickled=True)
        remap = exact_indices(native_times, [int(times[i]) for i in labels])
        wanted = {remap[int(times[i])]: i for i in labels}
        target = output / directory
        target.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(src / "color.mp4"))
        try:
            if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(
                native_times
            ):
                raise ValueError(f"Native video/timestamp count mismatch in {src}")
            for i in range(max(wanted) + 1):
                if not cap.grab():
                    raise ValueError(f"Missing frame {i} in {src}")
                if i in wanted:
                    ok, img = cap.retrieve()
                    if not ok or img.shape[0] < 360 or img.shape[1] < 640:
                        raise ValueError(f"Expected native RGB at frame {i} in {src}")
                    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                    path = target / f"{wanted[i]:06d}.jpg"
                    ok, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise ValueError(f"Could not encode {path}")
                    content = jpeg.tobytes()
                    if (
                        hashlib.sha256(content).hexdigest()
                        != hashes[str(path.relative_to(output))]
                    ):
                        raise ValueError(
                            f"Native output differs from the published JPEG: {path}"
                        )
                    if path.exists() and path.read_bytes() != content:
                        raise ValueError(f"Existing image differs: {path}")
                    if not path.exists():
                        with NamedTemporaryFile(dir=target, delete=False) as tmp:
                            tmp.write(content)
                        Path(tmp.name).replace(path)
        finally:
            cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="Original selection-resolution timestamp tree"
    )
    parser.add_argument(
        "native", type=Path, help="Authorized native RGB video and timestamp tree"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    decode(args.reference, args.native, args.output)
