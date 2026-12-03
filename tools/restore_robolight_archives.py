"""Restore LPEGS RoboLight frames from the original authorized split archives."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile

RELEASES = {
    "train": ("source-training-135adc2f52be", "3b846880cdb7563ea52dc858a2146051cde53957d23b20812c92d855ceed68e8"),
    "validation": ("source-analysis-9a74ff9bddbc", "1e9ce13951c30e14ae1269b4b7860747cd217a82f80884fe21cd350c9b488795"),
}


def restore(split, bundle, manifest, destination, verify_only):
    release_id, digest = RELEASES[split]
    raw = (bundle / "release.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Expected release manifest for {release_id}")
    release = json.loads(raw)
    with gzip.open(manifest, "rt") as stream:
        wanted = {p for row in map(json.loads, stream) if row["dataset"] == "robolight" for p in row["pair"]}
    if len(wanted) != {"train": 55612, "validation": 10758}[split]:
        raise ValueError("Unexpected split manifest")
    archives = sorted(k for k in release["shards"] if k.startswith("robolight-")) if split == "train" else ["data-images.tar"]
    found = set()
    for name in archives:
        with tarfile.open(bundle / name, "r:") as archive:
            for member in archive:
                if member.name not in wanted:
                    continue
                path = Path(member.name)
                if member.name in found or path.is_absolute() or ".." in path.parts or not member.isfile():
                    raise ValueError(f"Invalid frame entry: {path}")
                content = archive.extractfile(member).read()
                if hashlib.sha256(content).hexdigest() != release["files"][member.name]:
                    raise ValueError(f"Frame checksum differs: {path}")
                if not verify_only:
                    output = destination / path
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if output.exists():
                        if hashlib.sha256(output.read_bytes()).hexdigest() != release["files"][member.name]:
                            raise ValueError(f"Existing output differs: {output}")
                    else:
                        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
                            tmp.write(content)
                        os.replace(tmp.name, output)
                found.add(member.name)
        print(f"Checked {name}: {len(found)}/{len(wanted)} frames", flush=True)
    if found != wanted:
        raise ValueError(f"Missing {len(wanted - found)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=RELEASES)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    restore(args.split, args.bundle, args.manifest, args.destination, args.verify_only)
