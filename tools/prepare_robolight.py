"""Prepare the RoboLight portion of one LPEGS source split."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

KTH = "https://cloudgripper.eecs.kth.se:8443/dataset/robolight/"
DIRECT = "data/robolight_sync_audit/"
CACHE = "data/robolight_v2_cache/"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_frame(path, digest, args):
    target = args.output / path
    if target.exists():
        if checksum(target) != digest:
            raise ValueError(f"Existing file differs from split checksum: {target}")
        return True
    if path.startswith(CACHE):
        if args.cache_root is None:
            return False
        source = (args.cache_root / path).open("rb")
    else:
        upstream = path[len(DIRECT):]
        if args.upstream_root:
            source = (args.upstream_root / upstream).open("rb")
        else:
            source = urlopen(KTH + quote(upstream), timeout=60)
    with source:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            staged = Path(tmp.name)
            try:
                shutil.copyfileobj(source, tmp)
                tmp.flush()
                if checksum(staged) != digest:
                    raise ValueError(f"Source differs from split checksum: {path}")
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("--metadata", required=True, type=Path, help="HF dataset download root")
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    parser.add_argument("--upstream-root", type=Path, help="Local copy of the KTH robolight directory")
    parser.add_argument("--cache-root", type=Path, help="Local LPEGS image root containing data/robolight_v2_cache")
    parser.add_argument("--inventory", action="store_true", help="Count requirements without copying frames")
    args = parser.parse_args()
    with gzip.open(args.metadata / f"data/source-{args.split}.jsonl.gz", "rt") as stream:
        rows = [r for r in map(json.loads, stream) if r["dataset"] == "robolight"]
    with gzip.open(args.metadata / "source-images/image-sha256.json.gz", "rt") as stream:
        hashes = json.load(stream)["robolight"]
    paths = sorted({p for r in rows for p in r["pair"]})
    for p in paths:
        if p not in hashes or ".." in Path(p).parts or not p.startswith((DIRECT, CACHE)):
            raise ValueError(f"Unknown frame path: {p}")
    print(f"{args.split}: {len(rows)} pairs, {len(paths)} unique frames")
    print(dict(Counter("KTH" if p.startswith(DIRECT) else "processed cache" for p in paths)))
    if args.inventory:
        return 0
    ready = {p for p in paths if prepare_frame(p, hashes[p], args)}
    complete = [r for r in rows if all(p in ready for p in r["pair"])]
    args.output.mkdir(parents=True, exist_ok=True)
    name = f"robolight-{args.split}.verified.jsonl"
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output, delete=False) as tmp:
        for row in complete:
            tmp.write(json.dumps(row) + "\n")
    Path(tmp.name).replace(args.output / name)
    print(f"Verified {len(ready)}/{len(paths)} frames, wrote {len(complete)}/{len(rows)} pairs to {name}")
    return 0 if len(complete) == len(rows) else 2


if __name__ == "__main__":
    sys.exit(main())
