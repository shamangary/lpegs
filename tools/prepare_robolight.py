"""Prepare the RoboLight portion of one LPEGS source split."""
import argparse
from collections import Counter
from contextlib import contextmanager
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


@contextmanager
def staged_output(target, mode="wb"):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=target.parent, mode=mode, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def fetch_raw(relative, args):
    if args.upstream_root:
        return args.upstream_root / relative
    target = args.raw_cache / relative
    if not target.exists():
        import numpy as np

        with urlopen(KTH + quote(relative), timeout=60) as source, staged_output(target) as tmp:
            shutil.copyfileobj(source, tmp)
            tmp.flush()
            # Mapping the full array catches truncated downloads before caching them.
            raw = np.load(tmp.name, mmap_mode="r", allow_pickle=False)
            if raw.dtype != np.uint16 or raw.ndim != 2:
                raise ValueError(f"Invalid Bayer plane: {relative}")
    return target


def prepare_frame(path, digest, args, recipes):
    target = args.output / path
    if target.exists():
        if checksum(target) != digest:
            raise ValueError(f"Existing file differs from split checksum: {target}")
        return
    with staged_output(target) as tmp:
        if path.startswith(CACHE) and args.cache_root is None:
            from robolight.render import render

            recipe = recipes[path]
            if len(recipe) == 1:
                donors, alpha = recipe, None
            else:
                first, second, alpha = recipe
                donors = [first, second]
            tmp.write(render([fetch_raw(rel, args) for rel in donors], alpha))
        else:
            if path.startswith(CACHE):
                source = (args.cache_root / path).open("rb")
            elif args.upstream_root:
                source = (args.upstream_root / path[len(DIRECT):]).open("rb")
            else:
                source = urlopen(KTH + quote(path[len(DIRECT):]), timeout=60)
            with source:
                shutil.copyfileobj(source, tmp)
        tmp.flush()
        if checksum(Path(tmp.name)) != digest:
            raise ValueError(f"Source differs from split checksum: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("--metadata", required=True, type=Path, help="HF dataset download root")
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    parser.add_argument("--upstream-root", type=Path, help="Local copy of the KTH robolight directory")
    parser.add_argument("--cache-root", type=Path, help="Local LPEGS image root containing data/robolight_v2_cache")
    parser.add_argument("--inventory", action="store_true", help="Count requirements without copying frames")
    parser.add_argument("--raw-cache", type=Path, help="Cache for KTH Bayer downloads (default: OUTPUT/raw)")
    args = parser.parse_args()
    if args.raw_cache is None:
        args.raw_cache = args.output / "raw"
    with gzip.open(args.metadata / f"data/source-{args.split}.jsonl.gz", "rt") as stream:
        rows = [r for r in map(json.loads, stream) if r["dataset"] == "robolight"]
    with gzip.open(args.metadata / "source-images/image-sha256.json.gz", "rt") as stream:
        hashes = json.load(stream)["robolight"]
    paths = sorted({p for r in rows for p in r["pair"]})
    for p in paths:
        if p not in hashes or Path(p).as_posix() != p or ".." in Path(p).parts or not p.startswith((DIRECT, CACHE)):
            raise ValueError(f"Unknown frame path: {p}")
    print(f"{args.split}: {len(rows)} pairs, {len(paths)} unique frames")
    print(dict(Counter("KTH" if p.startswith(DIRECT) else "processed cache" for p in paths)))
    with gzip.open(Path(__file__).parent / "robolight" / "recipes" / f"{args.split}.json.gz", "rt") as stream:
        recipes = json.load(stream)
    missing = {p for p in paths if p.startswith(CACHE)} - recipes.keys()
    if missing:
        raise ValueError(f"Missing RoboLight recipe for {min(missing)}")
    if args.inventory:
        return 0
    for index, path in enumerate(paths, start=1):
        prepare_frame(path, hashes[path], args, recipes)
        if index % 100 == 0:
            print(f"Verified {index}/{len(paths)} frames", flush=True)
    name = f"robolight-{args.split}.verified.jsonl"
    with staged_output(args.output / name, mode="w") as tmp:
        for row in rows:
            tmp.write(json.dumps(row) + "\n")
    print(f"Verified {len(paths)} frames, wrote {len(rows)} pairs to {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
