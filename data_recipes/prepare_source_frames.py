"""Materialize the selected CARLA, VKITTI2 or ManiSkill frames and check their hashes."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from build_manifests import ROOT, read


def prepare(dataset, split, source, output):
    hashes = read(ROOT / "source/image-sha256.json.gz")[dataset]
    recipe = read(ROOT / "source" / f"{dataset}-{split}.json.gz")
    paths = sorted({p for triplet in recipe["triplets"] for p in triplet["paths"]})
    prefix = {"carla": "data/carla/", "vkitti2": "vkitti2/data/", "maniskill-gc": ""}[
        dataset
    ]
    for name in paths:
        target = output / name
        if target.exists():
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Existing frame differs: {target}")
            continue
        relative = Path(name).relative_to(prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        with (
            (source / relative).open("rb") as stream,
            NamedTemporaryFile(dir=target.parent, delete=False) as tmp,
        ):
            staged = Path(tmp.name)
            try:
                shutil.copyfileobj(stream, tmp)
                tmp.flush()
                if hashlib.sha256(staged.read_bytes()).hexdigest() != hashes[name]:
                    raise ValueError(f"Input frame differs: {source / relative}")
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)
    print(f"Verified {len(paths):,} {dataset} {split} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["carla", "vkitti2", "maniskill-gc"])
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.split, args.source, args.output)
