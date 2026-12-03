"""Write the four paper manifests from the frozen triplets and gallery recipes."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
SOURCES = ("maniskill-gc", "carla", "vkitti2", "robolight")

# SHA-256 of the uncompressed JSONL at HF revision 7a2f6057.
PUBLISHED_SHA256 = {
    "droid-test.jsonl.gz": "2e97a805cf0918c03a4604795b905959b3483edbffb70728d461ed0d2bedfca9",
    "rh20t-test.jsonl.gz": "bdafdb7669be1749688c630c311ae80e08e1bb56ac7308675619e6a0b8f1480b",
    "source-train.jsonl.gz": "6d35fde36aae33e05b8107758981dada2a2ea64a2c2fe86c1229726dfa7da0f2",
    "source-validation.jsonl.gz": "4d359f6697228c240a75ca3a7b2638b6298712486f01a511d1ef56b404e22eec",
}


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def source_rows(split):
    for dataset in SOURCES:
        recipe = read(ROOT / "source" / f"{dataset}-{split}.json.gz")
        pair_id = recipe["first_pair_id"]
        for triplet in recipe["triplets"]:
            query, positive, negative = triplet["paths"]
            for target, label in ((positive, 1), (negative, 0)):
                yield dict(
                    dataset=dataset,
                    category=triplet["category"],
                    split=split,
                    label=label,
                    triplet=triplet["id"],
                    id=pair_id,
                    pair=[query, target],
                )
                pair_id += 1


def test_rows(dataset):
    for block in read(ROOT / "retrieval" / f"{dataset}-groups.json.gz"):
        for query in block["queries"]:
            yield {**query, "group": block["group"], "candidates": block["candidates"]}


def write(path, rows):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        digest = hashlib.sha256()
        count = 0
        with (
            staged.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream,
        ):
            for row in rows:
                line = (json.dumps(row) + "\n").encode("utf-8")
                digest.update(line)
                stream.write(line)
                count += 1
        if digest.hexdigest() != PUBLISHED_SHA256[path.name]:
            raise ValueError(
                f"Reconstructed manifest differs from the published JSONL: {path.name}"
            )
        staged.replace(path)
        print(f"{path.name}  {count:,} rows")
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        help="Dataset root for data/ manifests and source-images/ checksums",
    )
    args = parser.parse_args()
    data = args.output / "data"
    data.mkdir(parents=True, exist_ok=True)
    hashes = args.output / "source-images"
    hashes.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        ROOT / "source/image-sha256.json.gz", hashes / "image-sha256.json.gz"
    )
    for split in ("train", "validation"):
        write(data / f"source-{split}.jsonl.gz", source_rows(split))
    for dataset in ("droid", "rh20t"):
        write(data / f"{dataset}-test.jsonl.gz", test_rows(dataset))
