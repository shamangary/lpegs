"""Freeze accepted legacy triplets and published retrieval blocks for a release."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from build_manifests import SOURCES


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(encoded, mtime=0))


def export_source(legacy, metadata, output, split):
    by_dataset = defaultdict(list)
    with gzip.open(metadata / f"source-{split}.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            by_dataset[row["dataset"]].append(row)
    if set(by_dataset) != set(SOURCES):
        raise ValueError("Expected all four source datasets")
    for dataset, pairs in by_dataset.items():
        manifest = json.loads((legacy / f"{dataset}_{split}.json").read_text())
        accepted = {row["id"]: row for row in manifest["triplets"]}
        if len(pairs) != 2 * len(accepted):
            raise ValueError(f"Triplet count differs for {dataset} {split}")
        first = pairs[0]["id"]
        ordered = []
        for i in range(0, len(pairs), 2):
            positive, negative = pairs[i : i + 2]
            row = accepted.pop(positive["triplet"])
            query, pos, neg = row["paths"]
            for pair, target, label, offset in (
                (positive, pos, 1, i),
                (negative, neg, 0, i + 1),
            ):
                if (
                    pair["pair"],
                    pair["label"],
                    pair["id"],
                    pair["triplet"],
                    pair["category"],
                    pair["split"],
                ) != (
                    [query, target],
                    label,
                    first + offset,
                    row["id"],
                    row["category"],
                    split,
                ):
                    raise ValueError(
                        f"Published pair differs from accepted triplet {row['id']}"
                    )
            ordered.append(row)
        save(
            output / "source" / f"{dataset}-{split}.json.gz",
            {"first_pair_id": first, "triplets": ordered},
        )


def export_groups(metadata, output, dataset):
    groups = {}
    with gzip.open(metadata / f"{dataset}-test.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            key = row.pop("group")
            candidates = row.pop("candidates")
            if key not in groups:
                groups[key] = {"group": key, "candidates": candidates, "queries": []}
            if groups[key]["candidates"] != candidates:
                raise ValueError(
                    f"Inconsistent candidate order in {dataset} group {key}"
                )
            groups[key]["queries"].append(row)
    save(output / "retrieval" / f"{dataset}-groups.json.gz", list(groups.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "legacy", type=Path, help="Original splits/v2/manifests directory"
    )
    parser.add_argument(
        "metadata", type=Path, help="Directory containing published JSONL gzip files"
    )
    parser.add_argument(
        "output", type=Path, help="Destination for source/ and retrieval/ recipes"
    )
    args = parser.parse_args()
    for split in ("train", "validation"):
        export_source(args.legacy, args.metadata, args.output, split)
    for dataset in ("droid", "rh20t"):
        export_groups(args.metadata, args.output, dataset)
