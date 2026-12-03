"""Replay the fixed-budget state selection for the independent room validation set."""

import gzip
import json
import random
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    budget = json.loads((here / "pair_budgets.json").read_text())["datasets"][
        "maniskill-gc"
    ]["validation"]
    with gzip.open(here / "room-candidates.json.gz", "rt") as stream:
        candidates = json.load(stream)
    with gzip.open(
        here.parent / "source/maniskill-gc-validation.json.gz", "rt"
    ) as stream:
        rows = json.load(stream)["triplets"]
    rng = random.Random(20261013)
    for category in ("appearance", "viewpoint", "mixed"):
        chosen = rng.sample(candidates, budget["by_category"][category]["positive"])
        expected = {(case, t): paths for case, t, paths in chosen}
        frozen = {
            (r["source_group"], r["state_indices"][0]): r
            for r in rows
            if r["category"] == category
        }
        if frozen.keys() != expected.keys():
            raise ValueError(f"{category} state selection differs")
        if category == "mixed" and any(
            frozen[k]["paths"] != paths for k, paths in expected.items()
        ):
            raise ValueError("Mixed-room source paths differ")
        print(f"{category}  {len(frozen):,} triplets")


if __name__ == "__main__":
    main()
