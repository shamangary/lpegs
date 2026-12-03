"""Expand the frozen sampler inputs into a working directory."""

import argparse
import gzip
from pathlib import Path

HERE = Path(__file__).resolve().parent


def install(source, target):
    content = source.read_bytes()
    if source.suffix == ".gz":
        content = gzip.decompress(content)
    if target.exists() and target.read_bytes() != content:
        raise ValueError(f"Existing input differs: {target}")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    base = args.work / "splits/v2"
    (base / "manifests").mkdir(parents=True, exist_ok=True)
    for name in ("pair_budgets", "illumination_holdout"):
        install(HERE / f"{name}.json", base / f"{name}.json")
    for name in (
        "carla_actor_change_candidates",
        "robolight_state_catalog",
        "robolight_release_coverage",
        "vkitti2_visibility_repair",
    ):
        install(HERE / f"{name}.json.gz", base / f"{name}.json")
    install(
        HERE / "group_assignments.json.gz",
        base / "previews/preview_group_assignments.json",
    )
    install(
        HERE / "droid-plan.json",
        args.work / "outputs/droid_balanced/sampling_plan.json",
    )
