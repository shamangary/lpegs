"""Export the frame recipes from one accepted legacy RoboLight triplet manifest."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def export(manifest):
    recipes = {}
    for row in manifest["triplets"]:
        for path, frame, obs in zip(row["paths"], row["state_indices"], row["observations"], strict=True):
            if obs["camera"] == 1:
                continue
            kind, value = obs["lighting"]
            captures = obs.get("donor_captures", [obs])
            if kind == "real" and "donor_captures" in obs:
                captures = [captures[value]]
            sources = [
                f"{row['task']}/{c['condition']}/episodes/{c['episode']}/rgb_0/rgb_0_image_{frame}.npy"
                for c in captures
            ]
            legacy_paths = ["data/robolight_sync_audit/" + source for source in sources]
            if kind == "real" and len(sources) == 1:
                recipe = sources
                key = legacy_paths[0]
            elif kind == "mix" and len(sources) == 2:
                recipe = [*sources, value]
                key = {"donors": legacy_paths, "alpha": value}
            else:
                raise ValueError(f"Unexpected lighting recipe for {path}")
            encoded = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
            if hashlib.sha256(encoded).hexdigest() != Path(path).stem:
                raise ValueError(f"Donors or weights differ from the original cache key for {path}")
            if recipes.setdefault(path, recipe) != recipe:
                raise ValueError(f"Conflicting recipes for {path}")
    return recipes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Legacy splits/v2/manifests/robolight_<split>.json")
    parser.add_argument("output", type=Path, help="Destination .json.gz")
    args = parser.parse_args()
    recipes = export(json.loads(args.manifest.read_text()))
    encoded = json.dumps(recipes, sort_keys=True, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(encoded, mtime=0))
