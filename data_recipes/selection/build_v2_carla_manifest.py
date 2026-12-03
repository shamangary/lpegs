"""CARLA appearance pairs with fixed-ego, visually changed negative candidates."""

import hashlib
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"
RAW = ROOT / "raw/laia"


def image(town, condition, frame):
    rel = Path(
        f"extracted/data-net/ted/users/D037/{town}/R01/RGB/Central/{condition}/D037_{town}_R01_RGB_Central_{condition}_{frame:07d}.jpg"
    )
    source, dest = RAW / rel, ROOT / "data/carla" / rel
    if not source.exists():
        return None
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source.resolve())
    return str(dest.relative_to(ROOT))


def main():
    audit_path = V2 / "carla_actor_change_candidates.json"
    audit = json.loads(audit_path.read_text())
    budgets = json.loads((V2 / "pair_budgets.json").read_text())["datasets"]["carla"]
    lighting = json.loads((V2 / "illumination_holdout.json").read_text())["carla"]
    rng = random.Random(20261013)
    adjacency = defaultdict(list)
    for index, candidate in enumerate(audit["candidates"]):
        a, b = candidate["frames"]
        adjacency[(candidate["town"], a)].append((b, index))
        adjacency[(candidate["town"], b)].append((a, index))
    for split in ("train", "validation"):
        towns = {"Town01", "Town04", "Town06"} if split == "train" else {"Town10"}
        lights = lighting[split]
        positives = [
            (town, t, a, b)
            for town, t in adjacency
            if town in towns
            for a, b in combinations(lights, 2)
        ]
        rng.shuffle(positives)
        rows, pairs, used = [], [], set()
        needed = budgets[split]["pairs"] // 2
        for town, t, a, b in positives:
            if rng.random() < 0.5:
                a, b = b, a
            q, p = image(town, a, t), image(town, b, t)
            if q is None or p is None:
                continue
            positive_key = tuple(sorted((q, p)))
            if positive_key in used:
                continue
            negatives = list(adjacency[(town, t)])
            rng.shuffle(negatives)
            chosen = None
            for u, evidence_index in negatives:
                possible = [c for c in lights if c != a]
                rng.shuffle(possible)
                for c in possible:
                    n = image(town, c, u)
                    if n is not None and tuple(sorted((q, n))) not in used:
                        chosen = u, evidence_index, c, n
                        break
                if chosen:
                    break
            if chosen is None:
                continue
            u, evidence_index, c, n = chosen
            identity = f"carla:{split}:{len(rows)}"
            candidate = audit["candidates"][evidence_index]
            rows.append(
                {
                    "id": identity,
                    "category": "appearance",
                    "source_group": town + ":R01",
                    "paths": [q, p, n],
                    "state_indices": [t, t, u],
                    "conditions": [a, b, c],
                    "negative_evidence": {
                        "actor_audit_candidate_index": evidence_index,
                        "stationary_segment": candidate["segment"],
                        "background_absdiff_p95": candidate["background_absdiff_p95"],
                        "actor_change_proposals": candidate["actor_change_proposals"],
                    },
                }
            )
            used.update([positive_key, tuple(sorted((q, n)))])
            pairs.extend(
                [
                    {
                        "pair": [q, target],
                        "label": label,
                        "category": "appearance",
                        "triplet": identity,
                    }
                    for target, label in ((p, 1), (n, 0))
                ]
            )
            if len(rows) == needed:
                break
        if len(rows) != needed:
            raise RuntimeError(
                f"{split}: only {len(rows)} of {needed} unique triplets available"
            )
        result = {
            "dataset": "carla",
            "split": split,
            "status": "visual_proxy_labels_pending_final_audit",
            "counts": {"pairs": len(pairs), "triplets": len(rows)},
            "triplets": rows,
            "pairs": pairs,
            "verification": {
                "positive": "Identical released frame ID and town/route/camera under different weather; appearance-only protocol",
                "negative": "Same town and stationary-ego segment; independent detected actor displacement plus stable-background residual. Not merely a temporal gap.",
                "limitation": "Visual/metadata proxy, not actor-level simulator 3D ground truth. Detector associations are approximate.",
                "negative_audit": str(audit_path.relative_to(ROOT)),
                "negative_audit_sha256": hashlib.sha256(
                    audit_path.read_bytes()
                ).hexdigest(),
                "source_split": "Train Town01/04/06; validation Town10",
                "weather": lights,
                "pair_selection_seed": 20261013,
            },
        }
        out = V2 / "manifests" / f"carla_{split}.json"
        out.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        print(
            split,
            len(pairs),
            "unique pairs; visual-proxy audit remains explicit",
            flush=True,
        )


if __name__ == "__main__":
    main()
