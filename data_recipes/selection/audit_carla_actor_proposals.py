"""Combine fixed-ego metadata with stable-background and actor-box evidence."""

import json
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"


def main():
    grouped = defaultdict(list)
    for path in (V2 / "carla_actor_proposals").glob("Town*.json"):
        row = json.loads(path.read_text())
        grouped[(row["town"], row["segment"])].append(row)
    accepted = []
    for (town, segment), rows in grouped.items():
        images = {
            r["frame"]: cv2.imread(r["image"], cv2.IMREAD_GRAYSCALE)[::2, ::2].astype(
                np.float32
            )
            / 255
            for r in rows
        }
        ordered = sorted(rows, key=lambda r: r["frame"])
        rng = random.Random(f"20261013:{town}:{segment}")
        selected = set()
        for i in range(len(ordered)):
            for j in rng.sample(
                [j for j in range(len(ordered)) if j != i], min(12, len(ordered) - 1)
            ):
                selected.add(tuple(sorted((i, j))))
        for i, j in sorted(selected):
            a, b = ordered[i], ordered[j]
            if not a["boxes"] or not b["boxes"]:
                continue
            shape = images[a["frame"]].shape
            if images[b["frame"]].shape != shape:
                continue
            mask = np.ones(shape, np.uint8)
            for box in a["boxes"] + b["boxes"]:
                x1, y1, x2, y2 = np.rint(np.array(box) / 2).astype(int)
                cv2.rectangle(
                    mask, (max(0, x1 - 4), max(0, y1 - 4)), (x2 + 4, y2 + 4), 0, -1
                )
            if mask.mean() < 0.6:
                continue
            delta = np.abs(images[a["frame"]] - images[b["frame"]])
            background_p95 = float(np.quantile(delta[mask.astype(bool)], 0.95))
            if background_p95 > 0.04:
                continue
            changes = []
            for ia, box in enumerate(a["boxes"]):
                aa = np.array(box)
                center_a = (aa[:2] + aa[2:]) / 2
                size_a = aa[2:] - aa[:2]
                if min(size_a) < 5:
                    continue
                matches = []
                for ib, target in enumerate(b["boxes"]):
                    if a["labels"][ia] != b["labels"][ib]:
                        continue
                    bb = np.array(target)
                    size_b = bb[2:] - bb[:2]
                    if np.any(size_b / size_a < 0.65) or np.any(size_b / size_a > 1.5):
                        continue
                    distance = float(np.linalg.norm(center_a - (bb[:2] + bb[2:]) / 2))
                    matches.append((distance, ib))
                if not matches:
                    continue
                distance, ib = min(matches)
                if (
                    max(2.0, 0.2 * float(np.linalg.norm(size_a)))
                    <= distance
                    <= 1.5 * float(np.linalg.norm(size_a))
                ):
                    changes.append(
                        {
                            "boxes": [box, b["boxes"][ib]],
                            "class_id": a["labels"][ia],
                            "center_displacement_pixels": distance,
                            "confidence": [a["scores"][ia], b["scores"][ib]],
                        }
                    )
            if changes:
                accepted.append(
                    {
                        "town": town,
                        "segment": segment,
                        "frames": [a["frame"], b["frame"]],
                        "images": [a["image"], b["image"]],
                        "condition": a["condition"],
                        "background_absdiff_p95": background_p95,
                        "actor_change_proposals": changes,
                    }
                )
        print(
            town,
            segment,
            "frames",
            len(rows),
            "cumulative candidates",
            len(accepted),
            flush=True,
        )
    result = {
        "status": "visual_review_candidates_not_ground_truth",
        "count": len(accepted),
        "sampling": "Up to 12 seeded candidate partners per frame; background measured on half-resolution grayscale",
        "scope": "Fixed ego position/speed/gyro, same weather, background p95 residual <=0.04, detected actor displacement. Box association is approximate; not 3D annotation.",
        "candidates": accepted,
    }
    (V2 / "carla_actor_change_candidates.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print("Candidates:", len(accepted))
    for town in ("Town01", "Town04", "Town06", "Town10"):
        print(town, sum(r["town"] == town for r in accepted))


if __name__ == "__main__":
    main()
