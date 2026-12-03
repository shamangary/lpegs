"""Build split-eligible state records using canonical physical-setup groups."""

import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"


def pose_agrees(a, b):
    return (
        math.dist(a["tcp"], b["tcp"]) <= 1
        and max(abs(x - y) for x, y in zip(a["joints"], b["joints"])) <= 0.01
        and abs(a["gripper"] - b["gripper"]) <= 1
    )


def main():
    canonical = json.loads((V2 / "robolight_canonical_groups.json").read_text())
    assert canonical["source_inventory_complete"]
    holdout = json.loads((V2 / "illumination_holdout.json").read_text())["robolight"]
    output, counts = {}, Counter()
    for key, group in canonical["groups"].items():
        task, split = group["task"], group["split"]
        allowed = holdout[task].get(split, holdout[task].get(split + "_real", []))
        donor_conditions = set(allowed) | set(
            holdout[task].get("train", holdout[task].get("train_real", []))
        )
        captures = []
        for capture in group["captures"]:
            condition = capture["condition"][len(task) + 1 :]
            if condition not in donor_conditions:
                continue
            records = json.loads((ROOT / capture["state_action"]).read_text())
            states = {}
            for record in records:
                state = {
                    "tcp": [record[k] for k in ("x", "y", "z")],
                    "joints": [record[f"j{k}"] for k in range(1, 8)],
                    "gripper": record["gripper_state"]["pos"],
                    "timestamp": record["state_timestamp"],
                }
                if not all(
                    math.isfinite(v)
                    for v in state["tcp"] + state["joints"] + [state["gripper"]]
                ):
                    continue
                states[str(record["state_index"])] = state
            captures.append(
                {
                    **capture,
                    "lighting": condition,
                    "real_observation_eligible": condition in allowed,
                    "interpolation_donor_only": condition not in allowed,
                    "states": states,
                }
            )
        if not captures:
            continue
        compatibility = []
        for i, a in enumerate(captures):
            for j, b in enumerate(captures[i + 1 :], i + 1):
                if a["condition"] == b["condition"]:
                    continue
                indices = [
                    int(t)
                    for t in a["states"].keys() & b["states"].keys()
                    if pose_agrees(a["states"][t], b["states"][t])
                ]
                if indices:
                    compatibility.append(
                        {"captures": [i, j], "state_indices": sorted(indices)}
                    )
        output[key] = {
            "task": task,
            "split": split,
            "captures": captures,
            "cross_light_pose_compatible": compatibility,
        }
        counts[f"{task}/{split}/groups"] += 1
        counts[f"{task}/{split}/captures"] += len(captures)
        counts[f"{task}/{split}/cross_light_indices"] += sum(
            len(c["state_indices"]) for c in compatibility
        )
    result = {
        "status": "metadata_verified_visual_alignment_pending",
        "counts": dict(counts),
        "groups": output,
        "limitations": "Same recorded robot pose and initial setup do not prove identical manipulated-object state. Check visible replay alignment before accepting cross-light positives or interpolating RAW donors.",
    }
    (V2 / "robolight_state_catalog.json").write_text(
        json.dumps(result, separators=(",", ":")) + "\n"
    )
    print(dict(counts))


if __name__ == "__main__":
    main()
