"""Group real lighting replays by physical setup before train/val assignment.

Same initial setup conservatively keeps related captures in one split; it is
not sufficient to label later frames positive. Later pose/alignment checks
must also pass. Episode indices are retained solely as asset addresses.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"


def normalize(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    return value


def main(allow_partial=False):
    download = json.loads((V2 / "robolight_metadata_download.json").read_text())
    assert download.get("all_conditions")
    if not download["complete"] and not allow_partial:
        raise RuntimeError("Wait for the complete source metadata inventory")
    groups, excluded = {}, []
    for item in download["files"]:
        if not item["url_path"].endswith("/episode_info.json"):
            continue
        if "error" in item:
            excluded.append({"source": item["url_path"], "reason": item["error"]})
            continue
        info_path = ROOT / item["path"]
        state_path = info_path.with_name("state_action.json")
        if not state_path.exists():
            excluded.append(
                {"source": item["url_path"], "reason": "missing robot-state metadata"}
            )
            continue
        info = json.loads(info_path.read_text())
        initial = {
            k: normalize(v)
            for k, v in info.items()
            if ("initial" in k or "init_pos" in k) and v is not None
        }
        if not initial:
            excluded.append(
                {"source": item["url_path"], "reason": "missing initial physical setup"}
            )
            continue
        task = item["url_path"].split("/")[0]
        fingerprint = hashlib.sha256(
            json.dumps(initial, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        key = f"{task}:{fingerprint}"
        split_hash = hashlib.sha256(("20261013:" + key).encode()).hexdigest()
        split = "validation" if int(split_hash[:16], 16) % 5 == 0 else "train"
        group = groups.setdefault(
            key,
            {"task": task, "split": split, "initial_state": initial, "captures": []},
        )
        group["captures"].append(
            {
                "condition": item["condition"],
                "episode": info_path.parent.name,
                "episode_info": str(info_path.relative_to(ROOT)),
                "state_action": str(state_path.relative_to(ROOT)),
                "original_provisional_split": item["split"],
            }
        )
    counts = Counter((g["task"], g["split"]) for g in groups.values())
    aliases = sum(
        len({c["episode"] for c in g["captures"]}) > 1 for g in groups.values()
    )
    result = {
        "status": "canonical_setup_groups_pending_replay_alignment"
        if download["complete"]
        else "partial_do_not_use",
        "grouping": "Task plus initial physical-setup metadata rounded to 4 decimals in source units. Conservatively joins identical setups, independent of episode IDs.",
        "assignment": "sha256(seed=20261013,canonical_group) mod 5; 20% of source groups validation. Pair budgets remain 40000/8000.",
        "source_inventory_complete": download["complete"],
        "groups_with_episode_aliases": aliases,
        "counts": {f"{t}/{s}": n for (t, s), n in counts.items()},
        "groups": groups,
        "excluded": excluded,
        "positive_label_rule": "Matching group alone is insufficient: matching robot pose/state and visual replay alignment are also required",
    }
    name = (
        "robolight_canonical_groups.json"
        if download["complete"]
        else "robolight_canonical_groups_partial.json"
    )
    (V2 / name).write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print({k: v for k, v in result.items() if k not in ["groups", "excluded"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    main(parser.parse_args().allow_partial)
