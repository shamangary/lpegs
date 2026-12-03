"""Resumable, alignment-screened RoboLight v2 materialization.

Only complete fixed-budget manifests are emitted. Real-data labels remain
metadata/alignment proxies, not simulator-level object-pose ground truth.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from robolight.render import render
from robolight_alignment import check_alignment

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"
OUT = ROOT / "data/robolight_v2_cache"
BASE = "https://cloudgripper.eecs.kth.se:8443/dataset/robolight/"
LOCKS = defaultdict(threading.Lock)


def stable(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def fetch(capture, task, frame, camera):
    prefix = Path(task) / capture["condition"] / "episodes" / capture["episode"]
    ext = "npy" if camera == 0 else "png"
    rel = prefix / f"rgb_{camera}" / f"rgb_{camera}_image_{frame}.{ext}"
    dest = ROOT / "data/robolight_sync_audit" / rel
    with LOCKS[str(dest)]:
        if not dest.exists():
            old = (
                ROOT
                / "data/robolight/real_rgb1_24frames/images"
                / task
                / capture["condition"]
                / capture["episode"]
                / rel.name
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if camera == 1 and old.exists():
                os.link(old, dest)
            else:
                with urllib.request.urlopen(
                    BASE + quote(str(rel), safe="/"), timeout=60
                ) as response:
                    data = response.read()
                tmp = dest.with_suffix(".download")
                tmp.write_bytes(data)
                if camera == 0:
                    array = np.load(tmp, allow_pickle=False)
                    assert array.ndim == 2 and array.dtype == np.uint16
                else:
                    with Image.open(tmp) as image:
                        image.verify()
                tmp.replace(dest)
    return dest


def external(capture, task, frame):
    raw = fetch(capture, task, frame, 0)
    key = stable(str(raw.relative_to(ROOT)))
    dest = OUT / "real" / f"{key}.png"
    with LOCKS[str(dest)]:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(render([raw], None))
    return dest


def aligned(a, b, task, frame):
    paths = [external(c, task, frame) for c in (a, b)]
    key = stable(sorted(str(p.relative_to(ROOT)) for p in paths))
    dest = OUT / "alignment" / f"{key}.json"
    with LOCKS[str(dest)]:
        if dest.exists():
            result = json.loads(dest.read_text())
        else:
            result = check_alignment(*paths)
            result["paths"] = [str(p.relative_to(ROOT)) for p in paths]
            result["screen_sha256"] = hashlib.sha256(
                (Path(__file__).parent / "robolight_alignment.py").read_bytes()
            ).hexdigest()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(result, indent=2) + "\n")
    return result["passed"], str(dest.relative_to(ROOT))


def changed(a, b):
    joint = max(abs(x - y) for x, y in zip(a["joints"], b["joints"]))
    grip = abs(a["gripper"] - b["gripper"])
    return (joint >= 0.02 or grip >= 20), {
        "joint_max_rad": joint,
        "gripper_difference_source_units": grip,
    }


def variants(captures, split, rng):
    values = [
        ("real", i) for i, c in enumerate(captures) if c["real_observation_eligible"]
    ]
    if split == "train":
        alphas = [round(rng.uniform(0.05, 0.35), 5), round(rng.uniform(0.65, 0.95), 5)]
    else:
        alphas = [0.4, 0.45, 0.5, 0.55, 0.6]
    return values + [("mix", alpha) for alpha in alphas]


def render_variant(captures, task, frame, variant):
    kind, value = variant
    if kind == "real":
        return external(captures[value], task, frame)
    sources = [fetch(c, task, frame, 0) for c in captures]
    key = stable(
        {"donors": [str(p.relative_to(ROOT)) for p in sources], "alpha": value}
    )
    dest = OUT / "mixtures" / f"{key}.png"
    with LOCKS[str(dest)]:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(render(sources, value))
    return dest


def propose(catalog, pools, split, category, attempt):
    rng = random.Random(f"20261013:{split}:{category}:{attempt}")
    key = rng.choice(pools[(split, category)])
    group = catalog[key]
    task = group["task"]
    evidence, screens = {}, []
    if category == "viewpoint":
        capture = rng.choice(
            [
                c
                for c in group["captures"]
                if c["real_observation_eligible"] and len(c["states"]) > 1
            ]
        )
        times = sorted(capture["states"], key=int)
        t = rng.choice(times)
        negatives = [
            (u, changed(capture["states"][t], capture["states"][u])[1])
            for u in times
            if changed(capture["states"][t], capture["states"][u])[0]
        ]
        if not negatives:
            return {"rejected": "no recorded state change"}
        u, evidence = rng.choice(negatives)
        if rng.random() < 0.5:
            paths = [
                external(capture, task, t),
                fetch(capture, task, t, 1),
                fetch(capture, task, u, 1),
            ]
            cameras = [0, 1, 1]
        else:
            paths = [
                fetch(capture, task, t, 1),
                external(capture, task, t),
                external(capture, task, u),
            ]
            cameras = [1, 0, 0]
        observations = [
            {
                "camera": cam,
                "condition": capture["condition"],
                "episode": capture["episode"],
                "lighting": ["real", capture["lighting"]],
            }
            for cam in cameras
        ]
    else:
        eligible = [
            p
            for p in group["cross_light_pose_compatible"]
            if any(
                group["captures"][i]["real_observation_eligible"] for i in p["captures"]
            )
        ]
        pair = rng.choice(eligible)
        captures = sorted(
            [group["captures"][i] for i in pair["captures"]],
            key=lambda c: (c["condition"], c["episode"]),
        )
        times = list(map(str, pair["state_indices"]))
        t = rng.choice(times)
        negatives = []
        for u in times:
            checks = [
                changed(a["states"][t], b["states"][u])
                for a in captures
                for b in captures
            ]
            if all(passed for passed, _ in checks):
                negatives.append(
                    (u, {"cross_capture_state_changes": [e for _, e in checks]})
                )
        if not negatives:
            return {"rejected": "no recorded state change"}
        u, evidence = rng.choice(negatives)
        for frame in (t, u):
            passed, screen = aligned(*captures, task, frame)
            screens.append(screen)
            if not passed:
                return {"rejected": "cross-light image alignment", "screens": screens}
        choices = variants(captures, split, rng)
        if category == "appearance":
            q = rng.choice(choices)
            targets = [v for v in choices if v != q]
            p, n = rng.choice(targets), rng.choice(targets)
            paths = [
                render_variant(captures, task, frame, v)
                for frame, v in ((t, q), (t, p), (u, n))
            ]
            observations = [{"camera": 0, "lighting": v} for v in (q, p, n)]
        else:
            real = [i for i, c in enumerate(captures) if c["real_observation_eligible"]]
            wrist = rng.choice(real)
            targets = [v for v in choices if v != ("real", wrist)]
            if rng.random() < 0.5:
                q = rng.choice(targets)
                allowed_wrist = [i for i in real if q != ("real", i)]
                p, n = rng.choice(allowed_wrist), rng.choice(allowed_wrist)
                paths = [
                    render_variant(captures, task, t, q),
                    fetch(captures[p], task, t, 1),
                    fetch(captures[n], task, u, 1),
                ]
                observations = [
                    {"camera": 0, "lighting": q},
                    {"camera": 1, "lighting": ("real", p)},
                    {"camera": 1, "lighting": ("real", n)},
                ]
            else:
                p, n = rng.choice(targets), rng.choice(targets)
                paths = [
                    fetch(captures[wrist], task, t, 1),
                    render_variant(captures, task, t, p),
                    render_variant(captures, task, u, n),
                ]
                observations = [
                    {"camera": 1, "lighting": ("real", wrist)},
                    {"camera": 0, "lighting": p},
                    {"camera": 0, "lighting": n},
                ]
        for observation in observations:
            observation["donor_captures"] = [
                {
                    "condition": c["condition"],
                    "episode": c["episode"],
                    "real_observation_eligible": c["real_observation_eligible"],
                }
                for c in captures
            ]
    return {
        "row": {
            "category": category,
            "source_group": key,
            "task": task,
            "paths": [str(p.relative_to(ROOT)) for p in paths],
            "state_indices": [int(t), int(t), int(u)],
            "observations": observations,
            "negative_evidence": evidence,
            "alignment_screens": screens,
        }
    }


def main(workers, max_attempts):
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    catalog_path = V2 / "robolight_state_catalog.json"
    catalog = json.loads(catalog_path.read_text())["groups"]
    budgets = json.loads((V2 / "pair_budgets.json").read_text())["datasets"][
        "robolight"
    ]
    signature = {
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "alignment_sha256": hashlib.sha256(
            (Path(__file__).parent / "robolight_alignment.py").read_bytes()
        ).hexdigest(),
    }
    config_path = OUT / "build_signature.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == signature, (
            "Builder/input changed; inspect existing accepted records before resuming"
        )
    else:
        config_path.write_text(json.dumps(signature, indent=2) + "\n")
    pools = defaultdict(list)
    for key, group in catalog.items():
        split = group["split"]
        if any(
            c["real_observation_eligible"] and len(c["states"]) > 1
            for c in group["captures"]
        ):
            pools[(split, "viewpoint")].append(key)
        if any(
            any(
                group["captures"][i]["real_observation_eligible"] for i in p["captures"]
            )
            and len(p["state_indices"]) > 1
            for p in group["cross_light_pose_compatible"]
        ):
            pools[(split, "appearance")].append(key)
            pools[(split, "mixed")].append(key)
    accepted, used, counts, reasons = defaultdict(list), set(), Counter(), Counter()
    journal = OUT / "journal.jsonl"
    attempt = 0
    if journal.exists():
        for line in journal.read_text().splitlines():
            item = json.loads(line)
            attempt = max(attempt, item["attempt"] + 1)
            if item["status"] == "accepted":
                row = item["row"]
                accepted[item["split"]].append(row)
                counts[(item["split"], row["category"])] += 1
                used.update(
                    tuple(sorted((row["paths"][0], p))) for p in row["paths"][1:]
                )
            else:
                reasons[item["status"]] += 1
    targets = {
        (split, category): value["positive"]
        for split, budget in budgets.items()
        for category, value in budget["by_category"].items()
    }
    start = time.time()

    def run(job):
        a, split, category = job
        try:
            return job, propose(catalog, pools, split, category, a)
        except Exception as error:
            return job, {"rejected": type(error).__name__ + ": " + str(error)}

    with (
        ThreadPoolExecutor(max_workers=workers) as executor,
        journal.open("a", buffering=1) as stream,
    ):
        while any(counts[k] < n for k, n in targets.items()) and (
            max_attempts is None or attempt < max_attempts
        ):
            pending = [k for k in targets if counts[k] < targets[k]]
            jobs = []
            for offset in range(workers):
                if max_attempts is not None and attempt >= max_attempts:
                    break
                split, category = pending[attempt % len(pending)]
                jobs.append((attempt, split, category))
                attempt += 1
            for (index, split, category), result in executor.map(run, jobs):
                item = {"attempt": index, "split": split, "category": category}
                if "row" in result:
                    row = result["row"]
                    keys = [
                        tuple(sorted((row["paths"][0], p))) for p in row["paths"][1:]
                    ]
                    if counts[(split, category)] >= targets[(split, category)]:
                        item["status"] = "quota_already_full"
                    elif any(k in used for k in keys):
                        item["status"] = "duplicate_pair"
                    else:
                        item.update(status="accepted", row=row)
                        accepted[split].append(row)
                        counts[(split, category)] += 1
                        used.update(keys)
                else:
                    item["status"] = result["rejected"]
                    item["screens"] = result.get("screens", [])
                if item["status"] != "accepted":
                    reasons[item["status"]] += 1
                stream.write(json.dumps(item, separators=(",", ":")) + "\n")
            status = {
                "attempts": attempt,
                "accepted_triplets": {f"{s}/{c}": counts[(s, c)] for s, c in targets},
                "targets": {f"{s}/{c}": n for (s, c), n in targets.items()},
                "rejections": dict(reasons),
                "seconds_this_run": time.time() - start,
                "complete": all(counts[k] == n for k, n in targets.items()),
            }
            (OUT / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            print(status, flush=True)
    if not all(counts[k] == n for k, n in targets.items()):
        return
    for split, rows in accepted.items():
        pairs = []
        for i, row in enumerate(rows):
            row["id"] = f"robolight:{split}:{i}"
            pairs.extend(
                {
                    "pair": [row["paths"][0], row["paths"][j]],
                    "label": label,
                    "category": row["category"],
                    "triplet": row["id"],
                }
                for j, label in ((1, 1), (2, 0))
            )
        assert len(pairs) == budgets[split]["pairs"]
        manifest = {
            "dataset": "robolight",
            "split": split,
            "status": "metadata_alignment_proxy_labels_pending_final_audit",
            "counts": {"pairs": len(pairs), "triplets": len(rows)},
            "triplets": rows,
            "pairs": pairs,
            "verification": {
                "source_identity": "Canonical recorded initial-setup groups; not episode numbers",
                "positive": "Same capture state index for viewpoint; matched recorded robot pose plus sparse workspace alignment for cross-light pairs",
                "negative": "Recorded joint change >=0.02 rad or gripper change >=20 source units",
                "limitations": "Real replay labels use metadata and sparse alignment, not dense physical object ground truth. Donor lighting basis can overlap across splits; source groups and output mixture coefficients do not.",
                "build_signature": signature,
            },
        }
        (V2 / "manifests" / f"robolight_{split}.json").write_text(
            json.dumps(manifest, separators=(",", ":")) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    main(args.workers, args.max_attempts)
