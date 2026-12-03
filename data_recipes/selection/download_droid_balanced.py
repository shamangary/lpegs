"""Download original external views, retaining only timestamp/state-eligible episodes.
Selection uses no model scores. Cached files are reusable; manifests pin file hashes.
"""

import collections
import concurrent.futures
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import h5py
import numpy as np

ROOT = Path.cwd()
OUT = ROOT / "outputs/droid_balanced"
DATA = ROOT / "data/droid_balanced/source"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(m, key, dest):
    url = "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/" + quote(
        m["lab"] + "/" + m[key], safe="/"
    )
    if not dest.exists():
        for attempt in range(3):
            try:
                with (
                    urlopen(url, timeout=120) as response,
                    dest.with_suffix(".partial").open("wb") as f,
                ):
                    while True:
                        b = response.read(4 * 1024 * 1024)
                        if not b:
                            break
                        f.write(b)
                dest.with_suffix(".partial").replace(dest)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
    return {
        "path": str(dest),
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": sha(dest),
    }


def anchors(m, p):
    with h5py.File(p, "r") as h:
        xyz = np.asarray(h["observation/robot_state/cartesian_position"])[:, :3]
        grip = np.asarray(h["observation/robot_state/gripper_position"]).reshape(-1)
        a = (
            np.asarray(
                h[
                    "observation/timestamp/cameras/"
                    + m["ext1_cam_serial"]
                    + "_estimated_capture"
                ]
            )
            .reshape(-1)
            .astype("int64")
        )
        b = (
            np.asarray(
                h[
                    "observation/timestamp/cameras/"
                    + m["ext2_cam_serial"]
                    + "_estimated_capture"
                ]
            )
            .reshape(-1)
            .astype("int64")
        )
    n = min(len(xyz), len(grip), len(a), len(b)) - 1
    rows = []
    used = set()
    for t in range(2, n - 2):
        dt = int(abs(a[t] - b[t]))
        local = float(np.max(np.linalg.norm(xyz[t - 1 : t + 2] - xyz[t], axis=1)))
        lg = float(np.max(np.abs(grip[t - 1 : t + 2] - grip[t])))
        if dt > 10 or local > 0.003 or lg > 0.03 or t in used:
            continue
        for gap in (15, -15, 23, -23, 30, -30, 45, -45):
            u = t + gap
            if not 1 <= u < n - 1 or u in used:
                continue
            dp = float(np.linalg.norm(xyz[t] - xyz[u]))
            dg = float(abs(grip[t] - grip[u]))
            if 0.02 <= dp <= 0.15 or (dg >= 0.15 and dp <= 0.15):
                rows.append(
                    {
                        "query_frame": t,
                        "positive_frame": t,
                        "negative_frame": u,
                        "capture_difference_ms": dt,
                        "local_translation_m": local,
                        "local_gripper_change": lg,
                        "negative_translation_m": dp,
                        "negative_gripper_change": dg,
                    }
                )
                used.update((t, u))
                break
    if len(rows) < 10:
        raise ValueError(
            "fewer than 10 eligible unique anchor/negative pairs: " + str(len(rows))
        )
    return [
        rows[i] for i in np.linspace(0, len(rows) - 1, 10).round().astype(int)
    ], len(xyz) - 1


def main():
    groups = collections.defaultdict(list)
    for p in sorted((OUT / "discovery/raw_metadata").glob("*.json")):
        r = json.loads(p.read_text())
        m = r.get("metadata", {})
        if m.get("scene_id") in (None, -1) or not all(
            m.get(k)
            for k in ("building", "ext1_mp4_path", "ext2_mp4_path", "hdf5_path")
        ):
            continue
        groups[m["lab"]].append(r)
    rng = random.Random(20261107)
    orders = {}
    for lab, rows in sorted(groups.items()):
        rng.shuffle(rows)
        for rank, r in enumerate(rows):
            m = r["metadata"]
            r["seed_rank"] = rank
            r["task_group"] = re.sub(
                r"\s+", " ", str(m.get("current_task", "")).strip().lower()
            )
        orders[lab] = [
            r
            for r in rows
            if r["task_group"] and r["task_group"] not in ("none", "unknown")
        ]
    (OUT / "download_candidate_order.json").write_text(
        json.dumps(
            {
                "seed": 20261107,
                "policy": "Adaptively minimize accepted task-label count, then scene count, then seeded rank within each lab; skip objective eligibility failures",
                "labs": {k: [r["uuid"] for r in v] for k, v in orders.items()},
            },
            indent=2,
        )
        + "\n"
    )

    def lab_worker(item):
        lab, rows = item
        selected = []
        rejected = []
        task_counts = collections.Counter()
        scene_counts = collections.Counter()
        remaining = list(rows)
        while remaining and len(selected) < 10:
            r = min(
                remaining,
                key=lambda r: (
                    task_counts[r["task_group"]],
                    scene_counts[
                        (r["metadata"]["building"], str(r["metadata"]["scene_id"]))
                    ],
                    r["seed_rank"],
                ),
            )
            remaining.remove(r)
            m = r["metadata"]
            folder = DATA / m["uuid"]
            folder.mkdir(parents=True, exist_ok=True)
            try:
                (folder / "metadata.json").write_text(json.dumps(m, indent=2) + "\n")
                files = [download(m, "hdf5_path", folder / "trajectory.h5")]
                pairs, n = anchors(m, folder / "trajectory.h5")
                for cam in ("ext1", "ext2"):
                    files.append(
                        download(m, cam + "_mp4_path", folder / (cam + ".mp4"))
                    )
                    probe = json.loads(
                        subprocess.check_output(
                            [
                                "ffprobe",
                                "-v",
                                "error",
                                "-select_streams",
                                "v:0",
                                "-show_entries",
                                "stream=nb_frames,width,height",
                                "-of",
                                "json",
                                str(folder / (cam + ".mp4")),
                            ]
                        )
                    )["streams"][0]
                    if int(probe["nb_frames"]) != n:
                        raise ValueError("video/state length mismatch " + cam)
                selected.append(
                    {
                        "task_group": r["task_group"],
                        "uuid": m["uuid"],
                        "scene_group": [lab, m["building"], m["scene_id"]],
                        "metadata": m,
                        "metadata_source_sha256": r["sha256"],
                        "anchors": pairs,
                        "files": files,
                    }
                )
                task_counts[r["task_group"]] += 1
                scene_counts[(m["building"], str(m["scene_id"]))] += 1
                print(lab, len(selected), "/10", m["uuid"], flush=True)
            except Exception as exc:
                rejected.append({"uuid": m["uuid"], "error": str(exc)})
                print("skip", lab, m["uuid"], str(exc), flush=True)
            (OUT / ("download_" + lab + ".json")).write_text(
                json.dumps(
                    {
                        "lab": lab,
                        "selected": selected,
                        "rejected": rejected,
                        "target": 10,
                    },
                    indent=2,
                )
                + "\n"
            )
        return {
            "lab": lab,
            "selected": len(selected),
            "rejected": len(rejected),
            "target": 10,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=13) as pool:
        results = list(pool.map(lab_worker, sorted(orders.items())))
    (OUT / "download_summary.json").write_text(
        json.dumps(
            {
                "status": "source_download_finished_pending_image_and_gallery_audit",
                "labs": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(results, flush=True)


if __name__ == "__main__":
    main()
