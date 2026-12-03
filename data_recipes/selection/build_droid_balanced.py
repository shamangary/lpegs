"""Extract validated source frames and freeze within-lab retrieval galleries."""

import collections
import concurrent.futures
import json
import random
from pathlib import Path

import cv2
from download_droid_balanced import anchors, sha

ROOT = Path.cwd()
OUT = ROOT / "outputs/droid_balanced"
DATA = ROOT


def main():
    plan = json.loads((OUT / "sampling_plan.json").read_text())
    assert plan["episodes_per_lab_target"] == 10
    reports = [
        json.loads(p.read_text())
        for p in sorted(OUT.glob("download_*.json"))
        if p.name not in ("download_summary.json", "download_candidate_order.json")
    ]
    reports = [r for r in reports if "lab" in r]
    assert len(reports) == 13
    episodes = [e for r in reports for e in r["selected"]]
    assert len(episodes) == 130 and len({e["uuid"] for e in episodes}) == 130

    def extract(e):
        folder = DATA / "data/droid_balanced/source" / e["uuid"]
        dest = DATA / "data/droid_balanced/images" / e["uuid"]
        dest.mkdir(parents=True, exist_ok=True)
        for f in e["files"]:
            assert sha(Path(f["path"])) == f["sha256"], f["path"]
        chosen, n = anchors(e["metadata"], folder / "trajectory.h5")
        assert chosen == e["anchors"]
        hashes = {}
        sizes = {}
        for cam in ("ext1", "ext2"):
            needed = (
                {a["query_frame"] for a in chosen}
                if cam == "ext1"
                else {
                    a[k] for a in chosen for k in ("positive_frame", "negative_frame")
                }
            )
            assert len(needed) == (10 if cam == "ext1" else 20)
            cap = cv2.VideoCapture(str(folder / (cam + ".mp4")))
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == n
            i = 0
            saved = set()
            while cap.grab():
                if i in needed:
                    ok, img = cap.retrieve()
                    assert ok and img is not None
                    p = dest / f"{cam}_{i:06d}.png"
                    assert cv2.imwrite(str(p), img)
                    check = cv2.imread(str(p))
                    assert check is not None and check.shape == img.shape
                    rel = str(p.relative_to(DATA))
                    hashes[rel] = sha(p)
                    sizes[rel] = list(img.shape[:2])
                    saved.add(i)
                i += 1
            cap.release()
            assert saved == needed and i == n, (e["uuid"], cam, i, n)
        return {
            "uuid": e["uuid"],
            "image_sha256": hashes,
            "image_shapes_hw": sizes,
            "decoded_frames_per_camera": n,
            "source_files": e["files"],
        }

    audited = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(extract, episodes):
            audited.append(r)
            if len(audited) % 10 == 0:
                print("validated images", len(audited), "/130", flush=True)

    def path(e, cam, t):
        return f"data/droid_balanced/images/{e['uuid']}/{cam}_{t:06d}.png"

    rng = random.Random(plan["selection_seed"])
    groups = []
    coverage = []
    for report in reports:
        es = list(report["selected"])
        assert len(es) == 10
        rng.shuffle(es)
        coverage.append(
            {
                "lab": report["lab"],
                "episodes": 10,
                "queries": 100,
                "distinct_recorded_task_labels": len({e["task_group"] for e in es}),
                "distinct_scenes": len({tuple(e["scene_group"]) for e in es}),
                "task_counts": dict(collections.Counter(e["task_group"] for e in es)),
                "rejected_candidates": report["rejected"],
            }
        )
        for start in (0, 5):
            subset = es[start : start + 5]
            gallery = []
            queries = []
            for e in subset:
                for a in e["anchors"]:
                    gallery.extend(
                        [
                            path(e, "ext2", a["positive_frame"]),
                            path(e, "ext2", a["negative_frame"]),
                        ]
                    )
            rng.shuffle(gallery)
            assert len(gallery) == len(set(gallery)) == 100
            for e in subset:
                for a in e["anchors"]:
                    queries.append(
                        {
                            "query": path(e, "ext1", a["query_frame"]),
                            "positive": path(e, "ext2", a["positive_frame"]),
                            "negative": path(e, "ext2", a["negative_frame"]),
                            "positive_index": gallery.index(
                                path(e, "ext2", a["positive_frame"])
                            ),
                            "negative_index": gallery.index(
                                path(e, "ext2", a["negative_frame"])
                            ),
                            "episode": e["uuid"],
                            "lab": report["lab"],
                            "scene_group": e["scene_group"],
                            "task_group": e["task_group"],
                            "state_evidence": a,
                        }
                    )
            assert len(queries) == 50
            groups.append(
                {
                    "group": len(groups),
                    "lab": report["lab"],
                    "gallery": gallery,
                    "queries": queries,
                }
            )
    hashes = {k: v for e in audited for k, v in e["image_sha256"].items()}
    assert len(hashes) == 3900
    for group in groups:
        for q in group["queries"]:
            assert (
                q["query"] in hashes
                and q["positive"] in hashes
                and q["negative"] in hashes
            )
            assert group["gallery"][q["positive_index"]] == q["positive"]
        assert all(p in hashes for p in group["gallery"])
    manifest = {
        "status": "validated",
        "query_count": 1300,
        "pair_count": 130000,
        "episode_count": 130,
        "image_count": 3900,
        "camera_direction": "ext1_to_ext2",
        "wrist_cameras": False,
        "selection_seed": plan["selection_seed"],
        "selection_uses_model_scores": False,
        "gallery_size": 100,
        "groups": groups,
        "coverage": coverage,
        "source_plan_sha256": sha(OUT / "sampling_plan.json"),
        "label_scope": "Synchronized-frame retrieval with timestamp and robot-motion checks; other frames are not exhaustively labeled for physical-state equivalence. Original raw frame indices are used, with matching camera/state lengths.",
        "positive_rule": "Same frame index; capture difference <=10ms; local +/-1 end-effector motion <=3mm and gripper change <=0.03",
        "negative_rule": "Offsets +/-15,23,30,45; end-effector displacement 2..15cm, or gripper change >=0.15 with displacement <=15cm",
        "task_balance_scope": "Balance normalized recorded task labels among the 100 seeded candidates per lab; these labels are not canonical semantic task classes.",
        "image_sha256": hashes,
        "source_audit": audited,
    }
    (OUT / "retrieval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "status": "validated",
        "episodes": 130,
        "labs": 13,
        "queries": 1300,
        "groups": 26,
        "gallery_candidates_per_group": 100,
        "pairs_per_method": 130000,
        "images": 3900,
        "source_bytes": sum(f["bytes"] for e in episodes for f in e["files"]),
        "manifest_sha256": sha(OUT / "retrieval_manifest.json"),
        "coverage": coverage,
    }
    (OUT / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "VALIDATED", {k: v for k, v in summary.items() if k != "coverage"}, flush=True
    )


if __name__ == "__main__":
    main()
