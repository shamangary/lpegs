"""Score-independent metadata discovery for lab-balanced DROID sampling."""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import random
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path.cwd() / "outputs/droid_balanced"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lab", type=int, default=100)
    args = ap.parse_args()
    d = ROOT / "discovery"
    out = d / "raw_metadata"
    out.mkdir(parents=True, exist_ok=True)
    for filename, remote in [
        ("episode_id_to_path.json", "episode_id_to_path.json"),
        ("language_annotations.json", "droid_language_annotations.json"),
    ]:
        target = d / filename
        if not target.exists():
            with urlopen(
                "https://huggingface.co/KarlP/droid/resolve/main/" + remote, timeout=120
            ) as response:
                raw = response.read()
            json.loads(raw)
            target.write_bytes(raw)
    paths = json.loads((d / "episode_id_to_path.json").read_text())
    ann = json.loads((d / "language_annotations.json").read_text())
    groups = collections.defaultdict(list)
    for uid, path in paths.items():
        if "/success/" in path and uid in ann:
            groups[path.split("/")[0]].append(uid)
    rng = random.Random(20261107)
    selected = []
    for lab, uids in sorted(groups.items()):
        uids = sorted(uids)
        rng.shuffle(uids)
        selected.extend(uids[: args.per_lab])
    (d / "metadata_candidates.json").write_text(
        json.dumps(
            {
                "seed": 20261107,
                "per_lab": args.per_lab,
                "note": "Metadata discovery only; not final evaluation selection",
                "uuids": selected,
            },
            indent=2,
        )
        + "\n"
    )

    def fetch(uid):
        dst = out / (uid + ".json")
        if dst.exists():
            return json.loads(dst.read_text())
        url = (
            "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
            + quote(paths[uid] + "/metadata_" + uid + ".json", safe="/")
        )
        for attempt in range(3):
            try:
                with urlopen(url, timeout=45) as response:
                    raw = response.read()
                m = json.loads(raw)
                assert m["uuid"] == uid
                result = {
                    "uuid": uid,
                    "url": url,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "metadata": m,
                }
                break
            except Exception as exc:
                result = {"uuid": uid, "url": url, "error": str(exc)}
                if getattr(exc, "code", None) == 404:
                    break
                time.sleep(attempt + 1)
        dst.write_text(json.dumps(result, indent=2) + "\n")
        return result

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        for result in pool.map(fetch, selected):
            results.append(result)
            if len(results) % 50 == 0:
                print("metadata", len(results), "/", len(selected), flush=True)
    summary = {}
    for lab in sorted(groups):
        rows = [r for r in results if r["uuid"].startswith(lab + "+")]
        good = [r["metadata"] for r in rows if "metadata" in r]
        scenes = collections.Counter(
            (str(m.get("building")), str(m.get("scene_id")))
            for m in good
            if m.get("scene_id") not in (None, -1)
        )
        summary[lab] = {
            "attempted": len(rows),
            "available": len(good),
            "known_scenes": len(scenes),
            "scenes": [
                {"building": s[0], "scene_id": s[1], "episodes": n}
                for s, n in scenes.items()
            ],
        }
    (d / "metadata_coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
