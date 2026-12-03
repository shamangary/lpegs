"""Fetch source metadata for split-eligible real lighting replays, resumably."""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote

ROOT = Path.cwd()
V2 = ROOT / "splits/v2"
BASE = "https://cloudgripper.eecs.kth.se:8443/dataset/robolight/"


def main(all_conditions=False):
    coverage = json.loads((V2 / "robolight_release_coverage.json").read_text())
    assert coverage["complete"] and coverage["errors"] == 0
    assignments = json.loads(
        (V2 / "previews/preview_group_assignments.json").read_text()
    )["robolight"]
    lighting = json.loads((V2 / "illumination_holdout.json").read_text())["robolight"]
    jobs = []
    for row in coverage["episodes"]:
        task, condition, _, episode = row["episode_path"].strip("/").split("/")
        split = assignments.get(task + ":" + episode)
        if split is None and not all_conditions:
            continue
        allowed = lighting[task].get(
            split, lighting[task].get(str(split) + "_real", [])
        )
        suffix = unquote(condition)[len(task) + 1 :]
        if suffix not in allowed and not all_conditions:
            continue
        for name in ("state_action.json", "episode_info.json"):
            jobs.append(
                {
                    "url_path": row["episode_path"] + name,
                    "split": split,
                    "source_group": task + ":" + episode,
                    "condition": unquote(condition),
                }
            )

    def fetch(job):
        path = ROOT / "data/robolight_sync_audit" / unquote(job["url_path"])
        try:
            if not path.exists():
                with urllib.request.urlopen(
                    BASE + job["url_path"], timeout=60
                ) as response:
                    raw = response.read()
                json.loads(raw)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".download")
                tmp.write_bytes(raw)
                tmp.replace(path)
            data = json.loads(path.read_text())
            if path.name == "state_action.json":
                assert isinstance(data, list) and data
                assert len({r["state_index"] for r in data}) == len(data)
            return {
                **job,
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
            }
        except Exception as error:
            return {**job, "error": repr(error)}

    rows = []

    def save():
        result = {
            "updated_unix": time.time(),
            "total_files": len(jobs),
            "checked_files": len(rows),
            "errors": sum("error" in r for r in rows),
            "complete": len(rows) == len(jobs),
            "files": rows,
            "all_conditions": all_conditions,
            "scope": "Downloaded metadata only; source_group and split fields are provisional episode-index assignments, not verified canonical identities",
        }
        path = V2 / "robolight_metadata_download.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(path)
        print({k: v for k, v in result.items() if k != "files"}, flush=True)

    save()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(fetch, j) for j in jobs]):
            rows.append(future.result())
            if len(rows) % 100 == 0:
                save()
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all-conditions", action="store_true")
    main(parser.parse_args().all_conditions)
