"""Find fixed-ego candidates; deliberately does not assign negative labels."""

import json
import math
import tarfile
from pathlib import Path

ROOT = Path.cwd()


def main():
    reports = []
    for town in ("Town01", "Town04", "Town06", "Town10"):
        archive = ROOT / f"raw/laia/archives/D037_{town}_R01_CB.tar.gz"
        rows = []
        with tarfile.open(archive, "r|gz") as stream:
            for member in stream:
                if member.isfile() and member.name.endswith(".json"):
                    row = json.load(stream.extractfile(member))
                    row["frame"] = int(Path(member.name).stem.split("_")[-1])
                    rows.append(row)
        rows.sort(key=lambda r: r["frame"])
        segments, current = [], []

        def flush():
            if len(current) >= 2:
                segments.append(
                    {
                        "frames": [r["frame"] for r in current],
                        "ego_position": current[0]["ego_position"],
                    }
                )

        for row in rows:
            stopped = (
                abs(row["speed"]) < 0.01
                and max(abs(x) for x in row["gyroscope"]) < 0.001
            )
            same = (
                not current
                or math.dist(row["ego_position"], current[0]["ego_position"]) < 0.001
            )
            if not stopped or not same:
                flush()
                current = []
            if stopped:
                current.append(row)
        flush()
        reports.append(
            {
                "town": town,
                "source_records": len(rows),
                "stationary_segments": segments,
                "candidate_pairs_before_visual_check": sum(
                    len(s["frames"]) * (len(s["frames"]) - 1) // 2 for s in segments
                ),
            }
        )
    result = {
        "status": "unlabelled_candidates",
        "reports": reports,
        "thresholds": {
            "speed": 0.01,
            "gyroscope_max": 0.001,
            "position_distance": 0.001,
        },
        "limitations": "Source units retained. Fixed ego does not prove changed actor state. Background registration and visible actor-change verification are required.",
    }
    path = ROOT / "splits/v2/carla_stationary_segments.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    for r in reports:
        print(
            r["town"],
            len(r["stationary_segments"]),
            "segments;",
            r["candidate_pairs_before_visual_check"],
            "unlabelled candidate pairs",
        )


if __name__ == "__main__":
    main()
