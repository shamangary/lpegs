"""Replay the paper's selected PickCube images or controlled physical-room cases."""

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def train(args):
    from pickcube import _render_episode

    jobs = load(HERE / "train-jobs.json.gz")
    for name, expected in {
        "trajectory.h5": "03ca60546541a7f18321d9d32721f0254bc75217828c0cadacd217d0c014576a",
        "trajectory.json": "16e403cb77bfbdda28c243b96eb90adbae1c0edf42854283be57ee47076a2e90",
    }.items():
        if hashlib.sha256((args.inputs / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expected the original PickCube-v1 motionplanning {name}")
    hashes = load(HERE.parent / "source/image-sha256.json.gz")["maniskill-gc"]
    for job in jobs:
        if args.episode is not None and job["episode_id"] != args.episode:
            continue
        job.update(
            trajectory_h5=str(args.inputs / "trajectory.h5"),
            trajectory_metadata=str(args.inputs / "trajectory.json"),
            asset_root=str(args.output / "maniskill-gc"),
            render_root=str(args.output / "maniskill-gc/data"),
            background_panorama=str(HERE / "backgrounds" / job["background_panorama"]),
        )
        report = _render_episode(job)
        mismatches = []
        for condition, indices in job["states_by_condition"].items():
            for i in indices:
                rel = f"maniskill-gc/data/episode_{job['episode_id']:06d}/{condition}/{i:06d}.png"
                if (
                    hashlib.sha256((args.output / rel).read_bytes()).hexdigest()
                    != hashes[rel]
                ):
                    mismatches.append(rel)
        if mismatches:
            print(
                f"{len(mismatches)} PNGs differ from the release in episode {job['episode_id']}. First: {mismatches[0]}",
                file=sys.stderr,
            )
            if args.require_exact_pngs:
                raise ValueError("PickCube render checksum mismatch")
        report["checksum_mismatches"] = len(mismatches)
        print(report, flush=True)


def validation(args):
    cases = load(HERE / "validation-cases.json.gz")
    triplets = load(HERE.parent / "source/maniskill-gc-validation.json.gz")["triplets"]
    hashes = load(HERE.parent / "source/image-sha256.json.gz")["maniskill-gc"]
    groups = defaultdict(dict)
    for row in triplets:
        case, category = row["source_group"], row["category"]
        if args.case is None or args.case == case:
            groups[case, category][row["state_indices"][0]] = row["paths"]
    for (case, category), states in groups.items():
        settings = cases[case]
        with TemporaryDirectory() as temp:
            work = Path(temp)
            with zipfile.ZipFile(HERE / "validation-states.zip") as archive:
                state = archive.read(case + "/simulated_states.pt")
                if hashlib.sha256(state).hexdigest() != settings["snapshot_sha256"]:
                    raise ValueError(f"Invalid paper state snapshot for {case}")
                (work / "simulated_states.pt").write_bytes(state)
                (work / "physics_report.json").write_bytes(
                    archive.read(case + "/physics_report.json")
                )
            cmd = [
                sys.executable,
                str(HERE / "physical_room.py"),
                "--output",
                temp,
                "--sequence",
                "--variant",
                "--observation-change",
                category,
                "--clean-background",
                "--material-overrides",
                str(args.materials),
                "--lighting",
                "three_distinct",
            ]
            for key in (
                "object_id",
                "seed",
                "robot",
                "table",
                "room",
                "lighting_permutation",
            ):
                cmd.extend(["--" + key.replace("_", "-"), str(settings[key])])
            for index in sorted(states):
                cmd.extend(["--frame-index", str(index)])
            subprocess.run(cmd, check=True)
            for frame in json.loads((work / "sequence.json").read_text())["frames"]:
                for src, rel in zip(frame["paths"], states[frame["t"]], strict=True):
                    if (
                        hashlib.sha256(Path(src).read_bytes()).hexdigest()
                        != hashes[rel]
                    ):
                        raise ValueError(
                            f"Rendered image differs from the paper release: {rel}"
                        )
                    target = args.output / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        if target.read_bytes() != Path(src).read_bytes():
                            raise ValueError(f"Existing image differs: {rel}")
                    else:
                        shutil.copyfile(src, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="split", required=True)
    p = sub.add_parser("train")
    p.add_argument(
        "inputs",
        type=Path,
        help="Directory containing the upstream trajectory.h5 and trajectory.json",
    )
    p.add_argument("output", type=Path)
    p.add_argument(
        "--require-exact-pngs",
        action="store_true",
        help="Stop on a renderer-dependent pixel difference",
    )
    p.add_argument(
        "--episode",
        type=int,
        choices=[j["episode_id"] for j in load(HERE / "train-jobs.json.gz")],
    )
    v = sub.add_parser("validation")
    v.add_argument(
        "materials",
        type=Path,
        help="Original physical-room material overrides directory",
    )
    v.add_argument("output", type=Path)
    v.add_argument("--case", choices=load(HERE / "validation-cases.json.gz"))
    args = parser.parse_args()
    (train if args.split == "train" else validation)(args)
