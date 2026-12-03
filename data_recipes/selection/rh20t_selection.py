"""Select score-independent RH20T anchors from original RGB and robot state.

Only original per-camera timestamp matches are used for anchor/target states.
The small local-stability window uses linear interpolation at its boundaries,
with no extrapolation and a 200 ms maximum bracketing gap. All state samples
inside the window are also checked. This script never reads model predictions.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np


class IneligibleEpisode(ValueError):
    """A well-formed episode cannot supply the fixed motion criteria."""


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    path = Path(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return json.load(f)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class StateUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy._core.multiarray", "scalar"): np.core.multiarray.scalar,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Forbidden state global: {module}.{name}")
        return allowed[module, name]


def load_dict(path):
    """Read original scalar object NPY files without general pickle execution."""
    with Path(path).open("rb") as f:
        version = np.lib.format.read_magic(f)
        shape, _, dtype = np.lib.format._read_array_header(f, version)
        if shape != () or not dtype.hasobject:
            raise ValueError(f"Expected scalar-object NPY dictionary: {path}")
        value = StateUnpickler(f).load()
    if not isinstance(value, np.ndarray) or value.shape != ():
        raise ValueError("Invalid object NPY payload")
    value = value.item()
    if not isinstance(value, dict):
        raise ValueError("Expected state dictionary")
    return value


def nearest(times, stamp, tolerance):
    i = int(np.searchsorted(times, stamp))
    choices = [j for j in (i - 1, i) if 0 <= j < len(times)]
    if not choices:
        return None
    j = min(choices, key=lambda k: (abs(int(times[k]) - stamp), k))
    return j if abs(int(times[j]) - stamp) <= tolerance else None


def boundary_value(times, values, stamp, maximum_gap=200):
    i = int(np.searchsorted(times, stamp))
    if i < len(times) and times[i] == stamp:
        return values[i]
    if i == 0 or i == len(times) or times[i] - times[i - 1] > maximum_gap:
        return None
    fraction = (stamp - times[i - 1]) / (times[i] - times[i - 1])
    return values[i - 1] * (1 - fraction) + values[i] * fraction


def local_change(times, values, i, window=100):
    start, end = int(times[i]) - window, int(times[i]) + window
    lo, hi = boundary_value(times, values, start), boundary_value(times, values, end)
    if lo is None or hi is None:
        return None
    between = values[(times >= start) & (times <= end)]
    samples = np.vstack([lo, between, hi])
    if not np.isfinite(samples).all() or not np.isfinite(values[i]).all():
        return None
    xyz = float(np.max(np.linalg.norm(samples[:, :3] - values[i, :3], axis=1)))
    grip = float(np.max(np.abs(samples[:, 3] - values[i, 3])))
    return xyz, grip


def camera_state(tcp_rows, grip_rows, rgb_path, maximum_width_mm):
    try:
        rgb = np.load(rgb_path, allow_pickle=False)
    except ValueError:
        rgb = load_dict(rgb_path)["color"]
    original_times = np.asarray(rgb)
    if original_times.ndim != 1 or not np.isfinite(original_times).all():
        raise ValueError("Expected a numeric RGB timestamp vector")
    times = np.asarray(original_times, dtype=np.int64)
    if not np.array_equal(times, original_times):
        raise ValueError("RGB timestamps must contain exact integer milliseconds")
    if times.ndim != 1 or len(times) < 3 or not np.all(np.diff(times) > 0):
        raise ValueError("RGB timestamps must be strictly increasing")
    tcp = {
        int(r["timestamp"]): np.asarray(r["tcp"], dtype=np.float64) for r in tcp_rows
    }
    if len(tcp) != len(tcp_rows):
        raise ValueError("Duplicate TCP timestamps")
    grip = {int(t): r for t, r in grip_rows.items()}
    values = np.full((len(times), 4), np.nan)
    exact = np.zeros(len(times), bool)
    raw_widths, all_finite_widths = [], []
    for i, stamp in enumerate(times):
        if int(stamp) not in tcp or int(stamp) not in grip:
            continue
        raw_position = tcp[int(stamp)]
        if raw_position.ndim != 1 or raw_position.size < 3:
            continue
        position = raw_position[:3]
        info = grip[int(stamp)].get("gripper_info")
        if info is None or len(info) == 0:
            continue
        width = float(info[0])
        if np.isfinite(width):
            all_finite_widths.append(width)
        # Original transformed/gripper.npy uses measured width in millimetres.
        # Do not apply the raw-command preprocessors to already transformed data.
        if (
            position.shape != (3,)
            or not np.isfinite(position).all()
            or np.max(np.abs(position)) > 10
            or not np.isfinite(width)
            or width < -0.5
            or width > maximum_width_mm * 1.1
        ):
            continue
        values[i] = [*position, width / maximum_width_mm]
        exact[i] = True
        raw_widths.append(width)
    local = [
        local_change(times, values, i) if exact[i] else None for i in range(len(times))
    ]
    return dict(
        times=times,
        values=values,
        exact=exact,
        local=local,
        audit=dict(
            frames=len(times),
            exact_valid_state_frames=int(exact.sum()),
            missing_or_invalid_frames=int((~exact).sum()),
            measured_width_mm_range=[min(raw_widths), max(raw_widths)]
            if raw_widths
            else None,
            measured_width_mm_range_all_finite=[
                min(all_finite_widths),
                max(all_finite_widths),
            ]
            if all_finite_widths
            else None,
            gripper_validity_bounds_mm=[-0.5, maximum_width_mm * 1.1],
            gripper_normalization_denominator_mm=maximum_width_mm,
        ),
    )


def pair_anchors(query, target, identifier, seed):
    qt, tt = query["times"], target["times"]
    qv, tv = query["values"], target["values"]
    rows = []
    used = set()
    counts = dict(
        query_frames=len(qt),
        stable_queries=0,
        synchronized_stable_positives=0,
        eligible_before_unique_target_filter=0,
    )
    for i, stamp in enumerate(qt):
        qlocal = query["local"][i]
        if qlocal is None or qlocal[0] > 0.003 or qlocal[1] > 0.03:
            continue
        counts["stable_queries"] += 1
        j = nearest(tt, int(stamp), 50)
        if j is None or not target["exact"][j]:
            continue
        plocal = target["local"][j]
        pd = float(np.linalg.norm(qv[i, :3] - tv[j, :3]))
        pg = float(abs(qv[i, 3] - tv[j, 3]))
        if (
            plocal is None
            or plocal[0] > 0.003
            or plocal[1] > 0.03
            or pd > 0.003
            or pg > 0.03
        ):
            continue
        counts["synchronized_stable_positives"] += 1
        choices = []
        for offset in (-2000, -500, 500, 2000):
            k = nearest(tt, int(stamp) + offset, 200)
            if k is None or k == j or not target["exact"][k]:
                continue
            displacement = float(np.linalg.norm(qv[i, :3] - tv[k, :3]))
            gripper = float(abs(qv[i, 3] - tv[k, 3]))
            if 0.02 <= displacement <= 0.15 or (
                gripper >= 0.15 and displacement <= 0.15
            ):
                choices.append((k, offset, displacement, gripper))
        if not choices:
            continue
        counts["eligible_before_unique_target_filter"] += 1
        if j in used:
            continue
        choices.sort(
            key=lambda r: hashlib.sha256(
                f"{seed}|{identifier}|{stamp}|{r[1]}".encode()
            ).hexdigest()
        )
        chosen = next((r for r in choices if r[0] not in used), None)
        if chosen is None:
            continue
        k, offset, displacement, gripper = chosen
        used.update((j, k))
        rows.append(
            dict(
                query_frame=i,
                positive_frame=j,
                negative_frame=k,
                query_timestamp_ms=int(stamp),
                positive_timestamp_ms=int(tt[j]),
                negative_timestamp_ms=int(tt[k]),
                state_evidence=dict(
                    capture_difference_ms=abs(int(stamp) - int(tt[j])),
                    capture_translation_m=pd,
                    capture_normalized_gripper_change=pg,
                    query_local_translation_m=qlocal[0],
                    query_local_normalized_gripper_change=qlocal[1],
                    positive_local_translation_m=plocal[0],
                    positive_local_normalized_gripper_change=plocal[1],
                    negative_translation_m=displacement,
                    negative_normalized_gripper_change=gripper,
                    requested_offset_seconds=offset / 1000,
                    actual_offset_ms=int(tt[k]) - int(stamp),
                    offset_error_ms=abs(int(tt[k]) - int(stamp) - offset),
                ),
            )
        )
    counts["eligible_unique_target_pairs"] = len(rows)
    if len(rows) < 10:
        return [], counts
    selected = [rows[i] for i in np.linspace(0, len(rows) - 1, 10).round().astype(int)]
    assert len({r["query_frame"] for r in selected}) == 10
    assert (
        len({r[k] for r in selected for k in ("positive_frame", "negative_frame")})
        == 20
    )
    omitted = min(
        range(10),
        key=lambda i: hashlib.sha256(
            f"{seed}|omit|{identifier}|{selected[i]['query_timestamp_ms']}".encode()
        ).hexdigest(),
    )
    for i, row in enumerate(selected):
        row["anchor_index"] = i
        row["score_query"] = i != omitted
    return selected, counts


def episode_selection(episode, config, state_root, rgb_root, seed):
    folder = episode["folder"]
    tcp_path = state_root / folder / "transformed/tcp_base.npy"
    grip_path = state_root / folder / "transformed/gripper.npy"
    tcp, grip = load_dict(tcp_path), load_dict(grip_path)
    cameras = [
        c for c in episode["selected_external_cameras"] if c in tcp and c in grip
    ]
    streams, source_hashes, camera_audit = {}, {}, {}
    source_hashes[str(tcp_path)] = sha(tcp_path)
    source_hashes[str(grip_path)] = sha(grip_path)
    for camera in cameras:
        path = rgb_root / folder / f"cam_{camera}/timestamps.npy"
        stream = camera_state(tcp[camera], grip[camera], path, config["gripper_max_mm"])
        streams[camera] = stream
        camera_audit[camera] = stream["audit"]
        source_hashes[str(path)] = sha(path)
    pairs = sorted(
        itertools.permutations(cameras, 2),
        key=lambda c: hashlib.sha256(
            f"{seed}|{folder}|camera:{c[0]}:{c[1]}".encode()
        ).hexdigest(),
    )
    attempts = []
    for ca, cb in pairs:
        anchors, counts = pair_anchors(
            streams[ca], streams[cb], f"{folder}/{ca}/{cb}", seed
        )
        attempts.append(dict(query_camera=ca, target_camera=cb, **counts))
        if len(anchors) == 10:
            return dict(
                folder=folder,
                cfg=episode["cfg"],
                task_id=episode["task_id"],
                user_id=episode["user_id"],
                scene_id=episode["scene_id"],
                query_camera=ca,
                target_camera=cb,
                anchors=anchors,
                source_sha256=source_hashes,
                state_units=dict(
                    position="metres (original transformed TCP base coordinates)",
                    measured_gripper_width="millimetres",
                    gripper_max_mm=config["gripper_max_mm"],
                ),
                camera_audit=camera_audit,
                camera_attempts=attempts,
            )
    raise IneligibleEpisode(
        "Fewer than ten eligible unique anchors for every camera pair: "
        + json.dumps(attempts)
    )


from collections import Counter

SEED = "lpegs-rh20t-droid-scale-20261111"


def stable_key(value):
    return hashlib.sha256((SEED + "|" + value).encode()).hexdigest()


def serial(value):
    return value if value.startswith("cam_") else "cam_" + value


def frame_path(episode, camera, index):
    return f"images/cfg{episode['cfg']}/{episode['folder']}/{serial(camera)}/{index:06d}.jpg"


def build_group(block, episodes):
    """Select nine query anchors while retaining all twenty target frames."""
    if len(episodes) != 5 or len({e["folder"] for e in episodes}) != 5:
        raise ValueError("Each gallery needs five distinct episodes")
    gallery_info = {}
    queries = []
    for e in episodes:
        anchors = e["anchors"]
        if len(anchors) != 10:
            raise ValueError("Ten anchors required")
        omit = min(
            range(10),
            key=lambda i: stable_key(f"omit|{e['folder']}|{anchors[i]['query_frame']}"),
        )
        target_frames = [
            a[name + "_frame"] for a in anchors for name in ("positive", "negative")
        ]
        if (
            len(set(target_frames)) != 20
            or len({a["query_frame"] for a in anchors}) != 10
        ):
            raise ValueError("Duplicate gallery or query frames")
        for a in anchors:
            for name in ("positive", "negative"):
                rel = frame_path(e, e["target_camera"], a[name + "_frame"])
                if rel in gallery_info:
                    raise ValueError("Duplicate gallery image")
                gallery_info[rel] = e
        for i, a in enumerate(anchors):
            if i == omit:
                continue
            queries.append(
                dict(
                    query=frame_path(e, e["query_camera"], a["query_frame"]),
                    positive=frame_path(e, e["target_camera"], a["positive_frame"]),
                    negative=frame_path(e, e["target_camera"], a["negative_frame"]),
                    episode=e["folder"],
                    task=f"task_{int(e['task_id']):04d}",
                    cfg=e["cfg"],
                    query_camera=serial(e["query_camera"]),
                    target_camera=serial(e["target_camera"]),
                    state_evidence=a.get("state_evidence", {}),
                )
            )
    gallery = sorted(
        gallery_info, key=lambda p: stable_key(f"gallery|{block['id']}|{p}")
    )
    indices = {p: i for i, p in enumerate(gallery)}
    for q in queries:
        q["positive_index"], q["negative_index"] = (
            indices[q["positive"]],
            indices[q["negative"]],
        )
    group = dict(
        id=block["id"],
        cfg=block["cfg"],
        tasks=block["tasks"],
        gallery=gallery,
        gallery_episodes=[gallery_info[p]["folder"] for p in gallery],
        gallery_tasks=[f"task_{int(gallery_info[p]['task_id']):04d}" for p in gallery],
        queries=queries,
    )
    if len(gallery) != 100 or len(queries) != 45:
        raise ValueError("Expected 100 gallery candidates and 45 queries")
    if set(Counter(q["episode"] for q in queries).values()) != {9}:
        raise ValueError("Expected nine queries per episode")
    for q in queries:
        if sum(e == q["episode"] for e in group["gallery_episodes"]) != 20:
            raise ValueError("Expected 19 same-episode and 80 other-episode negatives")
    return group


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check one released RH20T block against original robot telemetry."
    )
    parser.add_argument("group", help="Released block ID, e.g. cfg1/round0/block0")
    parser.add_argument("state", type=Path, help="Parent of EPISODE/transformed/")
    parser.add_argument("timestamps", type=Path, help="Parent of cfgN/EPISODE/cam_ID/")
    parser.add_argument("--seed", default=SEED, help="Anchor-selection seed")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    metadata = read(here / "rh20t-episodes.json.gz")
    groups = read(here.parent / "retrieval/rh20t-groups.json.gz")
    frozen = next((g for g in groups if g["group"] == args.group), None)
    if frozen is None:
        parser.error("Unknown released block ID")
    episodes = []
    for name in dict.fromkeys(q["episode"] for q in frozen["queries"]):
        episode = metadata["episodes"][name]
        cfg = episode["cfg"]
        config = {"gripper_max_mm": metadata["gripper_max_mm"][str(cfg)]}
        episodes.append(
            episode_selection(
                episode, config, args.state, args.timestamps / f"cfg{cfg}", args.seed
            )
        )
    block = {"cfg": cfg, "id": args.group, "tasks": [e["task_id"] for e in episodes]}
    recovered = build_group(block, episodes)
    queries = [{k: q[k] for k in frozen["queries"][0]} for q in recovered["queries"]]
    if queries != frozen["queries"] or recovered["gallery"] != frozen["candidates"]:
        raise ValueError(
            "Recomputed anchors or gallery order differ from the frozen block"
        )
    print(f"Verified {args.group}, {len(queries)} queries")
