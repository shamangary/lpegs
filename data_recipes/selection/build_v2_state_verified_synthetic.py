"""Build ManiSkill training and VKITTI2 pairs from source-state annotations."""

import gzip
import hashlib
import json
import random
from pathlib import Path

import h5py
import numpy as np

R = Path.cwd()
V = R / "splits/v2"
O = V / "manifests"
O.mkdir(exist_ok=True)
budgets = json.loads((V / "pair_budgets.json").read_text())
assign = json.loads((V / "previews/preview_group_assignments.json").read_text())
illum = json.loads((V / "illumination_holdout.json").read_text())
rng = random.Random(20261013)


def save(ds, split, rows, evidence):
    pairs = []
    for i, r in enumerate(rows):
        r["id"] = f"{ds}:{split}:{i}"
        for target, label in [(1, 1), (2, 0)]:
            pairs.append(
                {
                    "pair": [r["paths"][0], r["paths"][target]],
                    "label": label,
                    "category": r["category"],
                    "triplet": r["id"],
                }
            )
    if ds == "vkitti2" and split == "train":
        repairs = json.loads((V / "vkitti2_visibility_repair.json").read_text())[
            "repairs"
        ]
        for fix in repairs:
            i = int(fix["id"].rsplit(":", 1)[-1])
            row = rows[i]
            if row["paths"][2] != fix["old_negative"]:
                raise ValueError(f"Cannot apply visibility repair to {row['id']}")
            rel = fix["new_negative"]
            src = raw / Path(rel).relative_to("vkitti2/data")
            dst = R / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(src.resolve())
            row["paths"][2] = rel
            row["state_indices"][2] = int(Path(rel).stem.split("_")[-1])
            row["negative_evidence"] = fix["new_evidence"]
            pairs[2 * i + 1]["pair"][1] = rel
    keys = [tuple(sorted(p["pair"])) for p in pairs]
    assert len(keys) == len(set(keys))
    assert len(pairs) == budgets["datasets"][ds][split]["pairs"]
    if ds == "vkitti2":
        assert all((R / p).exists() for r in rows for p in r["paths"])
    d = {
        "dataset": ds,
        "split": split,
        "status": "source_state_verified_pending_global_audit",
        "seed": 20261013,
        "counts": {"pairs": len(pairs), "triplets": len(rows)},
        "verification": evidence,
        "triplets": rows,
        "pairs": pairs,
    }
    p = O / f"{ds}_{split}.json"
    p.write_text(json.dumps(d, separators=(",", ":")) + "\n")
    print(ds, split, len(pairs), "pairs", flush=True)


# ManiSkill frame names are replayed source state indices; do not accept an offset as a positive.
h5path = R / "maniskill-gc/source/trajectory.h5"
h5 = h5py.File(h5path, "r")
pool = {}
with gzip.open(Path(__file__).with_name("pickcube-candidates.json.gz"), "rt") as stream:
    candidates_by_episode = json.load(stream)
for episode, conditions in candidates_by_episode.items():
    ep = R / "maniskill-gc/data" / episode
    num = int(episode.split("_")[-1])
    group = h5[f"traj_{num}/env_states"]
    cube = np.asarray(group["actors/cube"])
    robot = np.asarray(next(iter(group["articulations"].values())))
    nq = (robot.shape[1] - 13) // 2
    qpos = robot[:, 13 : 13 + nq]
    views = {}
    for name, indices in conditions.items():
        folder = ep / name
        camera, sep, light = name.partition("_light")
        light = "light" + light if sep else "default"
        fs = {i: folder / f"{i:06d}.png" for i in indices if i < len(cube)}
        if fs:
            views[(camera, light)] = fs
    times = sorted({t for fs in views.values() for t in fs})
    neg = {}
    for t in times:
        candidates = []
        for u in times:
            if t == u:
                continue
            dist = float(np.linalg.norm(cube[t, :3] - cube[u, :3]))
            joint = float(np.max(np.abs(qpos[t] - qpos[u])))
            qa, qb = cube[t, 3:7], cube[u, 3:7]
            angle = float(
                2
                * np.arccos(
                    np.clip(
                        abs(np.dot(qa, qb) / (np.linalg.norm(qa) * np.linalg.norm(qb))),
                        0,
                        1,
                    )
                )
            )
            if dist >= 0.005 or joint >= 0.02 or angle >= 0.05:
                candidates.append((u, dist, joint, angle))
        if candidates:
            neg[t] = candidates
    if views and neg:
        pool[ep.name] = (views, neg)
print("ManiSkill eligible source episodes", len(pool), flush=True)
rows = []
used = set()
groups = sorted(pool)
for cat, cnt in budgets["datasets"]["maniskill-gc"]["train"]["by_category"].items():
    need = cnt["positive"]
    done = 0
    tries = 0
    while done < need:
        tries += 1
        if tries > need * 300:
            raise RuntimeError(("ManiSkill insufficient unique pairs", cat, done, need))
        ep = rng.choice(groups)
        views, neg = pool[ep]
        qv = rng.choice(list(views))
        eligible = [
            v
            for v in views
            if (
                v[0] == qv[0] and v[1] != qv[1]
                if cat == "appearance"
                else v[0] != qv[0]
                and (v[1] == qv[1] if cat == "viewpoint" else v[1] != qv[1])
            )
        ]
        if not eligible:
            continue
        pv, nv = rng.choice(eligible), rng.choice(eligible)
        ts = sorted(set(views[qv]) & set(views[pv]) & set(neg))
        if not ts:
            continue
        t = rng.choice(ts)
        ns = [x for x in neg[t] if x[0] in views[nv]]
        if not ns:
            continue
        u, dist, joint, angle = rng.choice(ns)
        paths = [
            str(p.relative_to(R)) for p in [views[qv][t], views[pv][t], views[nv][u]]
        ]
        keys = [tuple(sorted([paths[0], p])) for p in paths[1:]]
        if any(k in used for k in keys):
            continue
        used.update(keys)
        rows.append(
            {
                "category": cat,
                "source_group": ep,
                "paths": paths,
                "state_indices": [t, t, u],
                "negative_evidence": {
                    "cube_translation_m": dist,
                    "joint_position_max_rad": joint,
                    "cube_rotation_rad": angle,
                },
                "conditions": [qv, pv, nv],
            }
        )
        done += 1
save(
    "maniskill-gc",
    "train",
    rows,
    {
        "positive": "Identical source trajectory and state index across render conditions.",
        "negative": "Cube translation >=5mm OR joint position change >=0.02rad OR cube rotation >=0.05rad, from source HDF5.",
        "source_h5": str(h5path.relative_to(R)),
        "source_h5_sha256": hashlib.sha256(h5path.read_bytes()).hexdigest(),
        "source_domain": "Original PickCube trajectory pool; physical validation is separately generated controlled IK replay.",
    },
)
h5.close()

# VKITTI2: compare world-space actor states, not camera-space shifts.
raw = R / "raw/vkitti2"
poses = {}
views = {}
for scene in sorted(raw.glob("Scene*")):
    for light in ["clone", "overcast", "rain", "morning", "sunset", "fog"]:
        pose = scene / light / "pose.txt"
        if not pose.exists():
            continue
        ar = np.genfromtxt(pose, names=True, encoding=None)
        track = {}
        for row in ar:
            if int(row["cameraID"]) != 0:
                continue
            track.setdefault(int(row["frame"]), {})[int(row["trackID"])] = np.array(
                [
                    row[k]
                    for k in [
                        "world_space_X",
                        "world_space_Y",
                        "world_space_Z",
                        "rotation_world_space_y",
                        "rotation_world_space_x",
                        "rotation_world_space_z",
                    ]
                ]
            )
        poses[(scene.name, light)] = track
        for cam in ["Camera_0", "Camera_1"]:
            fs = {
                int(p.stem.split("_")[-1]): p
                for p in (scene / light / "frames/rgb" / cam).glob("*.jpg")
            }
            if fs:
                views[(scene.name, cam, light)] = fs


def state_equal(a, b):
    return a.keys() == b.keys() and all(
        np.allclose(a[k], b[k], atol=1e-4, rtol=0) for k in a
    )


def changed(a, b):
    common = sorted(a.keys() & b.keys())
    for k in common:
        distance = float(np.linalg.norm(a[k][:3] - b[k][:3]))
        rotation = float(
            np.max(
                np.abs(
                    np.arctan2(np.sin(a[k][3:] - b[k][3:]), np.cos(a[k][3:] - b[k][3:]))
                )
            )
        )
        if distance >= 0.05 or rotation >= 0.02:
            return {
                "track_id": k,
                "world_translation_m": distance,
                "world_rotation_max_rad": rotation,
            }
    return None


for split in ["train", "validation"]:
    rows = []
    used = set()
    allowed = [
        k
        for k in views
        if assign["vkitti2"].get(k[0]) == split and k[2] in illum["vkitti2"][split]
    ]
    scenes = sorted({k[0] for k in allowed})
    for cat, cnt in budgets["datasets"]["vkitti2"][split]["by_category"].items():
        done = 0
        tries = 0
        while done < cnt["positive"]:
            tries += 1
            if tries > cnt["positive"] * 500:
                raise RuntimeError(("VK insufficient verified pairs", split, cat, done))
            scene = rng.choice(scenes)
            qv = rng.choice([k for k in allowed if k[0] == scene])
            targets = [
                v
                for v in allowed
                if v[0] == scene
                and (
                    v[1] == qv[1] and v[2] != qv[2]
                    if cat == "appearance"
                    else v[1] != qv[1]
                    and (v[2] == qv[2] if cat == "viewpoint" else v[2] != qv[2])
                )
            ]
            pv, nv = rng.choice(targets), rng.choice(targets)
            qp, pp, np_ = (
                poses[(scene, qv[2])],
                poses[(scene, pv[2])],
                poses[(scene, nv[2])],
            )
            ts = sorted(set(views[qv]) & set(views[pv]) & set(qp) & set(pp))
            if not ts:
                continue
            t = rng.choice(ts)
            if not state_equal(qp[t], pp[t]):
                continue
            ns = sorted(set(views[nv]) & set(np_) - {t})
            if not ns:
                continue
            u = rng.choice(ns)
            evidence = changed(qp[t], np_[u])
            if not evidence:
                continue
            sources = [views[qv][t], views[pv][t], views[nv][u]]
            paths = [str(Path("vkitti2/data") / p.relative_to(raw)) for p in sources]
            keys = [tuple(sorted([paths[0], p])) for p in paths[1:]]
            if any(k in used for k in keys):
                continue
            for src, rel in zip(sources, paths):
                dst = R / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.symlink_to(src.resolve())
            used.update(keys)
            rows.append(
                {
                    "category": cat,
                    "source_group": scene,
                    "paths": paths,
                    "state_indices": [t, t, u],
                    "negative_evidence": evidence,
                    "conditions": [qv, pv, nv],
                }
            )
            done += 1
    save(
        "vkitti2",
        split,
        rows,
        {
            "positive": "Same frame; all annotated visible camera-0 actor IDs and world poses equal across conditions within 1e-4. Cross-camera observations share simulator frame.",
            "negative": "At least one shared tracked actor changes world translation >=5cm or rotation >=0.02rad. Camera motion alone never qualifies.",
            "source_gt_root": str(raw),
            "limitation": "Actor annotations describe visible tracked vehicles; not a proof of every unannotated object state.",
        },
    )
