"""Physics-stepped, unscored development examples with textured YCB targets."""

import copy
import json
from pathlib import Path

import click
import numpy as np
from PIL import Image


@click.command()
@click.option(
    "--robot",
    default="xarm6_robotiq",
    type=click.Choice(["xarm6_robotiq", "so100", "panda"]),
)
@click.option("--object-id", default="009_gelatin_box")
@click.option("--seed", default=20, type=int)
@click.option(
    "--room-visual", type=click.Path(exists=True, path_type=Path), default=None
)
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--sequence", is_flag=True, help="Render every simulated control step.")
@click.option(
    "--variant", is_flag=True, help="Seeded pose, camera and light variation."
)
@click.option("--render-stride", default=1, type=click.IntRange(1, 20))
@click.option(
    "--room",
    default="replica",
    type=click.Choice(["replica", "kitchen", "living", "bedroom"]),
)
@click.option(
    "--table", default="standard", type=click.Choice(["standard", "cafe", "round"])
)
@click.option(
    "--room-scene",
    default=None,
    help="Explicit iTHOR FloorPlan scene for held-out environments.",
)
@click.option(
    "--lighting", type=click.Choice(["original", "three_distinct"]), default="original"
)
@click.option("--lighting-permutation", type=click.IntRange(0, 5), default=0)
@click.option(
    "--observation-change",
    type=click.Choice(["mixed", "appearance", "viewpoint"]),
    default="mixed",
)
@click.option(
    "--frame-index",
    multiple=True,
    type=click.IntRange(min=0),
    help="Replay only these saved simulation state indices.",
)
@click.option(
    "--material-overrides", type=click.Path(exists=True, path_type=Path), default=None
)
@click.option(
    "--clean-background",
    is_flag=True,
    help="Remove loose imported kitchen clutter while retaining fixtures.",
)
def main(
    robot,
    object_id,
    seed,
    room_visual,
    output,
    sequence,
    variant,
    render_stride,
    room,
    table,
    room_scene,
    lighting,
    lighting_permutation,
    observation_change,
    frame_index,
    material_overrides,
    clean_background,
):
    if room_scene is not None:
        import re

        if room == "replica" or not re.fullmatch(r"FloorPlan\d+_physics", room_scene):
            raise click.BadParameter(
                "Use an iTHOR FloorPlan<number>_physics scene with kitchen, living, or bedroom.",
                param_hint="--room-scene",
            )
    import gymnasium as gym
    import mani_skill
    import sapien
    import torch
    from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
    from mani_skill.envs.utils.system import backend
    from mani_skill.examples.motionplanning.base_motionplanner.utils import (
        compute_grasp_info_by_obb,
        get_actor_obb,
    )
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.building import actors
    from mani_skill.utils.building.actor_builder import ActorBuilder
    from mani_skill.utils.building.actors.ycb import get_ycb_builder
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.scene_builder.replicacad.scene_builder import (
        ReplicaCADSceneBuilder,
    )
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs import Pose
    from transforms3d.euler import euler2quat

    backend.render_backend_name_mapping["physical_lavapipe"] = "pci:0"
    db = json.loads(
        (mani_skill.ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json").read_text()
    )
    scene_revision = "supported_props_v4" if variant else "supported_props_v3"
    if room != "replica":
        scene_revision += "_" + room
    if room_scene is not None:
        scene_revision += "_" + room_scene
    if table != "standard":
        scene_revision += "_" + table
    rng = np.random.default_rng(seed)
    variation = (
        {
            "target_xy_offset": rng.uniform(-0.025, 0.025, 2).tolist(),
            "target_yaw": float(rng.uniform(-0.20, 0.20)),
            "negative_y_offset": float(rng.uniform(0.09, 0.13)),
            "camera_offsets": rng.uniform(
                [-0.06, -0.06, -0.03], [0.06, 0.06, 0.08], (2, 3)
            ).tolist(),
            "light_phase": float(rng.uniform(-0.6, 0.6)),
            "light_radius": float(rng.uniform(0.45, 0.95)),
            "light_height": float(rng.uniform(0.95, 1.4)),
            "light_sweep": float(rng.uniform(0.35, 0.85)),
            "query_light": (
                np.array([5.0, 3.6, 2.4]) * rng.uniform(0.8, 1.2, 3)
            ).tolist(),
            "target_light": (
                np.array([3.0, 3.8, 5.0]) * rng.uniform(0.8, 1.2, 3)
            ).tolist(),
        }
        if variant
        else None
    )
    # Keep lighting randomization independent of the physical scene RNG.
    import itertools

    light_profiles = [
        {
            "name": "amber_low_side",
            "color": [8.0, 3.0, 0.65],
            "radius": 1.05,
            "height": 0.60,
            "phase": -1.9,
            "sweep": 0.8,
            "ambient": [0.055, 0.035, 0.025],
        },
        {
            "name": "rose_overhead",
            "color": [6.0, 1.8, 3.6],
            "radius": 0.45,
            "height": 1.20,
            "phase": 0.3,
            "sweep": -0.65,
            "ambient": [0.10, 0.065, 0.085],
        },
        {
            "name": "cyan_oblique",
            "color": [1.0, 5.5, 7.0],
            "radius": 1.30,
            "height": 1.00,
            "phase": 3.4,
            "sweep": 0.55,
            "ambient": [0.025, 0.045, 0.055],
        },
    ]
    if material_overrides:
        for profile, color in zip(
            light_profiles, [[7, 4, 1.8], [5.5, 2.8, 4], [2.5, 5, 6.5]], strict=True
        ):
            profile["color"] = color
    assignment = list(itertools.permutations(range(3)))[lighting_permutation]
    output.mkdir(parents=True, exist_ok=True)
    if room_visual is None:
        cleaned_stage = (
            mani_skill.ASSET_DIR
            / "scene_datasets/replica_cad_dataset/stages/frl_apartment_stage_deduplicated.glb"
        )
        if cleaned_stage.exists():
            room_visual = cleaned_stage
    (output / "render_settings.json").write_text(
        json.dumps(
            {
                "room_visual": str(room_visual) if room_visual else "original",
                "camera_near": 0.1,
                "camera_far": 30,
                "native_resolution": [1024, 1024],
                "shadows": True,
                "clean_background": clean_background,
                "material_overrides": str(material_overrides)
                if material_overrides
                else None,
                "lighting": lighting,
                "observation_change": observation_change,
                "lighting_profiles": light_profiles
                if lighting == "three_distinct"
                else None,
                "lighting_assignment_query_positive_negative": assignment
                if lighting == "three_distinct"
                else None,
                "variation": variation,
                "seed": seed,
                "room": room,
                "room_scene": room_scene,
                "table": table,
                "robot": robot,
                "collision_geometry": "original",
            },
            indent=2,
        )
    )

    @register_env("PhysicalYCBExample-v1", max_episode_steps=2000)
    class Example(PickCubeEnv):
        @property
        def _default_sensor_configs(self):
            return []

        @property
        def _default_human_render_camera_configs(self):
            return CameraConfig(
                "render_camera",
                sapien_utils.look_at([0.8, -0.8, 0.75], [-0.2, 0, 0.15]),
                1024,
                1024,
                1.0,
                0.1,
                30,
            )

        def _load_lighting(self, options):
            self.scene.set_ambient_light([0.12, 0.12, 0.12])
            key_entity = sapien.Entity()
            key_entity.name = "moving_indoor_key"
            self.indoor_key = sapien.render.RenderPointLightComponent()
            self.indoor_key.color = [5, 4, 3]
            self.indoor_key.shadow = True
            self.indoor_key.shadow_map_size = 2048
            self.indoor_key.shadow_near = 0.05
            self.indoor_key.shadow_far = 10
            key_entity.add_component(self.indoor_key)
            key_entity.pose = sapien.Pose([0, -0.5, 1.5])
            self.scene.sub_scenes[0].add_entity(key_entity)
            self.key_light = self.scene.add_directional_light(
                [0.5, 0.5, -1],
                [2.4, 2.1, 1.7]
                if lighting == "original"
                else ([0.55, 0.50, 0.45] if material_overrides else [0, 0, 0]),
                shadow=True,
                shadow_map_size=2048,
            )
            self.scene.add_directional_light(
                [-1, 0.2, -0.5],
                [0.25, 0.3, 0.4] if lighting == "original" else [0, 0, 0],
                shadow=False,
            )

        def _load_scene(self, options):
            room_shift = sapien.Pose([0, 0, -0.9196429])
            room_index = seed % 6
            if room == "replica":
                self.room = ReplicaCADSceneBuilder(self)
            else:
                import trimesh
                from mani_skill.utils.scene_builder.ai2thor.variants import (
                    iTHORSceneBuilder,
                )

                scene_name = (
                    room_scene
                    or {
                        "kitchen": "FloorPlan1_physics",
                        "living": "FloorPlan201_physics",
                        "bedroom": "FloorPlan301_physics",
                    }[room]
                )
                self.room = iTHORSceneBuilder(self)
                room_index = next(
                    i
                    for i, c in enumerate(self.room.build_configs)
                    if Path(c.config_file).name == scene_name + ".scene_instance.json"
                )
                mesh_path = (
                    mani_skill.ASSET_DIR
                    / "scene_datasets/ai2thor/ai2thor-hab/assets/stages/iTHOR"
                    / (scene_name + ".glb")
                )
                bounds = trimesh.load(mesh_path).bounds
                center = bounds.mean(axis=0)
                room_shift = sapien.Pose(
                    [-float(center[0]), float(center[2]), -0.9196429]
                )
            original_visual = ActorBuilder.add_visual_from_file

            def room_visual_override(builder, filename, *args, **kwargs):
                if (
                    room_visual is not None
                    and Path(filename).name == "frl_apartment_stage.glb"
                ):
                    filename = str(room_visual)
                fixed = Path(filename).parent / "_sapien_fixed" / Path(filename).name
                if fixed.exists():
                    filename = str(fixed)
                if material_overrides is not None:
                    detailed = material_overrides / Path(filename).name
                    if detailed.exists():
                        filename = str(detailed)
                return original_visual(builder, filename, *args, **kwargs)

            ActorBuilder.add_visual_from_file = room_visual_override
            try:
                self.room.build(room_index)
            finally:
                ActorBuilder.add_visual_from_file = original_visual
            self.room.bg.set_pose(room_shift * self.room.bg.pose.sp)
            self.room_poses = []
            # Shift static furniture too; the default-pose list omits static actors.
            # Keep movable clutter dynamic so unsupported items actually fall.
            unique_objects = {id(obj): obj for obj in self.room.scene_objects.values()}
            for obj in unique_objects.values():
                pose = obj.pose.sp
                shifted = (
                    room_shift * pose.sp if hasattr(pose, "sp") else room_shift * pose
                )
                obj.set_pose(shifted)
                # Remove pre-existing furniture around the replacement worktable.
                if room == "replica" and any(
                    w in str(obj.name).lower() for w in ["table", "chair"]
                ):
                    shifted = sapien.Pose([0, 0, -100])
                else:
                    for ent in obj._objs:
                        if not hasattr(ent, "find_component_by_type"):
                            continue
                        body = ent.find_component_by_type(
                            sapien.render.RenderBodyComponent
                        )
                        if body is not None:
                            bounds = np.asarray(body.compute_global_aabb_tight())
                            if np.all(bounds[1] > [-0.95, -1.4, -0.95]) and np.all(
                                bounds[0] < [0.7, 1.4, 1.0]
                            ):
                                shifted = sapien.Pose([0, 0, -100])
                                break
                obj.set_pose(shifted)
                self.room_poses.append((obj, shifted))
            if clean_background:
                background_audit = []
                for obj in unique_objects.values():
                    name = str(obj.name).lower()
                    # Keep built-in cabinets, counters, appliances and plumbing.
                    keep = ("_physics-" in name and "paperclutter" not in name) or any(
                        k in name
                        for k in [
                            "kitchen_faucet",
                            "fridge_",
                            "light_switch",
                            "sofa_",
                            "bed_",
                            "armchair_",
                            "dresser_",
                        ]
                    )
                    if not keep:
                        for ent in obj._objs:
                            body = ent.find_component_by_type(
                                sapien.render.RenderBodyComponent
                            )
                            if body is not None:
                                body.visibility = 0
                    background_audit.append(
                        {
                            "name": str(obj.name),
                            "visible": keep,
                            "reason": "fixed kitchen fixture"
                            if keep
                            else "loose imported clutter omitted",
                        }
                    )
                (output / "background_cleanup.json").write_text(
                    json.dumps(background_audit, indent=2)
                )
            self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=0)
            self.table_scene.build()
            if table != "standard":
                import trimesh

                asset = (
                    mani_skill.ASSET_DIR
                    / "scene_datasets/replica_cad_dataset/objects"
                    / (
                        "frl_apartment_table_03.glb"
                        if table == "cafe"
                        else "frl_apartment_table_04.glb"
                    )
                )
                bounds = trimesh.load(asset).bounds
                sizes = bounds[1] - bounds[0]
                scale = np.array(
                    [
                        2.2 / sizes[0],
                        0.9196429 / sizes[1],
                        (1.6 if table == "cafe" else 2.2) / sizes[2],
                    ]
                )
                center = bounds.mean(axis=0)
                local = sapien.Pose(
                    [
                        -center[0] * scale[0],
                        center[2] * scale[2],
                        0.9196429 - bounds[1, 1] * scale[1],
                    ],
                    euler2quat(np.pi / 2, 0, 0),
                )
                old_table = self.table_scene.table
                for entity in old_table._objs:
                    self.scene.sub_scenes[0].remove_entity(entity)
                self.scene.actors.pop(old_table.name)
                builder = self.scene.create_actor_builder()
                builder.add_visual_from_file(
                    str(asset), scale=scale.tolist(), pose=local
                )
                builder.add_nonconvex_collision_from_file(
                    str(asset), scale=scale.tolist(), pose=local
                )
                builder.initial_pose = sapien.Pose(
                    [-0.12, 0, -0.9196429], euler2quat(0, 0, np.pi / 2)
                )
                self.table_scene.table = builder.build_kinematic(
                    name="replacement_table"
                )
                self.table_scene.scene_objects = [
                    self.table_scene.table,
                    self.table_scene.ground,
                ]
            if room != "replica":
                for entity in self.table_scene.ground._objs:
                    body = entity.find_component_by_type(
                        sapien.render.RenderBodyComponent
                    )
                    if body is not None:
                        body.visibility = 0
            b = get_ycb_builder(self.scene, object_id)
            b.initial_pose = sapien.Pose([0, 0, 0.2])
            self.cube = b.build(name="target")
            self.goal_site = actors.build_sphere(
                self.scene,
                radius=0.01,
                color=[0, 1, 0, 1],
                name="goal_site",
                body_type="kinematic",
                add_collision=False,
                initial_pose=sapien.Pose(),
            )
            self._hidden_objects.append(self.goal_site)
            self.props = []
            prop_ids = ["025_mug", "006_mustard_bottle", "013_apple"]
            if room != "replica":
                prop_ids = (
                    np.random.default_rng(seed + 5000)
                    .choice(
                        [
                            "025_mug",
                            "006_mustard_bottle",
                            "013_apple",
                            "005_tomato_soup_can",
                            "008_pudding_box",
                            "011_banana",
                            "014_lemon",
                            "007_tuna_fish_can",
                        ],
                        3,
                        replace=False,
                    )
                    .tolist()
                )
            for k, uid in enumerate(prop_ids):
                b = get_ycb_builder(self.scene, uid)
                scale = db[uid].get("scales", [1])[0]
                pose = sapien.Pose(
                    [0.18, 0.35 + k * 0.23, -db[uid]["bbox"]["min"][2] * scale + 0.02]
                )
                b.initial_pose = pose
                self.props.append((b.build(name=f"prop_{k}"), pose))

        def _initialize_episode(self, env_idx, options):
            self.table_scene.initialize(env_idx)
            for obj, pose in self.room_poses + self.props:
                obj.set_pose(pose)
            scale = db[object_id].get("scales", [1])[0]
            xy = [-0.46, 0] if robot == "so100" else [-0.05, 0]
            if variation:
                xy = (np.asarray(xy) + variation["target_xy_offset"]).tolist()
            self.cube.set_pose(
                sapien.Pose(
                    [*xy, -db[object_id]["bbox"]["min"][2] * scale + 0.003],
                    euler2quat(0, 0, variation["target_yaw"] if variation else 0),
                )
            )
            self.goal_site.set_pose(sapien.Pose([*xy, 0.18]))

    env = gym.make(
        "PhysicalYCBExample-v1",
        robot_uids=robot,
        obs_mode="none",
        reward_mode="none",
        control_mode="pd_joint_pos",
        sim_backend="cpu",
        render_backend="physical_lavapipe",
        render_mode="rgb_array",
    )
    base = env.unwrapped
    env.reset(seed=seed)
    from mani_skill.agents.controllers.utils.kinematics import Kinematics

    class SimulatedIKController:
        def __init__(self):
            self.indices = (
                torch.arange(5)
                if robot == "so100"
                else base.agent.controller.controllers["arm"].active_joint_indices
            )
            self.end_link = {
                "xarm6_robotiq": "eef",
                "so100": "Fixed_Jaw_tip",
                "panda": "panda_hand_tcp",
            }[robot]
            self.ik = Kinematics(
                base.agent.urdf_path, self.end_link, base.agent.robot, self.indices
            )
            self.gripper = 0.0

        def grip(self, value, t):
            self.gripper = value
            q = base.agent.robot.qpos[0, self.indices].numpy().copy()
            for _ in range(t):
                env.step(np.r_[q, value])

        def open_gripper(self, t=20):
            self.grip(1.0 if robot == "panda" else 0.0, t)

        def close_gripper(self, t=20):
            self.grip({"xarm6_robotiq": 0.81, "so100": -0.8, "panda": -1.0}[robot], t)

        def move_to_pose_with_screw(self, target):
            if robot == "so100":
                delta = (
                    base.agent.robot.links_map[self.end_link].pose.sp
                    * base.agent.tcp_pose.sp.inv()
                )
                target = sapien.Pose(target.p + delta.p, target.q)
            local = base.agent.robot.pose.sp.inv() * target
            q = self.ik.compute_ik(Pose.create(local), base.agent.robot.qpos)
            if q is None:
                raise RuntimeError("IK could not reach requested grasp pose")
            start = base.agent.robot.qpos[0, self.indices].numpy().copy()
            end = q[0].numpy()
            for u in np.linspace(0, 1, max(30, int(np.max(np.abs(end - start)) * 65))):
                env.step(
                    np.r_[
                        start + (end - start) * (3 * u * u - 2 * u * u * u),
                        self.gripper,
                    ]
                )
            for _ in range(8):
                env.step(np.r_[end, self.gripper])
            return 0

        def close(self):
            pass

    planner = SimulatedIKController()
    if (output / "simulated_states.pt").exists():
        saved = torch.load(output / "simulated_states.pt", weights_only=False)
        report = json.loads((output / "physics_report.json").read_text())
        assert (
            report["robot"] == robot
            and report["object_id"] == object_id
            and report["seed"] == seed
            and report.get("scene_revision") == scene_revision
        )
        positive_states = saved["positive"]
        negative_states = saved["negative"]
        states = positive_states
        assert report["validated_grasp_vs_miss"]
    else:
        actions = []
        states = []
        records = []
        original_step = base.step

        def record_step(action):
            result = original_step(action)
            actions.append(np.asarray(action).copy())
            states.append(copy.deepcopy(base.get_state_dict()))
            records.append(
                {
                    "z": float(base.cube.pose.p[0, 2]),
                    "grasped": bool(base.agent.is_grasping(base.cube)[0]),
                    "qpos": base.agent.robot.qpos[0].tolist(),
                }
            )
            return result

        base.step = record_step
        # Let gravity settle all movable props before defining either trajectory.
        planner.open_gripper(t=100)
        initial = copy.deepcopy(base.get_state_dict())
        initial_z = float(base.cube.pose.p[0, 2])
        actions.clear()
        states.clear()
        records.clear()
        approaching = np.array([0, 0, -1])
        tcp = base.agent.tcp_pose.sp
        if robot == "so100":
            tcp = sapien.Pose(q=euler2quat(np.pi / 2, 0, 0)) * tcp
        closing = tcp.to_transformation_matrix()[:3, 1]
        grasp = compute_grasp_info_by_obb(
            get_actor_obb(base.cube),
            approaching=approaching,
            target_closing=closing,
            depth=0.025,
        )
        pose = base.agent.build_grasp_pose(
            approaching, grasp["closing"], grasp["center"]
        )
        if robot == "so100":
            pose = base.agent.build_grasp_pose(
                approaching, grasp["closing"], base.cube.pose.sp.p
            ) * sapien.Pose(q=euler2quat(-np.pi / 2, 0, np.pi / 2))
            pose = sapien.Pose([0, 0, 0.01]) * pose
        for target in [sapien.Pose([0, 0, 0.08]) * pose, pose]:
            res = planner.move_to_pose_with_screw(target)
            if isinstance(res, int) and res == -1:
                raise RuntimeError("Motion planning failed")
        planner.close_gripper(t=20)
        planner.move_to_pose_with_screw(
            sapien.Pose([0, 0, 0.06 if robot == "so100" else 0.13]) * pose
        )
        planner.close_gripper(t=30)
        positive_states = states.copy()
        positive_records = records.copy()
        positive_actions = actions.copy()
        lifted = [r["grasped"] and r["z"] > initial_z + 0.04 for r in records[-20:]]
        base.step = original_step
        base.set_state_dict(initial)
        shifted = base.cube.pose.raw_pose.clone()
        miss_offset = variation["negative_y_offset"] if variation else 0.10
        shifted[:, 1] += miss_offset
        base.cube.set_pose(Pose.create(shifted))
        negative_states = []
        negative_records = []
        for a in positive_actions:
            original_step(a)
            negative_states.append(copy.deepcopy(base.get_state_dict()))
            negative_records.append(
                {
                    "z": float(base.cube.pose.p[0, 2]),
                    "grasped": bool(base.agent.is_grasping(base.cube)[0]),
                }
            )
        passed = all(lifted) and not any(
            r["grasped"] or r["z"] > initial_z + 0.04 for r in negative_records
        )
        report = {
            "scene_revision": scene_revision,
            "robot": robot,
            "object_id": object_id,
            "seed": seed,
            "frames": len(positive_states),
            "positive_initial_z": initial_z,
            "positive_final_z": positive_records[-1]["z"],
            "positive_held_lift_last20": all(lifted),
            "negative_max_z": max(r["z"] for r in negative_records),
            "negative_any_grasp": any(r["grasped"] for r in negative_records),
            "validated_grasp_vs_miss": passed,
            "negative_initial_offset_metres": miss_offset,
            "variation": variation,
            "simulation": "PhysX CPU, dynamic YCB collision meshes, PD-controlled robot; no object attachments",
            "resolution": {"internal": 1024, "saved": 512},
            "positive": positive_records,
            "negative": negative_records,
        }
        (output / "physics_report.json").write_text(json.dumps(report, indent=2) + "\n")
        torch.save(
            {
                "initial": initial,
                "positive": positive_states,
                "negative": negative_states,
                "actions": positive_actions,
            },
            output / "simulated_states.pt",
        )
        print(
            json.dumps(
                {k: v for k, v in report.items() if k not in ["positive", "negative"]}
            ),
            flush=True,
        )
        if not passed:
            raise RuntimeError(
                "Grasp/miss validation failed; do not label this example successful"
            )
    # Check real contacts, visual support and settled velocities, not just poses.
    base.set_state_dict(positive_states[-1])
    hold = np.r_[
        base.agent.robot.qpos[0, planner.indices].numpy(),
        {"xarm6_robotiq": 0.81, "so100": -0.8, "panda": -1.0}[robot],
    ]
    for _ in range(10):
        base.step(hold)
    support = []
    for obj, _ in base.props:
        body = obj._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
        bounds = np.asarray(body.compute_global_aabb_tight())
        force = float(
            torch.linalg.vector_norm(
                base.scene.get_pairwise_contact_forces(obj, base.table_scene.table)
            )
        )
        speed = float(torch.linalg.vector_norm(obj.linear_velocity))
        inside = bool(
            np.all(bounds[0, :2] > [-0.72, -1.18])
            and np.all(bounds[1, :2] < [0.45, 1.18])
        )
        support.append(
            {
                "name": obj.name,
                "visual_bounds": bounds.tolist(),
                "table_contact_force_N": force,
                "linear_speed_m_s": speed,
                "inside_table": inside,
                "passed": inside
                and force > 0.001
                and speed < 0.01
                and abs(float(bounds[0, 2])) < 0.015,
            }
        )
    (output / "support_audit.json").write_text(json.dumps(support, indent=2))
    if not all(row["passed"] for row in support):
        raise RuntimeError("Tabletop support audit failed; see support_audit.json")
    indices = (
        list(range(0, len(states), render_stride))
        if sequence
        else sorted({len(states) // 3, 2 * len(states) // 3, len(states) - 1})
    )
    if frame_index:
        indices = sorted(set(frame_index))
        if max(indices) >= len(states):
            raise ValueError("Requested index exceeds saved state sequence")
    sequence_frames = []
    base.goal_site.hide_visual()
    base._hidden_objects = []
    camera = base._human_render_cameras["render_camera"]
    for j, i in enumerate(indices):
        paths = []
        visible_pixels = []
        observations = []
        for role in ["query", "positive", "negative"]:
            base.set_state_dict(
                (negative_states if role == "negative" else positive_states)[i]
            )
            base.goal_site.hide_visual()
            camera_role = "query" if observation_change == "appearance" else role
            light_role = "query" if observation_change == "viewpoint" else role
            eye = [0.65, -0.85, 0.65] if camera_role == "query" else [-0.9, -0.75, 0.65]
            if variation:
                eye = (
                    np.asarray(eye)
                    + variation["camera_offsets"][0 if camera_role == "query" else 1]
                ).tolist()
            camera.camera.set_local_pose(sapien_utils.look_at(eye, [-0.2, 0, 0.12]).sp)
            # Control all light parameters independently of camera and physical state.
            progress = 2 * i / max(len(states) - 1, 1) if sequence else j
            angle = 0.6 * progress + (0 if light_role == "query" else 1.2)
            if variation:
                angle = (
                    variation["light_sweep"] * progress
                    + variation["light_phase"]
                    + (0 if light_role == "query" else 1.2)
                )
            base.indoor_key.entity.pose = sapien.Pose(
                [
                    (variation["light_radius"] if variation else 0.6) * np.cos(angle),
                    (variation["light_radius"] if variation else 0.6) * np.sin(angle),
                    (variation["light_height"] + 0.12 * np.sin(angle * 0.7))
                    if variation
                    else 1.3,
                ]
            )
            base.indoor_key.color = (
                [5.0, 3.6, 2.4] if light_role == "query" else [3.0, 3.8, 5.0]
            )
            if variation:
                base.indoor_key.color = variation[
                    "query_light" if light_role == "query" else "target_light"
                ]
            if lighting == "three_distinct":
                profile = light_profiles[
                    assignment[["query", "positive", "negative"].index(light_role)]
                ]
                phase = profile["phase"] + profile["sweep"] * (
                    2 * i / max(len(states) - 1, 1)
                )
                base.indoor_key.entity.pose = sapien.Pose(
                    [
                        profile["radius"] * np.cos(phase),
                        profile["radius"] * np.sin(phase),
                        profile["height"] + 0.10 * np.sin(phase),
                    ]
                )
                base.indoor_key.color = profile["color"]
                base.scene.set_ambient_light(profile["ambient"])
            observations.append(
                {
                    "role": role,
                    "state_source": "negative" if role == "negative" else "positive",
                    "state_index": i,
                    "camera_eye": list(map(float, eye)),
                    "camera_target": [-0.2, 0, 0.12],
                    "light_role": light_role,
                    "light_profile": assignment[
                        ["query", "positive", "negative"].index(light_role)
                    ]
                    if lighting == "three_distinct"
                    else light_role,
                }
            )
            rgb = base.render_rgb_array().cpu().numpy().squeeze().astype(np.uint8)
            if variant:
                segmentation = camera.get_obs(
                    rgb=False, depth=False, position=False, segmentation=True
                )["segmentation"]
                visible_pixels.append(
                    int((segmentation == base.cube.per_scene_id[0]).sum())
                )
            im = Image.fromarray(rgb)
            prefix = f"{j:04d}" if sequence else str(j)
            im.save(output / f"{prefix}_{role}_1024.png")
            image_path = output / f"{prefix}_{role}.png"
            im.resize((512, 512), Image.Resampling.LANCZOS).save(image_path)
            paths.append(str(image_path.resolve()))
        sequence_frames.append(
            {
                "t": i,
                "paths": paths,
                "target_visible_pixels": visible_pixels,
                "observations": observations,
            }
        )
        if sequence and j % 20 == 0:
            print(f"Rendered {j + 1}/{len(indices)} triplets", flush=True)
    if sequence or frame_index:
        (output / "sequence.json").write_text(
            json.dumps(
                {
                    "frames": sequence_frames,
                    "lighting": lighting,
                    "observation_change": observation_change,
                    "lighting_assignment": assignment
                    if lighting == "three_distinct"
                    else None,
                    "control_freq": base.control_freq,
                    "render_stride": render_stride,
                    "video_fps": base.control_freq / render_stride,
                    "scene_revision": scene_revision,
                    "description": "Saved physical grasp versus displaced-target action replay; query and positive use identical simulator state. observation_change controls camera and lighting independently; no score-based frame selection.",
                },
                indent=2,
            )
        )
    planner.close()
    env.close()


if __name__ == "__main__":
    main()
