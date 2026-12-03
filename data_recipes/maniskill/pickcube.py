"""Render the exact-state ManiSkill viewpoint/appearance benchmark."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

_OBJECT_COLORS = (
    (0.90, 0.12, 0.10, 1.0),  # vermilion
    (0.08, 0.34, 0.92, 1.0),  # cobalt
    (0.98, 0.64, 0.05, 1.0),  # amber
    (0.05, 0.66, 0.48, 1.0),  # jade
    (0.55, 0.20, 0.82, 1.0),  # violet
    (0.95, 0.30, 0.62, 1.0),  # magenta
    (0.10, 0.72, 0.84, 1.0),  # cyan
    (0.54, 0.72, 0.10, 1.0),  # lime
)


def _object_variant(episode_id: int, seed: int, diverse_boxes: bool = False) -> dict:
    """Return a deterministic, episode-level target and prop arrangement."""
    rng = np.random.default_rng(seed + episode_id * 104729)
    order = rng.permutation(len(_OBJECT_COLORS))
    if diverse_boxes:
        shape_index = int((episode_id // 7 + seed) % 5)
        primary_half_sizes = (
            (0.040, 0.040, 0.040),  # cube
            (0.052, 0.034, 0.046),  # carton
            (0.034, 0.034, 0.062),  # tall box
            (0.058, 0.044, 0.027),  # flat package
            (0.065, 0.030, 0.032),  # elongated box
        )[shape_index]
    else:
        size = float(rng.choice([0.036, 0.038, 0.040, 0.042]))
        primary_half_sizes = (size, size, size)
    layouts = (
        ((0.24, -0.20), (0.23, 0.19), (-0.18, 0.26)),
        ((0.26, -0.16), (0.18, 0.24), (-0.22, 0.19)),
        ((0.18, -0.25), (0.27, 0.13), (-0.16, 0.27)),
        ((0.27, -0.22), (0.17, 0.20), (-0.24, 0.15)),
    )
    positions = layouts[episode_id % len(layouts)]
    prop_sizes = (
        (0.027, 0.027, 0.027),
        (0.023, 0.023, 0.050),
        (0.045, 0.025, 0.022),
    )
    return {
        "primary_half_sizes": list(primary_half_sizes),
        "primary_color": list(_OBJECT_COLORS[int(order[0])]),
        "primary_roughness": float(rng.choice([0.22, 0.38, 0.56])),
        "primary_metallic": float(rng.choice([0.0, 0.08, 0.18])),
        "props": [
            {
                "half_sizes": list(prop_sizes[index]),
                "position": [
                    positions[index][0],
                    positions[index][1],
                    prop_sizes[index][2],
                ],
                "color": list(_OBJECT_COLORS[int(order[index + 1])]),
                "roughness": float(rng.choice([0.28, 0.48, 0.68])),
                "metallic": float(rng.choice([0.0, 0.10, 0.25])),
            }
            for index in range(3)
        ],
    }


def _build_visual_box(
    base_env: object,
    half_sizes: list[float],
    color: list[float],
    roughness: float,
    metallic: float,
    name: str,
    position: list[float],
    texture_path: str | None = None,
    quaternion: list[float] | None = None,
):
    import sapien

    material = sapien.render.RenderMaterial(
        base_color=[1.0, 1.0, 1.0, 1.0] if texture_path else color
    )
    material.roughness = roughness
    material.metallic = metallic
    if texture_path:
        material.base_color_texture = sapien.render.RenderTexture2D(
            texture_path,
            mipmap_levels=4,
            filter_mode="linear",
            address_mode="repeat",
            srgb=True,
        )
    builder = base_env.scene.create_actor_builder()
    builder.add_box_visual(half_size=half_sizes, material=material)
    builder.set_initial_pose(
        sapien.Pose(p=position)
        if quaternion is None
        else sapien.Pose(p=position, q=quaternion)
    )
    return builder.build_kinematic(name=name)


def _install_episode_objects(
    base_env: object, episode_id: int, seed: int, settings: dict
):
    """Replace the tiny red target visually and add three diverse table props."""
    import sapien

    variant = _object_variant(
        episode_id, seed, bool(settings.get("diverse_target_boxes", False))
    )
    for component in base_env.cube._objs[0].components:
        if isinstance(component, sapien.render.RenderBodyComponent):
            component.visibility = 0
    half_sizes = [float(value) for value in variant["primary_half_sizes"]]
    target = _build_visual_box(
        base_env,
        half_sizes,
        variant["primary_color"],
        float(variant["primary_roughness"]),
        float(variant["primary_metallic"]),
        f"large_target_cube_ep{episode_id}",
        [0.0, 0.0, half_sizes[2]],
    )
    props = []
    realistic = bool(settings.get("realistic_table_props", False))
    prop_kinds = _realistic_prop_kinds(episode_id, seed) if realistic else ()
    for index, prop in enumerate(variant["props"]):
        if realistic:
            built = _build_realistic_prop(
                base_env,
                prop_kinds[index],
                prop["position"][:2],
                prop["color"],
                episode_id,
                index,
                seed,
                settings,
            )
        else:
            built = _build_visual_box(
                base_env,
                prop["half_sizes"],
                prop["color"],
                float(prop["roughness"]),
                float(prop["metallic"]),
                f"table_prop_{index}_ep{episode_id}",
                prop["position"],
            )
        props.append(built)
    return target, half_sizes[2], props


_REALISTIC_PROP_KINDS = (
    "coffee_mug",
    "water_bottle",
    "screwdriver",
    "parts_tray",
    "circuit_board",
    "spray_can",
    "tape_roll",
)


def _realistic_prop_kinds(episode_id: int, seed: int) -> tuple[str, ...]:
    start = int((episode_id // 5 + seed) % len(_REALISTIC_PROP_KINDS))
    return tuple(
        _REALISTIC_PROP_KINDS[(start + offset * 2) % len(_REALISTIC_PROP_KINDS)]
        for offset in range(3)
    )


def _prop_texture(
    kind: str, color: list[float], episode_id: int, index: int, seed: int, root: Path
) -> Path:
    """Generate a deterministic printed/worn texture for a workbench prop."""
    destination = root / f"{kind}_episode_{episode_id:06d}_{index}.png"
    if destination.is_file():
        return destination
    size = 512
    rng = np.random.default_rng(seed + episode_id * 49979687 + index * 7919)
    base = np.asarray(color[:3], dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.broadcast_to(base, (size, size, 3)).copy()
    noise = rng.normal(0.0, 0.018, (size, size, 1)).astype(np.float32)
    image += noise
    if kind == "coffee_mug":
        bands = ((yy // 42) % 3 == 0)[..., None]
        image = np.where(bands, image * 0.62 + 0.18, image)
        image[(xx - 360) ** 2 + (yy - 145) ** 2 < 58**2] *= 0.48
    elif kind == "water_bottle":
        label = ((yy > 155) & (yy < 330))[..., None]
        image = np.where(label, image * 0.35 + np.asarray([0.08, 0.30, 0.48]), image)
        image[210:235, 45:467] = [0.88, 0.91, 0.92]
        image[255:276, 120:390] = [0.07, 0.10, 0.13]
    elif kind == "screwdriver":
        ridges = (((xx + yy) // 18) % 2 == 0)[..., None]
        image = np.where(ridges, image * 0.55, image)
    elif kind == "parts_tray":
        grid = ((xx % 82 < 5) | (yy % 82 < 5))[..., None]
        image = np.where(grid, image * 0.38, image)
    elif kind == "circuit_board":
        image[:] = [0.025, 0.24, 0.085]
        traces = ((xx % 57 < 4) | ((xx + 2 * yy) % 113 < 4))[..., None]
        image = np.where(traces, [0.72, 0.53, 0.10], image)
        pads = ((xx % 128 < 12) & (yy % 96 < 12))[..., None]
        image = np.where(pads, [0.78, 0.78, 0.70], image)
    elif kind == "spray_can":
        image[:] = [0.76, 0.78, 0.80]
        image[80:205] = np.asarray(color[:3]) * 0.85
        image[235:385] = [0.92, 0.90, 0.78]
        image[270:296, 65:447] = [0.08, 0.09, 0.10]
        image[315:332, 130:382] = np.asarray(color[:3]) * 0.65
    elif kind == "tape_roll":
        stripes = (((xx + yy) // 34) % 2 == 0)[..., None]
        image = np.where(stripes, image, image * 0.42)
    # Fine wear makes labels and ceramics less perfectly computer-generated.
    scratches = rng.random((size, size)) > 0.998
    image[scratches] = np.clip(image[scratches] + 0.22, 0.0, 1.0)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    _save_png(destination, rgba)
    return destination


def _build_realistic_prop(
    base_env: object,
    kind: str,
    xy: list[float],
    color: list[float],
    episode_id: int,
    index: int,
    seed: int,
    settings: dict,
):
    """Build recognizable workbench clutter from render primitives."""
    import sapien
    from transforms3d.euler import euler2quat

    texture_root = Path(settings["asset_root"]) / "assets" / "textures" / "props"
    texture_path = _prop_texture(kind, color, episode_id, index, seed, texture_root)
    shell = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
    shell.base_color_texture = sapien.render.RenderTexture2D(
        str(texture_path),
        mipmap_levels=4,
        filter_mode="linear",
        address_mode="repeat",
        srgb=True,
    )
    shell.roughness = 0.34
    dark = sapien.render.RenderMaterial(base_color=[0.035, 0.045, 0.05, 1.0])
    dark.roughness = 0.42
    metal = sapien.render.RenderMaterial(base_color=[0.48, 0.52, 0.56, 1.0])
    metal.roughness, metal.metallic = 0.24, 0.76
    board = sapien.render.RenderMaterial(base_color=[1.0, 1.0, 1.0, 1.0])
    board.base_color_texture = shell.base_color_texture
    board.roughness = 0.43
    vertical_q = euler2quat(0.0, -math.pi / 2, 0.0)
    builder = base_env.scene.create_actor_builder()
    if kind == "coffee_mug":
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.042], q=vertical_q),
            radius=0.034,
            half_length=0.042,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.085], q=vertical_q),
            radius=0.027,
            half_length=0.002,
            material=dark,
        )
        builder.add_capsule_visual(
            pose=sapien.Pose(p=[0.041, 0, 0.052], q=euler2quat(0, 0, math.pi / 2)),
            radius=0.007,
            half_length=0.024,
            material=shell,
        )
    elif kind == "water_bottle":
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.055], q=vertical_q),
            radius=0.030,
            half_length=0.055,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.124], q=vertical_q),
            radius=0.017,
            half_length=0.014,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.141], q=vertical_q),
            radius=0.019,
            half_length=0.004,
            material=dark,
        )
    elif kind == "screwdriver":
        builder.add_capsule_visual(
            pose=sapien.Pose(p=[-0.038, 0, 0.014]),
            radius=0.012,
            half_length=0.040,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0.055, 0, 0.014]),
            radius=0.005,
            half_length=0.055,
            material=metal,
        )
    elif kind == "parts_tray":
        builder.add_box_visual(
            pose=sapien.Pose(p=[0, 0, 0.008]),
            half_size=[0.060, 0.045, 0.008],
            material=shell,
        )
        for dx, dy in (
            (-0.043, -0.030),
            (0.043, -0.030),
            (-0.043, 0.030),
            (0.043, 0.030),
        ):
            builder.add_sphere_visual(
                pose=sapien.Pose(p=[dx, dy, 0.022]),
                radius=0.010,
                material=metal if dx < 0 else shell,
            )
    elif kind == "circuit_board":
        builder.add_box_visual(
            pose=sapien.Pose(p=[0, 0, 0.006]),
            half_size=[0.060, 0.042, 0.006],
            material=board,
        )
        for dx, dy in ((-0.028, -0.018), (0.020, 0.014), (0.032, -0.020)):
            builder.add_box_visual(
                pose=sapien.Pose(p=[dx, dy, 0.014]),
                half_size=[0.012, 0.009, 0.006],
                material=dark,
            )
    elif kind == "spray_can":
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.052], q=vertical_q),
            radius=0.027,
            half_length=0.052,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.112], q=vertical_q),
            radius=0.020,
            half_length=0.008,
            material=shell,
        )
    elif kind == "tape_roll":
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.016], q=vertical_q),
            radius=0.043,
            half_length=0.016,
            material=shell,
        )
        builder.add_cylinder_visual(
            pose=sapien.Pose(p=[0, 0, 0.033], q=vertical_q),
            radius=0.020,
            half_length=0.002,
            material=dark,
        )
    else:
        raise ValueError(f"unknown realistic table prop {kind!r}")
    builder.set_initial_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), 0.012]))
    return builder.build_kinematic(name=f"{kind}_{index}_ep{episode_id}")


_TABLE_STYLES = (
    None,  # retain the stock warm wood
    {
        "name": "light_maple",
        "color": [0.76, 0.58, 0.34, 1.0],
        "roughness": 0.50,
        "metallic": 0.0,
    },
    {
        "name": "dark_composite",
        "color": [0.075, 0.085, 0.095, 1.0],
        "roughness": 0.48,
        "metallic": 0.03,
    },
    {
        "name": "stainless_steel",
        "color": [0.48, 0.52, 0.56, 1.0],
        "roughness": 0.27,
        "metallic": 0.72,
    },
    {
        "name": "blue_resin",
        "color": [0.055, 0.22, 0.34, 1.0],
        "roughness": 0.39,
        "metallic": 0.04,
    },
    {
        "name": "green_industrial",
        "color": [0.12, 0.31, 0.23, 1.0],
        "roughness": 0.58,
        "metallic": 0.02,
    },
    {
        "name": "white_lab",
        "color": [0.74, 0.76, 0.75, 1.0],
        "roughness": 0.34,
        "metallic": 0.06,
    },
)

_ROBOT_STYLES = (
    {
        "name": "pearl_white",
        "color": [0.82, 0.86, 0.88, 1.0],
        "roughness": 0.28,
        "metallic": 0.04,
    },
    {
        "name": "industrial_yellow",
        "color": [0.90, 0.57, 0.035, 1.0],
        "roughness": 0.34,
        "metallic": 0.06,
    },
    {
        "name": "safety_orange",
        "color": [0.92, 0.25, 0.035, 1.0],
        "roughness": 0.37,
        "metallic": 0.03,
    },
    {
        "name": "graphite",
        "color": [0.15, 0.17, 0.19, 1.0],
        "roughness": 0.31,
        "metallic": 0.22,
    },
    {
        "name": "cobalt_blue",
        "color": [0.055, 0.23, 0.68, 1.0],
        "roughness": 0.32,
        "metallic": 0.10,
    },
    {
        "name": "teal",
        "color": [0.035, 0.43, 0.38, 1.0],
        "roughness": 0.36,
        "metallic": 0.07,
    },
    {
        "name": "brushed_aluminum",
        "color": [0.56, 0.61, 0.66, 1.0],
        "roughness": 0.24,
        "metallic": 0.72,
    },
)


def _style_robot(robot: object, style_index: int) -> None:
    """Tint only the Panda's bright shells, preserving black joints/grippers."""
    import sapien

    style = _ROBOT_STYLES[style_index]
    visited: set[int] = set()
    for link in robot.links:
        for raw_link in link._objs:
            entity = getattr(raw_link, "entity", raw_link)
            for component in entity.components:
                if not isinstance(component, sapien.render.RenderBodyComponent):
                    continue
                for shape in component.render_shapes:
                    parts = list(shape.parts)
                    materials = (
                        [part.material for part in parts] if parts else [shape.material]
                    )
                    for material in materials:
                        identity = id(material)
                        if identity in visited:
                            continue
                        visited.add(identity)
                        original = np.asarray(material.base_color, dtype=np.float64)
                        # Panda joint bands and gripper pads are dark in the stock asset.
                        if float(original[:3].mean()) < 0.42:
                            continue
                        material.base_color = list(style["color"])
                        material.roughness = float(style["roughness"])
                        material.metallic = float(style["metallic"])


def _table_texture(style: dict, episode_id: int, seed: int, root: Path) -> Path:
    """Create a deterministic 1024px procedural material texture."""
    destination = root / f"{style['name']}_episode_{episode_id:06d}.png"
    if destination.is_file():
        return destination
    size = 1024
    rng = np.random.default_rng(seed + episode_id * 32452843 + 97)
    base = np.asarray(style["color"][:3], dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    noise_image = Image.fromarray(
        np.clip((fine + 3.0) * (255.0 / 6.0), 0, 255).astype(np.uint8),
        mode="L",
    )
    broad = np.asarray(
        noise_image.filter(ImageFilter.GaussianBlur(18.0)), dtype=np.float32
    )
    broad -= broad.mean()
    broad /= broad.std() + 1e-6
    name = str(style["name"])
    if "maple" in name:
        pattern = 0.08 * np.sin(yy * 0.075 + 2.2 * np.sin(xx * 0.008))
        pattern += 0.035 * broad + 0.018 * fine
    elif "steel" in name:
        lines = np.sin(yy * 0.8) + 0.55 * np.sin(yy * 2.7)
        pattern = 0.025 * lines + 0.018 * broad + 0.012 * fine
    elif "composite" in name:
        weave = np.sin(xx * 0.24) * np.sin(yy * 0.24)
        pattern = 0.045 * weave + 0.035 * broad + 0.02 * fine
    else:
        speckles = (rng.random((size, size)) > 0.994).astype(np.float32)
        speckles -= (rng.random((size, size)) > 0.996).astype(np.float32)
        pattern = 0.045 * broad + 0.020 * fine + 0.11 * speckles
        # Sparse fine scratches make resin/lab worktops feel used, not flat CG.
        for _ in range(22):
            row = int(rng.integers(0, size))
            start = int(rng.integers(0, size - 80))
            length = int(rng.integers(40, 260))
            pattern[row : row + 2, start : min(size, start + length)] += float(
                rng.uniform(0.05, 0.12)
            )
    values = base[None, None, :] * (1.0 + pattern[..., None])
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(values * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    _save_png(destination, rgba)
    return destination


def _install_table_surface(
    base_env: object, style_index: int, episode_id: int, seed: int, settings: dict
):
    """Cover the stock tabletop with a scene-level material variant."""
    style = _TABLE_STYLES[style_index]
    if style is None:
        return None
    texture_path = None
    if bool(settings.get("textured_table_surfaces", False)):
        texture_path = str(
            _table_texture(
                style,
                episode_id,
                seed,
                Path(settings["asset_root"]) / "assets" / "textures" / "tables",
            )
        )
    return _build_visual_box(
        base_env,
        [0.592, 1.19, 0.006],
        style["color"],
        float(style["roughness"]),
        float(style["metallic"]),
        f"table_surface_{style['name']}",
        [-0.135, 0.0, 0.006],
        texture_path,
    )


def _track_target_cube(base_env: object, target: object, half_size: float) -> None:
    from mani_skill.utils.structs.pose import Pose

    raw_pose = base_env.cube.pose.raw_pose.clone()
    # Keep the enlarged render proxy above the tabletop when the source cube rests.
    raw_pose[..., 2] = raw_pose[..., 2].clamp_min(half_size)
    target.set_pose(Pose.create(raw_pose))


def _scene_variant(episode_id: int, seed: int, settings: dict) -> dict:
    """Sample nuisance properties once per scene, never once per image."""
    rng = np.random.default_rng(seed + episode_id * 130363 + 7919)
    fraction = float(settings.get("two_arm_fraction", 0.0))
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("two_arm_fraction must be in [0, 1]")
    randomized = bool(settings.get("randomize_scene_lighting", False))
    if randomized:
        azimuth = float(rng.uniform(-math.pi, math.pi))
        elevation = float(rng.uniform(math.radians(-72), math.radians(-28)))
        key_direction = [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
        fill_direction = [
            -0.45 * key_direction[0],
            -0.45 * key_direction[1],
            -0.89,
        ]
        warmth = float(rng.uniform(-0.14, 0.14))
        color_scale = [1.0 + warmth, 1.0, 1.0 - warmth]
        intensity_scale = float(rng.uniform(0.72, 1.28))
        ambient_scale = float(rng.uniform(0.75, 1.18))
    else:
        key_direction = [1.0, 1.0, -1.0]
        fill_direction = [0.0, 0.0, -1.0]
        color_scale = [1.0, 1.0, 1.0]
        intensity_scale = 1.0
        ambient_scale = 1.0
    two_arms = bool(rng.random() < fraction)
    layout_yaws = (-28.0, -16.0, -7.0, 8.0, 18.0, 30.0)
    workspace_yaw = 0.0
    if bool(settings.get("randomize_workspace_layout", False)) and not two_arms:
        workspace_yaw = layout_yaws[int((episode_id // 7 + seed) % len(layout_yaws))]
    return {
        "two_arms": two_arms,
        "workspace_yaw_degrees": workspace_yaw,
        "robot_style_index": (
            int((episode_id // 11 + seed) % len(_ROBOT_STYLES))
            if bool(settings.get("randomize_robot_style", False))
            else 0
        ),
        "robot_style": (
            _ROBOT_STYLES[int((episode_id // 11 + seed) % len(_ROBOT_STYLES))]["name"]
            if bool(settings.get("randomize_robot_style", False))
            else "pearl_white"
        ),
        "table_props": (
            list(_realistic_prop_kinds(episode_id, seed))
            if bool(settings.get("realistic_table_props", False))
            else ["geometric_block"] * 3
        ),
        "table_style_index": (
            int((episode_id + seed) % len(_TABLE_STYLES))
            if bool(settings.get("randomize_table_style", False))
            else 0
        ),
        "table_style": (
            "stock_warm_wood"
            if _TABLE_STYLES[int((episode_id + seed) % len(_TABLE_STYLES))] is None
            else _TABLE_STYLES[int((episode_id + seed) % len(_TABLE_STYLES))]["name"]
        )
        if bool(settings.get("randomize_table_style", False))
        else "stock_warm_wood",
        "lighting": {
            "randomized": randomized,
            "directions": [key_direction, fill_direction],
            "color_scale": color_scale,
            "intensity_scale": intensity_scale,
            "ambient_scale": ambient_scale,
        },
    }


def _install_second_arm(base_env: object, episode_id: int):
    """Install a real, renderable Panda articulation as a scene distractor."""
    import sapien
    from mani_skill import PACKAGE_ASSET_DIR
    from mani_skill.agents.robots.panda.panda import Panda
    from mani_skill.utils import sapien_utils
    from transforms3d.euler import euler2quat

    loader = base_env.scene.create_urdf_loader()
    loader.name = f"secondary_panda_ep{episode_id}"
    loader.fix_root_link = True
    urdf_config = sapien_utils.parse_urdf_config(Panda.urdf_config)
    sapien_utils.check_urdf_config(urdf_config)
    sapien_utils.apply_urdf_config(loader, urdf_config)
    parsed = loader.parse(f"{PACKAGE_ASSET_DIR}/robots/panda/panda_v2.urdf")
    builder = parsed["articulation_builders"][0]
    # This is the collision-safe placement used by ManiSkill's own two-Panda table.
    builder.initial_pose = sapien.Pose(
        p=[-0.45, 0.32, 0.0], q=euler2quat(0.0, 0.0, 0.0)
    )
    robot = builder.build()
    if robot is None:
        raise RuntimeError("failed to build secondary Panda")
    base_env.scene.remove_from_state_dict_registry(robot)
    return robot


def _animate_second_arm(robot: object, state_index: int, episode_id: int) -> None:
    """Give the distractor a deterministic, visibly different safe motion."""
    phase = 0.31 * float(state_index) + 0.73 * float(episode_id)
    rest = np.asarray(
        [
            0.0,
            np.pi / 8,
            0.0,
            -np.pi * 5 / 8,
            0.0,
            np.pi * 3 / 4,
            np.pi / 4,
            0.04,
            0.04,
        ],
        dtype=np.float32,
    )
    amplitudes = np.asarray(
        [0.58, 0.24, 0.43, 0.26, 0.48, 0.22, 0.50], dtype=np.float32
    )
    offsets = np.sin(phase + np.asarray([0.0, 0.8, 1.7, 2.4, 3.2, 4.1, 5.0]))
    rest[:7] += amplitudes * offsets.astype(np.float32)
    rest[7:] = 0.025 + 0.015 * (0.5 + 0.5 * math.sin(phase * 0.7))
    robot.set_qpos(rest[None, :])


def _place_primary_for_two_arm_scene(base_env: object) -> None:
    """Mount the replay arm on the left and keep its task rigidly aligned."""
    import sapien
    from mani_skill.utils.structs.pose import Pose

    # Source Panda root is [-0.615, 0, 0]. Move the task by the same delta.
    delta = np.asarray([0.165, -0.32, 0.0], dtype=np.float32)
    base_env.agent.robot.set_pose(sapien.Pose(p=[-0.45, -0.32, 0.0]))
    cube_pose = base_env.cube.pose.raw_pose.clone()
    cube_pose[..., :3] += cube_pose.new_tensor(delta)
    base_env.cube.set_pose(Pose.create(cube_pose))


def _rotate_entity_about_table(entity: object, yaw_degrees: float) -> None:
    """Rotate one physical scene entity about the tabletop center."""
    import sapien
    from mani_skill.utils.structs.pose import Pose
    from transforms3d.euler import euler2quat

    if yaw_degrees == 0.0 or entity is None:
        return
    pivot = [-0.135, 0.0, 0.0]
    transform = (
        sapien.Pose(p=pivot)
        * sapien.Pose(q=euler2quat(0.0, 0.0, math.radians(yaw_degrees)))
        * sapien.Pose(p=[-pivot[0], -pivot[1], -pivot[2]])
    )
    wrapped = Pose.create(transform, device=entity.pose.device) * entity.pose
    entity.set_pose(wrapped)


def _apply_workspace_layout(base_env: object, yaw_degrees: float) -> None:
    """Transform recorded task geometry and robot as one coherent workcell."""
    _rotate_entity_about_table(base_env.table_scene.table, yaw_degrees)
    _rotate_entity_about_table(base_env.agent.robot, yaw_degrees)
    _rotate_entity_about_table(base_env.cube, yaw_degrees)


def _camera_eye(
    eye: list[float],
    target: list[float],
    yaw_degrees: float,
    elevation_degrees: float = 0.0,
    distance_scale: float = 1.0,
    topdown_fraction: float = 0.0,
    topdown_terminal_distance_scale: float = 1.0,
) -> list[float]:
    offset = np.asarray(eye, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    radius = float(np.linalg.norm(offset)) * distance_scale
    if radius <= 0 or distance_scale <= 0:
        raise ValueError("Camera distance must be positive")
    azimuth = math.atan2(offset[1], offset[0]) + math.radians(yaw_degrees)
    base_elevation = math.atan2(offset[2], np.linalg.norm(offset[:2]))
    if not 0.0 <= topdown_fraction <= 1.0:
        raise ValueError("camera_topdown_fraction must be in [0, 1]")
    if topdown_terminal_distance_scale <= 0.0:
        raise ValueError("topdown_terminal_distance_scale must be positive")
    radius *= 1.0 + topdown_fraction * (topdown_terminal_distance_scale - 1.0)
    requested_elevation = base_elevation + math.radians(elevation_degrees)
    # Stop just short of 90 degrees so look-at retains a stable image-up axis.
    topdown_elevation = math.radians(88.0)
    elevation = requested_elevation + topdown_fraction * (
        topdown_elevation - requested_elevation
    )
    rotated = radius * np.asarray(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    return (np.asarray(target, dtype=np.float64) + rotated).tolist()


def _set_lighting(base_env: object, specification: dict, profile: dict) -> None:
    import sapien

    ambient = np.asarray(specification["ambient"], dtype=np.float64)
    ambient *= float(profile["ambient_scale"])
    ambient *= np.asarray(profile["color_scale"], dtype=np.float64)
    base_env.scene.set_ambient_light(np.clip(ambient, 0.0, 2.0).tolist())
    directional = list(specification["directional"])
    directions = list(profile["directions"])
    azimuth_offset = math.radians(
        float(specification.get("light_azimuth_offset_degrees", 0.0))
    )
    cos_offset, sin_offset = math.cos(azimuth_offset), math.sin(azimuth_offset)
    directions = [
        [
            cos_offset * float(direction[0]) - sin_offset * float(direction[1]),
            sin_offset * float(direction[0]) + cos_offset * float(direction[1]),
            float(direction[2]),
        ]
        for direction in directions
    ]
    index = 0
    for sub_scene in base_env.scene.sub_scenes:
        for entity in sub_scene.entities:
            for component in entity.components:
                if isinstance(component, sapien.render.RenderDirectionalLightComponent):
                    color = np.asarray(
                        directional[min(index, len(directional) - 1)],
                        dtype=np.float64,
                    )
                    color *= float(profile["intensity_scale"])
                    color *= np.asarray(profile["color_scale"], dtype=np.float64)
                    component.color = np.clip(color, 0.0, 4.0).tolist()
                    direction = directions[min(index, len(directions) - 1)]
                    component.pose = sapien.Pose(
                        q=sapien.math.shortest_rotation([1, 0, 0], direction)
                    )
                    if bool(specification["shadows"]):
                        component.enable_shadow()
                    else:
                        component.disable_shadow()
                    index += 1
    if index == 0:
        raise RuntimeError("ManiSkill scene exposed no directional lights")


def _save_png(path: Path, pixels: np.ndarray) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    Image.fromarray(pixels).save(temporary, format="PNG", compress_level=3)
    temporary.replace(path)


def _entity_actor_ids(entity: object) -> set[int]:
    """Return renderer actor IDs for an entity added after environment reset."""
    value = getattr(entity, "per_scene_id", ())
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return {int(item) for item in np.asarray(value).reshape(-1)}


def _geometry_mask(
    frame: object, extra_excluded_actor_ids: set[int] | None = None
) -> np.ndarray:
    segmentation = np.asarray(frame.segmentation)
    id_map = frame.segmentation_ids.get("id_map", {})
    excluded_ids = {
        int(actor_id)
        for actor_id, metadata in id_map.items()
        if metadata.get("name") in {"ground", "table-workspace", "goal_site"}
        or str(metadata.get("name", "")).startswith("table_surface_")
    }
    excluded_ids.update(extra_excluded_actor_ids or ())
    usable = (segmentation != 0) & ~np.isin(segmentation, list(excluded_ids))
    if segmentation.ndim == 2:
        return usable
    return np.any(usable, axis=tuple(range(2, segmentation.ndim)))


def _save_geometry(
    path: Path,
    frame: object,
    job: dict,
    extra_excluded_actor_ids: set[int] | None = None,
) -> None:
    if path.is_file():
        return
    depth = np.asarray(frame.depth_metres, dtype=np.float32).squeeze()
    mask = _geometry_mask(frame, extra_excluded_actor_ids)
    vertical_offset = round(
        depth.shape[0] * float(job.get("foreground_vertical_offset_fraction", 0.0))
    )
    if vertical_offset:
        shifted_depth = np.zeros_like(depth)
        shifted_mask = np.zeros_like(mask)
        shifted_depth[vertical_offset:] = depth[:-vertical_offset]
        shifted_mask[vertical_offset:] = mask[:-vertical_offset]
        depth, mask = shifted_depth, shifted_mask
    target_size = (int(job["target_width"]), int(job["target_height"]))
    if (depth.shape[1], depth.shape[0]) != target_size:
        depth = np.asarray(
            Image.fromarray(depth, mode="F").resize(
                target_size, Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )
        mask = (
            np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize(
                    target_size, Image.Resampling.NEAREST
                )
            )
            > 0
        )
    depth = np.where(mask, depth, 0.0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, depth_metres=depth, dynamic_mask=mask)
    temporary.replace(path)


@lru_cache(maxsize=8)
def _background(
    panorama_path: str,
    width: int,
    height: int,
    yaw_degrees: float,
    elevation_degrees: float,
    appearance: str,
    brightness: float = 1.0,
    color_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    camera_translation_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    shell_radius_metres: float = 0.0,
) -> Image.Image:
    """Project an equirectangular panorama through a 90-degree camera."""
    panorama = np.asarray(Image.open(panorama_path).convert("RGB"), dtype=np.float32)
    source_height, source_width = panorama.shape[:2]
    yaw = math.radians(yaw_degrees)
    pitch = math.radians(elevation_degrees)

    # Camera basis in a world frame with +Z up. Positive image Y and positive
    # pitch both look downward, matching equirectangular image coordinates.
    forward = np.asarray(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            -math.sin(pitch),
        ],
        dtype=np.float32,
    )
    right = np.asarray([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float32)
    down = np.asarray(
        [
            -math.sin(pitch) * math.cos(yaw),
            -math.sin(pitch) * math.sin(yaw),
            -math.cos(pitch),
        ],
        dtype=np.float32,
    )
    screen_x = ((np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0)[None, :]
    screen_y = ((np.arange(height, dtype=np.float32) + 0.5) / height * 2.0 - 1.0)[
        :, None
    ]
    aspect = float(width) / float(height)
    screen_x *= aspect
    direction = np.empty((height, width, 3), dtype=np.float32)
    for axis in range(3):
        direction[..., axis] = (
            forward[axis] + screen_x * right[axis] + screen_y * down[axis]
        )
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(1e-7)

    # A panorama normally assumes a fixed optical center. For an orbiting
    # camera, approximate the single captured room as a textured spherical
    # shell so camera translation produces coherent (if approximate) parallax.
    if shell_radius_metres > 0.0:
        origin = np.asarray(camera_translation_xyz, dtype=np.float32)
        origin_norm_squared = float(np.dot(origin, origin))
        if origin_norm_squared >= shell_radius_metres**2:
            raise ValueError("Camera must remain inside the background shell")
        projection = np.sum(direction * origin[None, None, :], axis=-1)
        distance = -projection + np.sqrt(
            np.maximum(
                projection**2 + shell_radius_metres**2 - origin_norm_squared,
                0.0,
            )
        )
        direction = origin[None, None, :] + distance[..., None] * direction
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(1e-7)

    longitude = np.arctan2(direction[..., 1], direction[..., 0])
    latitude_down = np.arcsin(np.clip(-direction[..., 2], -1.0, 1.0))
    source_x = np.mod(
        (0.5 + longitude / (2.0 * math.pi)) * source_width,
        source_width,
    )
    source_y = np.clip(
        (0.5 + latitude_down / math.pi) * source_height,
        0.0,
        source_height - 1.0,
    )
    x0 = np.floor(source_x).astype(np.int32)
    y0 = np.floor(source_y).astype(np.int32)
    x1 = (x0 + 1) % source_width
    y1 = np.minimum(y0 + 1, source_height - 1)
    wx = (source_x - x0)[..., None]
    wy = (source_y - y0)[..., None]
    top = panorama[y0, x0] * (1.0 - wx) + panorama[y0, x1] * wx
    bottom = panorama[y1, x0] * (1.0 - wx) + panorama[y1, x1] * wx
    crop = Image.fromarray(
        np.clip(top * (1.0 - wy) + bottom * wy, 0, 255).astype(np.uint8)
    )
    if appearance == "dark":
        crop = ImageEnhance.Brightness(crop).enhance(0.24)
        values = np.asarray(crop, dtype=np.float32)
        values *= np.asarray([0.78, 0.88, 1.08], dtype=np.float32)
        crop = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))
    elif appearance == "red-light":
        crop = ImageEnhance.Brightness(crop).enhance(0.30)
        values = np.asarray(crop, dtype=np.float32)
        values *= np.asarray([1.30, 0.32, 0.25], dtype=np.float32)
        crop = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))
    if brightness != 1.0 or color_scale != (1.0, 1.0, 1.0):
        values = np.asarray(crop, dtype=np.float32)
        values *= float(brightness)
        values *= np.asarray(color_scale, dtype=np.float32)
        crop = Image.fromarray(np.clip(values, 0, 255).astype(np.uint8))
    return crop


def _room_floor_texture(root: Path) -> Path:
    """Create a neutral, non-repeating-looking epoxy floor texture."""
    destination = root / "epoxy_floor.png"
    if destination.is_file():
        return destination
    size = 1024
    rng = np.random.default_rng(20260903)
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.asarray([0.43, 0.45, 0.47], dtype=np.float32)
    noise = rng.normal(0.0, 0.018, (size, size, 1)).astype(np.float32)
    broad = 0.012 * np.sin(xx * 0.021)[:, :, None]
    image = np.clip(base + noise + broad, 0.0, 1.0)
    # Wide, subtle slab joints read as a real floor rather than a simulator grid.
    joints = ((xx % 510 < 3) | (yy % 510 < 3))[..., None]
    image = np.where(joints, image * 0.72, image)
    rgba = np.empty((size, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    _save_png(destination, rgba)
    return destination


def _hide_default_ground(base_env: object) -> None:
    """Hide ManiSkill's debug-grid ground while retaining its collision plane."""
    import sapien

    for actor in getattr(base_env, "segmentation_id_map", {}).values():
        if str(getattr(actor, "name", "")) != "ground":
            continue
        for raw_actor in getattr(actor, "_objs", [actor]):
            entity = getattr(raw_actor, "entity", raw_actor)
            for component in getattr(entity, "components", ()):
                if isinstance(component, sapien.render.RenderBodyComponent):
                    component.visibility = 0


def _install_room_geometry(base_env: object, job: dict) -> list[object]:
    """Install a world-fixed floor and photographic back wall for true parallax."""
    from transforms3d.euler import euler2quat

    root = Path(job["asset_root"]) / "assets" / "room"
    floor_texture = _room_floor_texture(root)
    _hide_default_ground(base_env)
    floor = _build_visual_box(
        base_env,
        [5.0, 5.0, 0.015],
        [0.43, 0.45, 0.47, 1.0],
        0.72,
        0.0,
        "room_floor",
        [0.0, 0.0, -0.015],
        str(floor_texture),
    )
    if bool(job.get("room_keep_environment_map", False)):
        return [floor]
    camera_horizontal = np.asarray(job["camera_eye_xyz"][:2], dtype=np.float64)
    camera_horizontal /= np.linalg.norm(camera_horizontal)
    wall_center_xy = -2.15 * camera_horizontal
    wall_yaw = math.atan2(float(camera_horizontal[1]), float(camera_horizontal[0]))
    wall = _build_visual_box(
        base_env,
        [0.018, 5.0, 1.55],
        [0.78, 0.80, 0.82, 1.0],
        0.88,
        0.0,
        "room_photo_wall",
        [float(wall_center_xy[0]), float(wall_center_xy[1]), 1.55],
        None,
        list(euler2quat(0.0, 0.0, wall_yaw)),
    )
    normal = camera_horizontal
    tangent = np.asarray([-normal[1], normal[0]], dtype=np.float64)
    quaternion = list(euler2quat(0.0, 0.0, wall_yaw))
    room_entities = [floor, wall]
    baseboard_xy = wall_center_xy + 0.040 * normal
    room_entities.append(
        _build_visual_box(
            base_env,
            [0.025, 5.0, 0.055],
            [0.18, 0.20, 0.22, 1.0],
            0.55,
            0.05,
            "room_baseboard",
            [float(baseboard_xy[0]), float(baseboard_xy[1]), 0.055],
            None,
            quaternion,
        )
    )
    for index, tangent_offset in enumerate((-1.15, 0.0, 1.15)):
        panel_xy = wall_center_xy + 0.045 * normal + tangent_offset * tangent
        room_entities.append(
            _build_visual_box(
                base_env,
                [0.026, 0.47, 0.48],
                [0.075, 0.13, 0.18, 1.0],
                0.20,
                0.12,
                f"room_window_panel_{index}",
                [float(panel_xy[0]), float(panel_xy[1]), 1.45],
                None,
                quaternion,
            )
        )
    return room_entities


def _composite_background(frame: object, job: dict, specification: dict) -> np.ndarray:
    foreground = Image.fromarray(frame.rgb).convert("RGB")
    segmentation = np.asarray(frame.segmentation)
    id_map = frame.segmentation_ids.get("id_map", {})
    background_ids = {
        int(actor_id)
        for actor_id, metadata in id_map.items()
        if metadata.get("name") == "ground"
    }
    if bool(job.get("preserve_ground_geometry", False)):
        background_ids.clear()
    if segmentation.ndim == 2:
        occupied = (segmentation != 0) & ~np.isin(segmentation, list(background_ids))
    else:
        occupied = np.any(
            (segmentation != 0) & ~np.isin(segmentation, list(background_ids)),
            axis=tuple(range(2, segmentation.ndim)),
        )
    mask = Image.fromarray((occupied.astype(np.uint8) * 255), mode="L")
    topdown_fraction = float(specification.get("camera_topdown_fraction", 0.0))
    base_offset_fraction = float(job.get("foreground_vertical_offset_fraction", 0.0))
    terminal_offset_fraction = float(
        job.get(
            "foreground_topdown_vertical_offset_fraction",
            base_offset_fraction,
        )
    )
    offset_fraction = base_offset_fraction + topdown_fraction * (
        terminal_offset_fraction - base_offset_fraction
    )
    vertical_offset = round(foreground.height * offset_fraction)
    if vertical_offset:
        shifted_foreground = Image.new("RGB", foreground.size)
        shifted_foreground.paste(foreground, (0, vertical_offset))
        shifted_mask = Image.new("L", mask.size)
        shifted_mask.paste(mask, (0, vertical_offset))
        foreground, mask = shifted_foreground, shifted_mask
    mask = mask.filter(
        ImageFilter.GaussianBlur(radius=0.65 * float(job["supersample"]))
    )
    backdrop = _background(
        job["background_panorama"],
        foreground.width,
        foreground.height,
        float(
            specification.get(
                "background_yaw_degrees",
                specification["camera_yaw_degrees"],
            )
        ),
        float(
            specification.get(
                "background_elevation_degrees",
                specification.get("camera_elevation_degrees", 0.0),
            )
        ),
        str(specification["appearance"]),
        float(specification.get("background_brightness", 1.0)),
        tuple(
            float(value)
            for value in specification.get("background_color_scale", [1.0, 1.0, 1.0])
        ),
        tuple(
            float(value)
            for value in specification.get(
                "background_camera_translation_xyz", [0.0, 0.0, 0.0]
            )
        ),
        float(job.get("background_shell_radius_metres", 0.0)),
    )
    composite = Image.composite(foreground, backdrop, mask)
    target_size = (int(job["target_width"]), int(job["target_height"]))
    if composite.size != target_size:
        composite = composite.resize(target_size, Image.Resampling.LANCZOS)
    return np.asarray(composite)


def _render_episode(job: dict) -> dict:
    from mani_skill.utils import sapien_utils
    from native_replay import NativeManiSkillRenderer, _capture_frame

    renderer = NativeManiSkillRenderer(job["trajectory_h5"], job["trajectory_metadata"])
    episode_id = int(job["episode_id"])
    _, h5py, trajectory_utils = renderer._imports()
    states = renderer._states(episode_id, h5py, trajectory_utils)
    row = renderer.rows[episode_id]
    scene_variant = job["scene_variant"]
    rendered = 0
    condition_groups: dict[tuple[float, float, float, float], list[str]] = defaultdict(
        list
    )
    for condition in job["states_by_condition"]:
        specification = job["render_conditions"][condition]
        camera = (
            float(specification["camera_yaw_degrees"]),
            float(specification.get("camera_elevation_degrees", 0.0)),
            float(specification.get("camera_distance_scale", 1.0)),
            float(specification.get("camera_topdown_fraction", 0.0)),
        )
        condition_groups[camera].append(condition)

    for (
        yaw,
        elevation,
        distance_scale,
        topdown_fraction,
    ), conditions in condition_groups.items():
        camera_eye = job["camera_eye_xyz"]
        camera_target = job["camera_target_xyz"]
        if bool(scene_variant["two_arms"]):
            camera_eye = job.get("two_arm_camera_eye_xyz", camera_eye)
            camera_target = job.get("two_arm_camera_target_xyz", camera_target)
        eye = _camera_eye(
            camera_eye,
            camera_target,
            yaw,
            elevation,
            distance_scale,
            topdown_fraction,
            float(job.get("topdown_terminal_distance_scale", 1.0)),
        )
        camera_delta = np.asarray(eye, dtype=np.float64) - np.asarray(
            camera_eye, dtype=np.float64
        )
        forward_xy = np.asarray(camera_target[:2], dtype=np.float64) - np.asarray(
            camera_eye[:2], dtype=np.float64
        )
        forward_xy /= np.linalg.norm(forward_xy)
        # Image-right is forward x world-up. The opposite handedness here was
        # making panorama parallax move against the rendered camera orbit.
        right_xy = np.asarray([forward_xy[1], -forward_xy[0]])
        background_camera_translation_xyz = [
            float(np.dot(camera_delta[:2], forward_xy)),
            float(np.dot(camera_delta[:2], right_xy)),
            float(camera_delta[2]),
        ]
        pose = sapien_utils.look_at(eye, camera_target)
        base_offset = np.asarray(camera_eye, dtype=np.float64) - np.asarray(
            camera_target, dtype=np.float64
        )
        base_elevation = math.atan2(
            float(base_offset[2]), float(np.linalg.norm(base_offset[:2]))
        )
        requested_elevation = base_elevation + math.radians(elevation)
        effective_elevation = requested_elevation + topdown_fraction * (
            math.radians(88.0) - requested_elevation
        )
        background_elevation_degrees = math.degrees(effective_elevation)
        env = renderer._make_env(
            row,
            int(job["render_width"]),
            int(job["render_height"]),
            camera_pose=pose,
            enable_shadow=True,
        )
        try:
            base = env.unwrapped
            room_surfaces = (
                _install_room_geometry(base, job)
                if bool(job.get("install_room_geometry", False))
                else []
            )
            table_surface = _install_table_surface(
                base,
                int(scene_variant["table_style_index"]),
                episode_id,
                int(job["seed"]),
                job,
            )
            static_surface_actor_ids = _entity_actor_ids(table_surface)
            for room_surface in room_surfaces:
                static_surface_actor_ids.update(_entity_actor_ids(room_surface))
            target_cube, target_half_size, table_props = _install_episode_objects(
                base, episode_id, int(job["seed"]), job
            )
            workspace_yaw = float(scene_variant["workspace_yaw_degrees"])
            _rotate_entity_about_table(table_surface, workspace_yaw)
            for table_prop in table_props:
                _rotate_entity_about_table(table_prop, workspace_yaw)
            second_arm = None
            if bool(scene_variant["two_arms"]):
                second_arm = _install_second_arm(base, episode_id)
            robot_style_index = int(scene_variant["robot_style_index"])
            _style_robot(base.agent.robot, robot_style_index)
            if second_arm is not None:
                _style_robot(second_arm, robot_style_index)
            for condition in conditions:
                specification = job["render_conditions"][condition]
                _set_lighting(base, specification, scene_variant["lighting"])
                projected_specification = {
                    **specification,
                    # Orbiting the camera +yaw moves fixed background content
                    # toward negative image longitude.
                    "background_yaw_degrees": -float(
                        specification["camera_yaw_degrees"]
                    ),
                    "background_elevation_degrees": background_elevation_degrees,
                    "background_camera_translation_xyz": (
                        background_camera_translation_xyz
                    ),
                }
                for state_index in job["states_by_condition"][condition]:
                    destination = (
                        Path(job["render_root"])
                        / f"episode_{episode_id:06d}"
                        / condition
                        / f"{state_index:06d}.png"
                    )
                    geometry_destination = (
                        destination.parent / "geometry" / f"{state_index:06d}.npz"
                    )
                    if destination.is_file() and (
                        not bool(job["save_geometry"]) or geometry_destination.is_file()
                    ):
                        continue
                    base.set_state_dict(states[int(state_index)])
                    if second_arm is not None:
                        _place_primary_for_two_arm_scene(base)
                    else:
                        _apply_workspace_layout(base, workspace_yaw)
                    _track_target_cube(base, target_cube, target_half_size)
                    if second_arm is not None:
                        _animate_second_arm(second_arm, int(state_index), episode_id)
                    light_schedule = specification.get("lighting_by_frame")
                    if light_schedule is not None:
                        frame_specification = {
                            **specification,
                            **light_schedule[str(int(state_index))],
                        }
                        _set_lighting(
                            base, frame_specification, scene_variant["lighting"]
                        )
                    frame = _capture_frame(base, int(state_index), "base_camera")
                    pixels = _composite_background(frame, job, projected_specification)
                    _save_png(destination, pixels)
                    if bool(job["save_geometry"]):
                        _save_geometry(
                            geometry_destination,
                            frame,
                            job,
                            static_surface_actor_ids,
                        )
                    rendered += 1
        finally:
            env.close()
    return {"episode_id": episode_id, "rendered": rendered}
