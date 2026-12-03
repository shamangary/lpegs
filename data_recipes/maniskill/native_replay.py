"""Exact-state ManiSkill replay and deterministic RGB/depth/segment export."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def jsonable(value: Any) -> Any:
    """Convert tensor/NumPy trees to finite, portable JSON values."""

    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if isinstance(value, Mapping):
        return {str(key): jsonable(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [jsonable(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("native export contains a non-finite floating-point value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"cannot serialize native export value of type {type(value).__name__}"
    )


def strip_single_batch(value: Any) -> Any:
    """Convert tensor trees and remove one simulator environment batch axis."""

    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        return value[0] if value.ndim and value.shape[0] == 1 else value
    if isinstance(value, Mapping):
        return {str(key): strip_single_batch(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(strip_single_batch(child) for child in value)
    if isinstance(value, list):
        return [strip_single_batch(child) for child in value]
    return value


@dataclass(frozen=True)
class RenderedManiSkillFrame:
    state_index: int
    rgb: np.ndarray
    depth_metres: np.ndarray
    segmentation: np.ndarray
    robot_state: Mapping[str, Any]
    camera_parameters: Mapping[str, Any]
    segmentation_ids: Mapping[str, Any]


class ManiSkillDependencyError(RuntimeError):
    """Raised when the pinned simulator export runtime is absent."""


def _episode_rows(
    metadata_path: Path,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("episodes"), list):
        raise ValueError(f"{metadata_path} does not contain an episodes list")
    rows: dict[int, dict[str, Any]] = {}
    for ordinal, row in enumerate(payload["episodes"]):
        if not isinstance(row, dict):
            raise ValueError(f"episode row {ordinal} is not a mapping")
        episode_id = int(row.get("episode_id", ordinal))
        rows[episode_id] = row
    return payload, rows


def _joint_names(base_env: Any) -> tuple[str, ...]:
    joints = getattr(getattr(base_env.agent, "robot", None), "active_joints", ())
    return tuple(
        str(getattr(joint, "name", f"joint_{index}"))
        for index, joint in enumerate(joints)
    )


def _segmentation_ids(base_env: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    mapping = getattr(base_env, "segmentation_id_map", {})
    if isinstance(mapping, Mapping):
        # Avoid ``str(entity)``: some SAPIEN objects include a process-specific
        # address, which would make a byte-identical rerun impossible.
        result["id_map"] = {
            str(key): {
                "entity_type": f"{type(value).__module__}.{type(value).__qualname__}",
                "name": str(getattr(value, "name", "")),
            }
            for key, value in mapping.items()
        }
    obj = getattr(base_env, "cube", None)
    if obj is None:
        obj = getattr(base_env, "obj", None)
    if obj is not None and hasattr(obj, "per_scene_id"):
        result["cube_actor_ids"] = jsonable(strip_single_batch(obj.per_scene_id))
    robot = getattr(getattr(base_env, "agent", None), "robot", None)
    links = getattr(robot, "links", ()) if robot is not None else ()
    link_ids: dict[str, Any] = {}
    for index, link in enumerate(links):
        if hasattr(link, "per_scene_id"):
            link_ids[str(getattr(link, "name", f"link_{index}"))] = jsonable(
                strip_single_batch(link.per_scene_id)
            )
    result["robot_link_actor_ids"] = link_ids
    result["gripper_link_actor_ids"] = {
        name: value
        for name, value in link_ids.items()
        if "finger" in name.lower() or "hand" in name.lower()
    }
    return result


def _depth_metres(value: Any) -> np.ndarray:
    depth = np.asarray(strip_single_batch(value))
    if depth.dtype.kind in "iu":
        return depth.astype(np.float32) / 1000.0
    depth = depth.astype(np.float32)
    if not np.isfinite(depth).all():
        raise ValueError("ManiSkill depth contains non-finite values")
    return depth


def _robot_state(obs: Mapping[str, Any], base_env: Any) -> dict[str, Any]:
    agent = strip_single_batch(obs.get("agent", {}))
    extra = strip_single_batch(obs.get("extra", {}))
    if not isinstance(agent, Mapping) or not isinstance(extra, Mapping):
        raise ValueError("ManiSkill state_dict observation lacks agent/extra mappings")
    if "qpos" not in agent or "tcp_pose" not in extra or "obj_pose" not in extra:
        raise ValueError("ManiSkill state export requires qpos, tcp_pose, and obj_pose")
    qpos = np.asarray(agent["qpos"])
    names = _joint_names(base_env)
    finger_indices = tuple(
        index for index, name in enumerate(names) if "finger_joint" in name.lower()
    )
    if not finger_indices and qpos.size >= 2:
        finger_indices = (qpos.size - 2, qpos.size - 1)
    gripper_qpos = qpos[list(finger_indices)] if finger_indices else np.asarray([])
    return {
        "agent": jsonable(agent),
        "tcp_pose": jsonable(extra["tcp_pose"]),
        "cube_pose": jsonable(extra["obj_pose"]),
        "extra": jsonable(extra),
        "joint_names": list(names),
        "gripper_joint_indices": list(finger_indices),
        "gripper_qpos": jsonable(gripper_qpos),
        "gripper_aperture": float(gripper_qpos.sum()) if gripper_qpos.size else None,
    }


def _capture_frame(
    base_env: Any, state_index: int, camera: str
) -> RenderedManiSkillFrame:
    obs = base_env.get_obs()
    if not isinstance(obs, Mapping):
        raise ValueError("ManiSkill get_obs() did not return a mapping")
    sensor_data = obs.get("sensor_data")
    sensor_param = obs.get("sensor_param")
    if not isinstance(sensor_data, Mapping) or camera not in sensor_data:
        raise ValueError(f"ManiSkill observation lacks sensor_data.{camera}")
    if not isinstance(sensor_param, Mapping) or camera not in sensor_param:
        raise ValueError(f"ManiSkill observation lacks sensor_param.{camera}")
    frame = sensor_data[camera]
    if not isinstance(frame, Mapping):
        raise ValueError(f"ManiSkill sensor_data.{camera} is not a mapping")
    for modality in ("rgb", "depth", "segmentation"):
        if modality not in frame:
            raise ValueError(f"ManiSkill sensor_data.{camera} lacks {modality}")
    rgb = np.asarray(strip_single_batch(frame["rgb"]), dtype=np.uint8)
    segmentation = np.asarray(strip_single_batch(frame["segmentation"]))
    return RenderedManiSkillFrame(
        state_index=state_index,
        rgb=rgb,
        depth_metres=_depth_metres(frame["depth"]),
        segmentation=segmentation,
        robot_state=_robot_state(obs, base_env),
        camera_parameters=jsonable(strip_single_batch(sensor_param[camera])),
        segmentation_ids=_segmentation_ids(base_env),
    )


class NativeManiSkillRenderer:
    """Thin adapter around ManiSkill's official exact-state replay API."""

    def __init__(self, trajectory_path: str | Path, metadata_path: str | Path):
        self.trajectory_path = Path(trajectory_path).resolve()
        self.metadata_path = Path(metadata_path).resolve()
        self.metadata, self.rows = _episode_rows(self.metadata_path)

    @staticmethod
    def _imports() -> tuple[Any, Any, Any]:
        try:
            import gymnasium as gym  # type: ignore
            import h5py  # type: ignore
            import mani_skill.envs  # noqa: F401  # type: ignore
            from mani_skill.trajectory import utils as trajectory_utils  # type: ignore
        except ImportError as exc:  # pragma: no cover - simulator environment only
            raise ManiSkillDependencyError(
                "native ManiSkill export requires gymnasium, h5py, mani-skill, SAPIEN, "
                "and a working Vulkan device"
            ) from exc
        return gym, h5py, trajectory_utils

    def _make_env(
        self,
        row: Mapping[str, Any],
        width: int,
        height: int,
        *,
        camera_pose: Any | None = None,
        enable_shadow: bool = False,
    ) -> Any:
        gym, _, _ = self._imports()
        from mani_skill.envs.utils.system import (
            backend as backend_utils,  # type: ignore
        )

        env_info = self.metadata.get("env_info")
        if not isinstance(env_info, Mapping):
            raise ValueError("ManiSkill trajectory JSON lacks env_info")
        env_id = str(env_info.get("env_id"))
        if env_id != "PickCube-v1":
            raise ValueError(f"expected PickCube-v1 trajectory, got {env_id!r}")
        kwargs = copy.deepcopy(env_info.get("env_kwargs", {}))
        if not isinstance(kwargs, dict):
            raise ValueError("ManiSkill env_info.env_kwargs must be a mapping")
        sensor_configs: dict[str, Any] = {"width": width, "height": height}
        if camera_pose is not None:
            sensor_configs["base_camera"] = {"pose": camera_pose}
        kwargs.update(
            obs_mode="state_dict+rgb+depth+segmentation",
            render_mode=None,
            num_envs=1,
            sensor_configs=sensor_configs,
            enable_shadow=enable_shadow,
        )
        # The official replay utility constructs the environment with each
        # demonstration's original controller.  Preserve that behavior even
        # though this exporter jumps directly to stored environment states.
        if row.get("control_mode") is not None:
            kwargs["control_mode"] = str(row["control_mode"])
        kwargs.setdefault("sim_backend", "physx_cpu")
        # ManiSkill 3.0.1 splits every backend string on `:`, which prevents
        # its documented pass-through branch from accepting SAPIEN's `pci:0`
        # alias. Register a narrowly scoped alias before environment creation.
        # On the frozen compute host this selects Mesa llvmpipe: the H100 has
        # no graphics/Vulkan queue, while software Vulkan still preserves the
        # exact requested resolution and sensor modalities.
        backend_utils.render_backend_name_mapping["vggt_lavapipe"] = "pci:0"
        kwargs.setdefault("render_backend", "vggt_lavapipe")
        env = gym.make(env_id, **kwargs)
        reset_kwargs = copy.deepcopy(row.get("reset_kwargs", {}))
        if not isinstance(reset_kwargs, dict):
            raise ValueError("ManiSkill reset_kwargs must be a mapping")
        expected_seed = int(row["episode_seed"])
        seed = reset_kwargs.get("seed", expected_seed)
        if isinstance(seed, list):
            if len(seed) != 1:
                raise ValueError("ManiSkill replay seed list must have length one")
            seed = seed[0]
        if int(seed) != expected_seed:
            raise ValueError(
                f"episode seed mismatch: metadata={expected_seed}, reset_kwargs={seed}"
            )
        reset_kwargs["seed"] = expected_seed
        env.reset(**reset_kwargs)
        return env

    def _states(self, episode_id: int, h5py: Any, trajectory_utils: Any) -> list[Any]:
        with h5py.File(self.trajectory_path, "r") as handle:
            key = f"traj_{episode_id}"
            if key not in handle or "env_states" not in handle[key]:
                raise ValueError(f"trajectory HDF5 lacks {key}/env_states")
            return trajectory_utils.dict_to_list_of_dicts(handle[key]["env_states"])
