"""Validated configuration; hardware identities and conventions are never inferred."""
from dataclasses import dataclass, field, fields
from pathlib import Path
import math
import re

import yaml


DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


@dataclass(frozen=True)
class DeviceConfig:
    serial: str
    name: str
    color: tuple[int, int, int]
    offset: tuple[float, float, float]
    pose_endpoint: str
    image_endpoint: str
    pose_convention: str = "T_cw"
    swap_eyes: bool = False
    role: str = ""
    calibration: str = ""


@dataclass(frozen=True)
class AprilGridSettings:
    enabled: bool = False
    mode: str = "hand_marker"  # legacy recordings/configs; shipped config uses environment_board
    target: str = ""
    family: str = "tag36h11"
    # Size at which K was calibrated, NOT the JPEG preview size or legacy
    # Camera.width/height fields used by the ORB viewer.
    calibration_size: tuple[int, int] = (1280, 1024)
    detection_fps: float = 8.0
    pose_tolerance: float = 0.25
    max_result_age: float = 1.0
    max_reprojection_error: float = 3.0
    min_tags: int = 6
    confirm_frames: int = 8
    confirm_seconds: float = 1.0
    confirm_window: float = 2.0
    translation_spread_m: float = 0.03
    rotation_spread_deg: float = 3.0


@dataclass(frozen=True)
class Settings:
    image_fps: float = 15.0
    pose_fps: float = 30.0
    stale_seconds: float = 1.5
    status_period: float = 0.5
    queue_capacity: int = 128
    chunk_points: int = 64
    trajectory_chunks: int = 128
    trajectory_seconds: float = 5.0
    axis_length: float = 0.18
    viewer_memory: str = "2GiB"
    server_memory: str = "256MiB"
    viewer_port: int = 9876
    timestamp_endian: str = "little"


@dataclass(frozen=True)
class InitialPose:
    position_m: tuple[float, float, float] = (0., 0., 0.)
    # Optical camera axes: X right, Y down, Z forward. Rx(-110 deg)
    # makes the camera look along world +Y and 20 degrees downward.
    quaternion_xyzw: tuple[float, float, float, float] = (-.8191520442889918, 0., 0., .5735764363510462)


@dataclass(frozen=True)
class PresetSettings:
    enabled: bool = False
    head: InitialPose = field(default_factory=InitialPose)
    left_hand: InitialPose = field(default_factory=lambda: InitialPose((-.25, .30, -.331)))
    right_hand: InitialPose = field(default_factory=lambda: InitialPose((.25, .30, -.331)))


@dataclass(frozen=True)
class SkeletonSettings:
    enabled: bool = True
    shoulder_width_m: float = .44
    head_to_neck_m: float = .18
    neck_back_m: float = .04
    neck_to_shoulder_m: float = .04
    upper_arm_m: float = .32
    forearm_m: float = .30


@dataclass(frozen=True)
class Config:
    devices: tuple[DeviceConfig, ...]
    settings: Settings
    aprilgrid: AprilGridSettings = field(default_factory=AprilGridSettings)
    preset: PresetSettings = field(default_factory=PresetSettings)
    skeleton: SkeletonSettings = field(default_factory=SkeletonSettings)


def _keys(data, cls):
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__} 必须是映射")
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{cls.__name__} 未知字段: {sorted(unknown)}")


def skeleton_settings(raw):
    _keys(raw, SkeletonSettings)
    result = SkeletonSettings(**raw)
    if type(result.enabled) is not bool:
        raise ValueError("skeleton.enabled 必须是布尔值")
    for name in ("shoulder_width_m", "head_to_neck_m", "neck_back_m", "neck_to_shoulder_m", "upper_arm_m", "forearm_m"):
        value = getattr(result, name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"skeleton.{name} 必须为有限正数，单位米")
    return result


def load_config(path=DEFAULT_CONFIG) -> Config:
    try:
        with Path(path).open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"YAML 格式错误: {exc}") from exc
    if not isinstance(data, dict) or set(data) - {"devices", "settings", "aprilgrid", "preset", "skeleton"}:
        raise ValueError("配置顶层只能包含 devices、settings、aprilgrid、preset 和 skeleton")
    skeleton = skeleton_settings(data.get("skeleton", {}))
    directory = Path(path).resolve().parent
    raw_preset = data.get("preset", {})
    _keys(raw_preset, PresetSettings)
    if type(raw_preset.get("enabled", False)) is not bool:
        raise ValueError("preset.enabled 必须是布尔值")
    preset_values = {"enabled": raw_preset.get("enabled", False)}
    for role in ("head", "left_hand", "right_hand"):
        raw = raw_preset.get(role, {})
        _keys(raw, InitialPose)
        defaults = getattr(PresetSettings(), role)
        values = {}
        for key, n in (("position_m", 3), ("quaternion_xyzw", 4)):
            value = raw.get(key, getattr(defaults, key))
            if (not isinstance(value, (list, tuple)) or len(value) != n or
                    any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value)):
                raise ValueError(f"preset.{role}.{key} 必须是 {n} 个有限数值")
            values[key] = tuple(value)
        length = math.hypot(*values["quaternion_xyzw"])
        if not .999 <= length <= 1.001:
            raise ValueError(f"preset.{role}.quaternion_xyzw 必须为单位四元数")
        values["quaternion_xyzw"] = tuple(x/length for x in values["quaternion_xyzw"])
        preset_values[role] = InitialPose(**values)
    preset = PresetSettings(**preset_values)
    raw_grid = data.get("aprilgrid", {})
    _keys(raw_grid, AprilGridSettings)
    grid = AprilGridSettings(**raw_grid)
    if type(grid.enabled) is not bool:
        raise ValueError("aprilgrid.enabled 必须是布尔值")
    if preset.enabled and grid.enabled:
        raise ValueError("preset 和 aprilgrid 不能同时启用")
    if grid.mode not in {"hand_marker", "environment_board"}:
        raise ValueError("aprilgrid.mode must be hand_marker or environment_board")
    for name in ("detection_fps", "pose_tolerance", "max_result_age", "max_reprojection_error",
                 "confirm_seconds", "confirm_window", "translation_spread_m", "rotation_spread_deg"):
        value = getattr(grid, name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"aprilgrid.{name} 必须为有限正数")
    if any(type(getattr(grid, k)) is not int or getattr(grid, k) < 4 for k in ("min_tags", "confirm_frames")):
        raise ValueError("min_tags and confirm_frames must be integers >= 4")
    if grid.confirm_window < grid.confirm_seconds:
        raise ValueError("confirm_window must cover confirm_seconds")
    if (not isinstance(grid.calibration_size, (tuple, list)) or len(grid.calibration_size) != 2
            or any(type(x) is not int or x <= 0 for x in grid.calibration_size)):
        raise ValueError("aprilgrid.calibration_size 必须是标定原图的 [宽, 高]")
    if grid.family not in {"tag16h5", "tag25h9", "tag36h10", "tag36h11"}:
        raise ValueError("Unsupported AprilTag family")
    if not isinstance(grid.target, str) or (grid.enabled and not grid.target):
        raise ValueError("启用 AprilGrid 时必须配置 target 文件")
    grid = AprilGridSettings(**{**raw_grid, "calibration_size": tuple(grid.calibration_size),
        "target": str((directory / grid.target).resolve()) if grid.target else ""})
    raw_settings = data.get("settings", {})
    _keys(raw_settings, Settings)
    settings = Settings(**raw_settings)
    for name in ("image_fps", "pose_fps", "stale_seconds", "status_period", "axis_length", "trajectory_seconds"):
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须为有限正数")
    for name in ("queue_capacity", "chunk_points", "trajectory_chunks", "viewer_port"):
        value = getattr(settings, name)
        if type(value) is not int or value < 2:
            raise ValueError(f"{name} 必须是 >= 2 的整数")
    if settings.viewer_port > 65535:
        raise ValueError("viewer_port 超出端口范围")
    for name in ("viewer_memory", "server_memory"):
        value = getattr(settings, name)
        if not isinstance(value, str) or not re.fullmatch(r"[1-9]\d*(?:MiB|GiB|MB|GB)", value):
            raise ValueError(f"{name} 应类似 2GiB 或 256MiB")
    if settings.timestamp_endian not in {"little", "big"}:
        raise ValueError("timestamp_endian 必须是 little 或 big")
    devices = []
    serials, endpoints, roles = set(), set(), set()
    raw_devices = data.get("devices")
    if not isinstance(raw_devices, list) or not raw_devices:
        raise ValueError("devices 不能为空")
    for raw in raw_devices:
        _keys(raw, DeviceConfig)
        try:
            device = DeviceConfig(**raw)
        except TypeError as exc:
            raise ValueError(f"设备缺少必要字段: {exc}") from exc
        if not isinstance(device.serial, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", device.serial):
            raise ValueError("serial 只能包含字母、数字、下划线、连字符")
        if device.serial in serials:
            raise ValueError(f"重复 SN: {device.serial}")
        if not isinstance(device.name, str) or not device.name.strip():
            raise ValueError("设备 name 不能为空")
        if not isinstance(device.color, (tuple, list)) or len(device.color) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in device.color):
            raise ValueError("color 必须是三个 0..255 的整数")
        if not isinstance(device.offset, (tuple, list)) or len(device.offset) != 3 or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in device.offset):
            raise ValueError("offset 必须是三个有限数值，单位米")
        if device.pose_convention not in {"T_cw", "T_wc"}:
            raise ValueError("pose_convention 必须是 T_cw 或 T_wc")
        if type(device.swap_eyes) is not bool:
            raise ValueError("swap_eyes 必须是布尔值")
        if device.role not in {"", "head", "left_hand", "right_hand"}:
            raise ValueError("role 必须是 head、left_hand 或 right_hand")
        if preset.enabled and not device.role:
            raise ValueError("预设起点模式要求每台设备设置 role")
        if device.role and device.role in roles:
            raise ValueError(f"重复角色: {device.role}")
        roles.add(device.role)
        if not isinstance(device.calibration, str):
            raise ValueError("calibration 必须是参数文件路径")
        for endpoint in (device.pose_endpoint, device.image_endpoint):
            if not isinstance(endpoint, str) or not endpoint.startswith(("tcp://", "ipc://")):
                raise ValueError("入口必须是 tcp:// 或 ipc:// 地址")
            if endpoint in endpoints:
                raise ValueError(f"重复入口: {endpoint}；每台设备、每种流必须独立")
            endpoints.add(endpoint)
        serials.add(device.serial)
        devices.append(DeviceConfig(**{**raw, "color": tuple(device.color), "offset": tuple(device.offset),
            "calibration": str((directory / device.calibration).resolve()) if device.calibration else ""}))
    return Config(tuple(devices), settings, grid, preset, skeleton)
