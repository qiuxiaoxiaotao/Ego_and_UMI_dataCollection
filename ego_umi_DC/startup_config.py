"""Launch-only settings; the viewer configuration remains usable in attach mode."""
from dataclasses import dataclass, fields, replace
from pathlib import Path
import json
import math
import os
import re

import yaml

from .config import Config, DeviceConfig

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STARTUP = Path(__file__).with_name("startup.yaml")
ROLES = (
    ("head", "头部", "Head", (70, 210, 130), (0.0, 1.732, 0.0), 5555, 5556),
    ("left_hand", "左手", "Left Hand", (75, 155, 255), (-1.0, 0.0, 0.0), 5565, 5566),
    ("right_hand", "右手", "Right Hand", (255, 165, 60), (1.0, 0.0, 0.0), 5575, 5576),
)


@dataclass(frozen=True)
class StartupConfig:
    binary: Path = ROOT / "ORB_SLAM3-Cyperstereo/build/cyperstereo_online"
    vocabulary: Path = ROOT / "ORB_SLAM3-Cyperstereo/Vocabulary/ORBvoc.txt"
    calibration_dir: Path = ROOT / "camera_parameters"
    cwd: Path = ROOT
    remembered: Path = Path(__file__).with_name("last_selection.json")
    rerun_binary: str = "rerun"
    ready_seconds: float = 1.0
    ready_pose_count: int = 10
    fresh_seconds: float = 1.0
    initialization_notice_seconds: float = 90.0


def load_startup(path=DEFAULT_STARTUP):
    path = Path(path).resolve()
    try:
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"启动配置 YAML 格式错误：{exc}") from exc
    if not isinstance(raw, dict) or set(raw) - {f.name for f in fields(StartupConfig)}:
        raise ValueError("启动配置含未知字段或不是映射")
    for key in ("binary", "vocabulary", "calibration_dir", "cwd", "remembered"):
        if key in raw:
            if not isinstance(raw[key], str) or not raw[key].strip():
                raise ValueError(f"{key} 必须是非空路径")
            value = Path(raw[key]).expanduser()
            raw[key] = (path.parent / value).resolve() if not value.is_absolute() else value
    cfg = StartupConfig(**raw)
    for key in ("ready_seconds", "fresh_seconds", "initialization_notice_seconds"):
        value = getattr(cfg, key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} 必须为有限正数")
    if type(cfg.ready_pose_count) is not int or cfg.ready_pose_count < 2:
        raise ValueError("ready_pose_count 必须为 >= 2 的整数")
    if not isinstance(cfg.rerun_binary, str) or not cfg.rerun_binary.strip():
        raise ValueError("rerun_binary 必须为非空命令或路径")
    return cfg


@dataclass(frozen=True)
class Selection:
    role: str
    serial: str
    calibration: Path


def selected_config(base, selections):
    roles = [s.role for s in selections]
    if not selections:
        raise ValueError("Select at least one camera before continuing")
    if len(set(roles)) != len(roles) or not set(roles) <= {r[0] for r in ROLES}:
        raise ValueError("Each selected role must be Head, Left Hand or Right Hand, without duplicates")
    if len({s.serial for s in selections}) != len(selections):
        raise ValueError("Each role must use a different camera")
    chosen = {s.role: s for s in selections}
    known = {d.serial: d for d in base.devices}
    devices = []
    for role, _, name, color, offset, pose, image in ROLES:
        if role not in chosen:
            continue
        sn = chosen[role].serial
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sn):
            raise ValueError("Select a valid camera serial number")
        device = DeviceConfig(sn, name, color, offset, f"tcp://127.0.0.1:{pose}", f"tcp://127.0.0.1:{image}",
                              role=role, calibration=str(chosen[role].calibration))
        if sn in known:
            # The managed repository publisher sends TrackStereo's T_cw directly.
            device = replace(device, swap_eyes=known[sn].swap_eyes)
        devices.append(device)
    if base.settings.viewer_port in {p for r in ROLES if r[0] in chosen for p in r[-2:]}:
        raise ValueError("The Rerun port must differ from the VIO ports")
    return replace(base, devices=tuple(devices))


def load_remembered(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and all(isinstance(v, dict) and isinstance(v.get("serial"), str)
                                        and isinstance(v.get("calibration"), str) for v in data.values()):
            for value in data.values():
                calibration = Path(value["calibration"]).expanduser()
                if not calibration.is_absolute():
                    calibration = Path(path).resolve().parent / calibration
                value["calibration"] = str(calibration.resolve())
            return data
    except (OSError, ValueError):
        pass
    return {}


def save_remembered(path, selections):
    """Persist configuration only, after all devices are ready; no sensor recording."""
    path = Path(path)
    def stored_path(calibration):
        calibration = Path(calibration).expanduser().resolve()
        if calibration.is_relative_to(ROOT):
            return os.path.relpath(calibration, path.resolve().parent)
        return str(calibration)
    data = {s.role: {"serial": s.serial, "calibration": stored_path(s.calibration)} for s in selections}
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)
