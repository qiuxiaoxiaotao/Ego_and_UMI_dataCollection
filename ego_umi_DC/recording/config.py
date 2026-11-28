from dataclasses import asdict, dataclass
from pathlib import Path
import math
import shutil
import sys
from urllib.parse import urlsplit

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "recording.yaml"
ROLES = ("head", "left_hand", "right_hand")


@dataclass(frozen=True)
class RecordingConfig:
    enabled: bool = True
    output_root: str = "~"
    converter_python: str = "auto"
    target_fps: int = 15
    task: str = "Perform a bimanual handheld manipulation demonstration."
    derive_actions: bool = True
    min_frames: int = 16
    image_tolerance_ms: float = 40.0
    max_pose_gap_ms: float = 100.0
    max_camera_skew_ms: float = 50.0
    fresh_seconds: float = 1.0
    drain_seconds: float = 2.0
    min_free_gb: float = 5.0
    chunk_frames: int = 64
    video_crf: int = 18
    hotkey_backend: str = "auto"
    max_translation_step_m: float = 0.15
    max_rotation_step_rad: float = 0.785398

    def snapshot(self):
        return asdict(self)


def load_recording_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict) or set(data) - set(RecordingConfig.__dataclass_fields__):
        raise ValueError("recording.yaml 包含未知配置项")
    cfg = RecordingConfig(**data)
    for key in ("enabled", "derive_actions"):
        if type(getattr(cfg, key)) is not bool:
            raise ValueError(f"{key} 必须为布尔值")
    for key in ("target_fps", "min_frames", "chunk_frames"):
        if type(getattr(cfg, key)) is not int or getattr(cfg, key) < 1:
            raise ValueError(f"{key} 必须为正整数")
    for key in ("image_tolerance_ms", "max_pose_gap_ms", "max_camera_skew_ms", "fresh_seconds",
                "drain_seconds", "min_free_gb", "max_translation_step_m", "max_rotation_step_rad"):
        value = getattr(cfg, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} 必须为有限正数")
    if type(cfg.video_crf) is not int or not 0 <= cfg.video_crf <= 51:
        raise ValueError("video_crf 必须在 0..51")
    if not isinstance(cfg.task, str) or not cfg.task.strip():
        raise ValueError("task 必须为非空任务描述")
    if cfg.hotkey_backend not in ("auto", "x11", "portal", "disabled"):
        raise ValueError("hotkey_backend 必须是 auto / x11 / portal / disabled")
    for key in ("output_root", "converter_python"):
        if not isinstance(getattr(cfg, key), str) or not getattr(cfg, key):
            raise ValueError(f"{key} 必须为非空字符串")
    root = Path(cfg.output_root).expanduser()
    return RecordingConfig(**{**asdict(cfg), "output_root": str((path.parent / root).resolve())})


def converter_python(cfg):
    if cfg.converter_python != "auto":
        path = shutil.which(cfg.converter_python) or str(Path(cfg.converter_python).expanduser())
        if not Path(path).is_file():
            raise ValueError(f"转换器 Python 不存在: {path}")
        return path
    # Reuse a separate, already installed environment. Never modify the Viewer environment.
    candidates = [Path(__file__).resolve().parents[2] / ".venv-lerobot/bin/python",
                  Path(__file__).resolve().parents[1] / ".venv-lerobot/bin/python",
                  Path.home() / "miniconda3/envs/py312/bin/python", Path(sys.executable)]
    return str(next((p for p in candidates if p.is_file()), candidates[-1]))


def capture_endpoint(device):
    url = urlsplit(device.pose_endpoint)
    if (url.scheme == "tcp" and url.hostname in ("127.0.0.1", "localhost")
            and url.port is not None and 0 < url.port <= 65533):
        return f"tcp://127.0.0.1:{url.port + 2}"
    if device.pose_endpoint.startswith("ipc://"):
        return device.pose_endpoint + ".capture"
    raise ValueError("采集仅支持本机 VIO；pose_endpoint 请使用本机 TCP 或 IPC")
