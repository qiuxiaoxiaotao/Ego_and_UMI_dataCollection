"""Read this project's saved episodes without importing the live pipeline."""
from dataclasses import dataclass
from pathlib import Path
import json
import re

import numpy as np

from ..config import Config, DeviceConfig, Settings, AprilGridSettings, skeleton_settings
from ..geometry import camera_in_world, quaternion_matrix, quaternion_product
from ..recording.raw import read_jsonl


ROLES = ("head", "left_hand", "right_hand")
COLORS = ((70, 210, 130), (75, 155, 255), (255, 165, 60))
NAMES = ("Head", "Left Hand", "Right Hand")
POSE_FIELDS = ("x", "y", "z", "qx", "qy", "qz", "qw")


def read_json(path):
    try:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or invalid data file: {relative}")
    return path


def poses_checked(values, label):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 7 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{label}: expected finite Nx7 poses")
    if not np.allclose(np.linalg.norm(values[:, 3:], axis=1), 1, atol=1e-3):
        raise ValueError(f"{label}: invalid quaternion length")
    return values


def transform_poses(values, reference):
    """T_world_point = T_world_episode @ T_episode_point. No second midpoint offset."""
    base = poses_checked([reference], "episode origin")[0]
    result = np.empty_like(values)
    result[:, :3] = values[:, :3] @ quaternion_matrix(base[3:]).T + base[:3]
    result[:, 3:] = [quaternion_product(base[3:], q) for q in values[:, 3:]]
    return result


@dataclass
class ReplayDevice:
    device: DeviceConfig
    times: np.ndarray
    poses: np.ndarray
    videos: tuple = ()  # (path, first video PTS in seconds, expected [h,w,3]) per eye
    raw_rows: tuple = ()
    raw_dir: Path | None = None


@dataclass
class ReplayData:
    root: Path
    source: str
    config: Config
    devices: tuple
    fps: float
    end_time: float
    files: tuple
    coordinate_mode: str
    environment_board: dict | None = None


def make_config(bindings, manifest):
    if not bindings or set(bindings) - set(ROLES):
        raise ValueError("No supported device bindings in this recording")
    saved = manifest.get("viewer_config", {})
    styles = {d.get("role"): d for d in saved.get("devices", [])}
    devices, serials = [], set()
    for i, role in enumerate(ROLES):
        if role not in bindings:
            continue
        bind, style = bindings[role], styles.get(role, {})
        sn = bind.get("serial", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sn) or sn in serials:
            raise ValueError(f"Invalid/duplicate device serial: {sn}")
        expected = "left_camera" if role == "head" else "stereo_midpoint"
        if bind.get("reference_point") != expected:
            raise ValueError(f"Unsupported {role} reference point: {bind.get('reference_point')}")
        serials.add(sn)
        color = tuple(style.get("color", COLORS[i]))
        if len(color) != 3 or any(type(x) is not int or not 0 <= x <= 255 for x in color):
            raise ValueError(f"Invalid {role} display color")
        devices.append(DeviceConfig(serial=sn, name=style.get("name", bind.get("name", NAMES[i])),
            color=color, offset=(0, 0, 0), pose_endpoint="", image_endpoint="", role=role,
            swap_eyes=bool(bind.get("swap_eyes", False)), pose_convention="T_wc"))
    raw_settings = saved.get("settings", {})
    # These settings affect appearance only. Replay never uses online ports or timeouts.
    settings = Settings(**{k: raw_settings[k] for k in ("axis_length", "chunk_points", "trajectory_seconds") if k in raw_settings})
    if settings.chunk_points < 2 or not np.isfinite(settings.axis_length) or settings.axis_length <= 0:
        raise ValueError("Invalid saved display settings")
    if (isinstance(settings.trajectory_seconds, bool) or not isinstance(settings.trajectory_seconds, (float, int))
            or not np.isfinite(settings.trajectory_seconds) or settings.trajectory_seconds <= 0):
        raise ValueError("Invalid saved trajectory_seconds")
    board_mode = manifest.get("coordinate_mode") == "environment_board_world"
    preset_mode = manifest.get("coordinate_mode") == "preset_initial_world"
    grid = AprilGridSettings(enabled=board_mode or ("head" in bindings and not preset_mode),
                            mode="environment_board" if board_mode else "hand_marker")
    return Config(tuple(devices), settings, grid, skeleton=skeleton_settings(saved.get("skeleton", {})))


def load_lerobot(directory):
    import pyarrow.parquet as pq
    directory = Path(directory).expanduser().resolve()
    root = directory / "lerobot" if (directory / "lerobot/meta/info.json").is_file() else directory
    info_path = root / "meta/info.json"
    info = read_json(info_path)
    if info.get("codebase_version") != "v3.0" or info.get("total_episodes") != 1:
        raise ValueError("Choose one capture folder containing one LeRobot v3.0 episode")
    extras = root / "meta/umi"
    bindings = read_json(extras / "device_bindings.json")
    transforms = read_json(extras / "coordinate_transforms.json")
    if transforms.get("position_unit") != "m" or transforms.get("quaternion") != "xyzw Hamilton":
        raise ValueError("Unsupported pose units or quaternion convention")
    manifest_path = root.parent / "recording.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    config = make_config(bindings, dict(manifest, coordinate_mode=transforms.get("mode", "")))
    fps = float(info["fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid dataset FPS")
    data_files = sorted((root / "data").rglob("*.parquet"))
    episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not data_files or not episode_files:
        raise ValueError("Missing frame/episode Parquet files")
    frame = pq.read_table(data_files).to_pydict()
    episodes = pq.read_table(episode_files).to_pylist()
    if len(episodes) != 1:
        raise ValueError("Expected one episode metadata row")
    episode = episodes[0]
    order = np.argsort(frame["frame_index"])
    times = np.asarray(frame["timestamp"], dtype=float)[order]
    n = len(times)
    if (n == 0 or n != info["total_frames"] or n != episode["length"]
            or list(np.asarray(frame["frame_index"])[order]) != list(range(n))
            or any(e != episode["episode_index"] for e in frame["episode_index"])
            or not np.isfinite(times).all() or not np.allclose(times, np.arange(n)/fps, atol=1e-4)):
        raise ValueError("Dataset frame count/timestamps/episode indices are inconsistent")
    features = info["features"]
    names = features["observation.state"]["names"]
    values = np.asarray(frame["observation.state"], dtype=float)[order]
    expected_names = [f"{d.role}.{v}" for d in config.devices for v in POSE_FIELDS]
    if len(names) != len(expected_names) or set(names) != set(expected_names) or values.shape != (n, len(names)):
        raise ValueError("Pose feature names do not match the recorded devices")
    files = [info_path, extras / "device_bindings.json", extras / "coordinate_transforms.json", *data_files, *episode_files]
    if manifest_path.is_file():
        files.append(manifest_path)
    devices = []
    for device in config.devices:
        role = device.role
        pose = poses_checked(values[:, [names.index(f"{role}.{v}") for v in POSE_FIELDS]], role)
        if role not in transforms.get("episode_origins", {}):
            raise ValueError(f"Missing {role} episode origin")
        pose = transform_poses(pose, transforms["episode_origins"][role])
        videos = []
        for eye in ("left", "right"):
            key = f"observation.images.{role}_{eye}"
            feature = features.get(key, {})
            if feature.get("dtype") != "video":
                raise ValueError(f"Missing stereo video feature: {key}")
            prefix = f"videos/{key}/"
            relative = info["video_path"].format(video_key=key,
                chunk_index=int(episode[prefix + "chunk_index"]), file_index=int(episode[prefix + "file_index"]))
            path = inside(root, relative)
            offset = float(episode[prefix + "from_timestamp"])
            stop = float(episode[prefix + "to_timestamp"])
            if not np.isfinite([offset, stop]).all() or offset < 0 or stop-offset < n/fps-1e-4:
                raise ValueError(f"Invalid video episode range: {key}")
            videos.append((path, offset, tuple(feature["shape"])))
            files.append(path)
        # Exporter already applied swap_eyes and the optical-center-to-midpoint offset.
        devices.append(ReplayDevice(device, times.copy(), pose, tuple(videos)))
    return ReplayData(root, "lerobot", config, tuple(devices), fps, n/fps,
                      tuple(files), transforms.get("mode", ""), transforms.get("environment_board"))


def load_raw(directory):
    root = Path(directory).expanduser().resolve()
    manifest = read_json(root / "recording.json")
    if manifest.get("raw_format") != "umi_rgb_v1" or "stop_monotonic_ns" not in manifest:
        raise ValueError("Choose a completed raw capture folder")
    config = make_config(manifest["devices"], manifest)
    start, stop = int(manifest["start_monotonic_ns"]), int(manifest["stop_monotonic_ns"])
    if stop <= start:
        raise ValueError("Invalid recording start/stop times")
    files = [root / "recording.json"]
    devices = []
    fps = float(manifest["config"]["target_fps"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid capture FPS")
    for device in config.devices:
        folder = root / "raw" / device.role
        rows = read_jsonl(folder / "images.jsonl")
        pp = read_jsonl(folder / "poses.jsonl")
        if not rows or len({p["seq"] for p in pp}) != len(pp):
            raise ValueError(f"{device.role}: empty images or duplicate poses")
        if (any(b["seq"] != a["seq"]+1 for a, b in zip(rows, rows[1:]))
                or any(b["host_ns"] <= a["host_ns"] for a, b in zip(rows, rows[1:]))):
            raise ValueError(f"{device.role}: raw image sequence has a gap or time reversal")
        if (len({(r["width"], r["height"], r["color"]) for r in rows}) != 1
                or rows[0]["color"] != "RGB8"):
            raise ValueError(f"{device.role}: inconsistent raw image format")
        bind = manifest["devices"][device.role]
        by_seq = {p["seq"]: p for p in pp}
        offset = min(int(r["host_ns"])-round(r["device_time"]*1e9) for r in rows)
        selected, poses, times = [], [], []
        rq = bind["world_from_vio"]["quaternion_xyzw"]
        rt = np.asarray(bind["world_from_vio"]["translation_m"], dtype=float)
        midpoint = np.asarray(bind["reference_offset_m"], dtype=float)
        if rt.shape != (3,) or midpoint.shape != (3,) or not np.isfinite([rt, midpoint]).all():
            raise ValueError("Invalid saved display transform/reference offset")
        for row in rows:
            if not start <= int(row["host_ns"]) <= stop:
                continue
            pose = by_seq.get(row["seq"])
            if (pose is None or not pose["valid"] or pose["epoch"] != bind["pose_epoch"]
                    or abs(pose["device_time"]-row["device_time"]) > 1e-6):
                raise ValueError(f"{device.role}: missing/invalid matching pose at frame {row['seq']}")
            p, q = camera_in_world(pose["pose"][:3], pose["pose"][3:], pose["convention"])
            p = quaternion_matrix(rq) @ (p + quaternion_matrix(q) @ midpoint) + rt
            poses.append(np.r_[p, quaternion_product(rq, q)])
            times.append(max(0., (round(row["device_time"]*1e9)+offset-start)/1e9))
            selected.append(row)
        times = np.asarray(times)
        if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError(f"{device.role}: no valid strictly ordered image timestamps")
        poses = poses_checked(poses, device.role)
        files.extend((folder / "images.jsonl", folder / "poses.jsonl"))
        for name in sorted({r["file"] for r in selected}):
            files.append(inside(folder, name))
        devices.append(ReplayDevice(device, times, poses, raw_rows=tuple(selected), raw_dir=folder))
    # One common shift, never a separate time zero per camera.
    first = min(d.times[0] for d in devices)
    for device in devices:
        device.times -= first
    return ReplayData(root, "raw", config, tuple(devices), fps, (stop-start)/1e9-first,
                      tuple(files), manifest["coordinate_mode"], manifest.get("environment_board"))


def load_recording(directory, source="lerobot"):
    if source not in {"lerobot", "raw"}:
        raise ValueError("Unknown replay source")
    try:
        return (load_lerobot if source == "lerobot" else load_raw)(directory)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Incomplete recording metadata: {exc}") from exc
