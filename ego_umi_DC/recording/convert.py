"""Offline export using official LeRobot APIs; no handcrafted internal metadata."""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import sys
import uuid

import numpy as np

from .raw import read_pair, write_json
from .sync import synchronize


def runtime_check():
    if importlib.metadata.version("lerobot") != "0.6.1":
        raise RuntimeError("转换器要求已验证的 lerobot==0.6.1，请使用独立 Python 环境")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.video import RGBEncoderConfig
    import av
    av.codec.Codec("libx264", "w")
    RGBEncoderConfig(vcodec="h264", pix_fmt="yuv420p", crf=18, preset="fast", video_backend="pyav")
    return LeRobotDataset, RGBEncoderConfig


def features_for(synced):
    pose_names = [f"{r}.{v}" for r in synced.roles for v in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    features = {"observation.state": {"dtype": "float32", "shape": (len(pose_names),), "names": pose_names}}
    if synced.actions is not None:
        names = [f"{r}.{v}" for r in synced.report["action_roles"]
                 for v in ("dx", "dy", "dz", "rx", "ry", "rz")]
        features["action"] = {"dtype": "float32", "shape": (len(names),), "names": names}
    for role in synced.roles:
        row = synced.rows[role][0]
        if row["height"] % 2 or row["width"] % 2:
            raise ValueError("H.264 yuv420p 输出要求偶数宽高；不会自动裁剪原图")
        for eye in ("left", "right"):
            features[f"observation.images.{role}_{eye}"] = {
                "dtype": "video", "shape": (row["height"], row["width"], 3),
                "names": ["height", "width", "channels"]}
    return features


def _finite_tree(value):
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def validate_dataset(root):
    import av
    import pyarrow.parquet as pq
    Dataset, _ = runtime_check()
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"不是目标 LeRobot v3.0 格式: {info.get('codebase_version')}")
    dataset = Dataset(repo_id="local/umi_capture", root=root, video_backend="pyav")
    n = info["total_frames"]
    if n <= 0 or dataset.num_frames != n or info["total_episodes"] != 1:
        raise ValueError("LeRobot 帧数或 episode 数不一致")
    files = list((root / "data").rglob("*.parquet"))
    if sum(pq.ParquetFile(p).metadata.num_rows for p in files) != n:
        raise ValueError("Parquet 行数不一致")
    columns = ["observation.state", "timestamp", "frame_index", "episode_index"]
    if "action" in info["features"]:
        columns.append("action")
    values = pq.read_table(sorted(files), columns=columns).to_pydict()
    if (values["frame_index"] != list(range(n)) or any(v != 0 for v in values["episode_index"])
            or not np.allclose(values["timestamp"], np.arange(n)/info["fps"], atol=1e-4)):
        raise ValueError("Parquet 时间轴或 episode 索引不连续")
    states = np.asarray(values["observation.state"])
    if not np.isfinite(states).all():
        raise ValueError("位姿包含非有限值")
    quaternions = states.reshape(n, -1, 7)[:, :, 3:]
    if not np.allclose(np.linalg.norm(quaternions, axis=2), 1, atol=1e-3):
        raise ValueError("位姿四元数未归一化")
    if "action" in values and not np.isfinite(values["action"]).all():
        raise ValueError("动作包含非有限值")
    for key, feature in info["features"].items():
        if feature["dtype"] != "video":
            continue
        count = 0
        for path in (root / "videos" / key).rglob("*.mp4"):
            with av.open(str(path)) as container:
                for frame in container.decode(video=0):
                    if [frame.height, frame.width, 3] != list(feature["shape"]):
                        raise ValueError(f"{key}: 解码图像尺寸错误")
                    count += 1
        if count != n:
            raise ValueError(f"{key}: 视频帧数 {count} != {n}")
    for i in sorted({0, n//2, n-1}):
        sample = dataset[i]
        for key, feature in info["features"].items():
            if key in ("observation.state", "action"):
                values = np.asarray(sample[key])
                if values.shape != tuple(feature["shape"]) or not np.isfinite(values).all():
                    raise ValueError(f"{key}: 加载 shape 或数值错误")
            elif feature["dtype"] == "video":
                shape = tuple(np.asarray(sample[key]).shape)
                h, w, c = feature["shape"]
                if shape != (c, h, w):
                    raise ValueError(f"{key}: LeRobot 读回应为 CHW")
    stats = json.loads((root / "meta/stats.json").read_text())
    if not stats or not _finite_tree(stats):
        raise ValueError("统计信息包含无效值")
    return {"validated": True, "frames": n, "episodes": 1, "sample_indices": sorted({0, n//2, n-1})}


def convert_session(session):
    import pyarrow as pa
    import pyarrow.parquet as pq
    Dataset, Encoder = runtime_check()
    session = Path(session).resolve()
    target = session / "lerobot"
    if target.exists():
        raise FileExistsError(f"数据集已存在，不覆盖: {target}")
    synced = synchronize(session)
    features = features_for(synced)
    # Raw checks finish before any official dataset write. Files are checked
    # again as they are consumed so a concurrent modification also fails closed.
    for role in synced.roles:
        for i in synced.indices[role]:
            read_pair(session / "raw" / role, synced.rows[role][i])
    staging = session / (".lerobot-" + uuid.uuid4().hex)
    cfg = synced.manifest["config"]
    dataset = Dataset.create(repo_id="local/umi_capture", root=staging,
        fps=cfg["target_fps"], features=features, robot_type="umi_bimanual_vio",
        use_videos=True, video_backend="pyav", streaming_encoding=True,
        encoder_threads=2, encoder_queue_maxsize=4,
        rgb_encoder=Encoder(vcodec="h264", pix_fmt="yuv420p", crf=cfg["video_crf"],
                            preset="fast", g=cfg["target_fps"], video_backend="pyav"))
    try:
        diagnostics = []
        for k, state in enumerate(synced.states):
            frame = {"observation.state": state, "task": cfg["task"]}
            if synced.actions is not None:
                frame["action"] = synced.actions[k]
            diag = {"frame_index": k, "sample_monotonic_ns": int(synced.times[k])}
            for role in synced.roles:
                row = synced.rows[role][synced.indices[role][k]]
                pair = read_pair(session / "raw" / role, row)
                if synced.manifest["devices"][role]["swap_eyes"]:
                    pair = pair[::-1]
                for eye, image in zip(("left", "right"), pair):
                    frame[f"observation.images.{role}_{eye}"] = image
                diag.update({f"{role}_seq": row["seq"], f"{role}_device_time": row["device_time"],
                             f"{role}_host_ns": row["host_ns"]})
            dataset.add_frame(frame)
            diagnostics.append(diag)
        dataset.save_episode()
    finally:
        dataset.finalize()
    extras = staging / "meta/umi"
    extras.mkdir(parents=True, exist_ok=True)
    write_json(extras / "recording_config.json", cfg)
    write_json(extras / "device_bindings.json", synced.manifest["devices"])
    write_json(extras / "coordinate_transforms.json", {
        "notation": "T_A_B maps B coordinates into A", "position_unit": "m", "quaternion": "xyzw Hamilton",
        "mode": synced.manifest["coordinate_mode"], "episode_origins": synced.report["episode_origins"],
        "alignment": ("Each optical camera aligned to the fixed environment AprilGrid with synchronized VIO; "
                      "hands referenced to stereo midpoint, not TCP"
                      if synced.manifest["coordinate_mode"] == "environment_board_world" else
                      "One fixed transform from newest initial VIO pose to per-role preset position/orientation; "
                      "hands referenced to stereo midpoint; no measured inter-device calibration"
                      if synced.manifest["coordinate_mode"] == "preset_initial_world" else
                      "AprilGrid position plus assumed initial head orientation; approximate, not calibrated TCP"),
        "preset_initialization": synced.manifest.get("preset_initialization"),
        "environment_board": synced.manifest.get("environment_board")})
    if (session / "raw/calibration").is_dir():
        shutil.copytree(session / "raw/calibration", extras / "calibration")
    pq.write_table(pa.Table.from_pylist(diagnostics), extras / "episode_diagnostics.parquet")
    validation = validate_dataset(staging)
    report = {**synced.report, **validation, "raw_preserved": True,
              "raw_capture_status": synced.manifest.get("stop_reason"),
              "video_encoding": {"codec": "libx264", "pixel_format": "yuv420p", "crf": cfg["video_crf"]}}
    write_json(extras / "conversion_report.json", report)
    os.rename(staging, target)
    write_json(session / "conversion_report.json", {**report, "dataset_root": str(target)})
    manifest = json.loads((session / "recording.json").read_text())
    manifest["status"] = "complete"
    write_json(session / "recording.json", manifest)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description="UMI 原始采集 -> LeRobot v3（离线，无相机、无窗口）")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="检查当前转换环境")
    convert = sub.add_parser("convert")
    convert.add_argument("session", type=Path)
    validate = sub.add_parser("validate")
    validate.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            runtime_check()
            print("LeRobot 0.6.1 / libx264 / PyAV: ready", flush=True)
        elif args.command == "validate":
            print(json.dumps(validate_dataset(args.dataset), ensure_ascii=False), flush=True)
        else:
            result = convert_session(args.session)
            print(f"LeRobot dataset saved: {result}", flush=True)
        return 0
    except Exception as exc:
        if args.command == "convert" and args.session.is_dir():
            write_json(args.session / "conversion_error.json", {"error": str(exc), "raw_preserved": True})
        print(f"转换/校验失败: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
