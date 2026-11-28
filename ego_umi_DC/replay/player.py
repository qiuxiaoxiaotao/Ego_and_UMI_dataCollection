"""Prepare an independent replay cache, then open one native Rerun window."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid

from .loader import load_recording
from .renderer import render, check_cancelled


@dataclass(frozen=True)
class PreparedReplay:
    path: Path
    executable: str
    viewer_memory: str
    summary: dict


def fingerprint(data):
    code_root = Path(__file__).resolve().parents[1]
    code = [*sorted(Path(__file__).parent.glob("*.py")), code_root / "blueprint.py",
            code_root / "gripper_model.py", code_root / "visualizer.py", code_root / "geometry.py",
            code_root / "config.py", code_root / "upper_body.py"]
    if any(d.device.role != "head" for d in data.devices):
        code += sorted((code_root / "b1").rglob("*.urdf")) + sorted((code_root / "b1").rglob("*.STL"))
    digest = hashlib.sha256(data.source.encode())
    digest.update(json.dumps({"settings": asdict(data.config.settings),
                              "skeleton": asdict(data.config.skeleton)}, sort_keys=True).encode())
    for path in code:
        digest.update(path.read_bytes())
    for path in sorted(set(data.files)):
        stat = path.stat()
        digest.update(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def check_video_decoder():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("LeRobot replay requires FFmpeg >= 5.1 in PATH")
    result = subprocess.run([ffmpeg, "-version"], capture_output=True, text=True, timeout=10)
    match = re.search(r"ffmpeg version (\d+)\.(\d+)", result.stdout)
    if result.returncode or not match or tuple(map(int, match.groups())) < (5, 1):
        raise RuntimeError("Native Rerun H.264 playback requires FFmpeg >= 5.1")


def prepare_replay(directory, options, rerun_binary="rerun", *, cancelled=None, progress=print, viewer_config=None):
    import rerun as rr
    from ..vio_launcher import resolve_rerun
    check_cancelled(cancelled)
    progress("Checking saved recording...")
    executable = resolve_rerun(rerun_binary)
    if options.source == "lerobot":
        check_video_decoder()
    data = load_recording(directory, options.source)
    # Current display preferences apply to old recordings too; recorded device
    # poses/bindings remain the authority for placement, never today's presets.
    if viewer_config is None:
        from ..config import load_config
        viewer_config = load_config()
    data.config = replace(data.config, skeleton=viewer_config.skeleton,
                          settings=replace(data.config.settings,
                                           trajectory_seconds=viewer_config.settings.trajectory_seconds))
    # Rerun evicts old data at its limit. Refuse an undersized budget instead of
    # presenting a replay that silently loses its beginning. Leave decoder/mesh headroom.
    if data.source == "raw":
        payload = sum(int(r["eye_bytes"])*2 for d in data.devices for r in d.raw_rows)
    else:
        payload = sum(p.stat().st_size for p in set(data.files) if p.suffix == ".mp4")
    estimate = 2*payload + sum(len(d.times)*8000 for d in data.devices) + 256*2**20
    if estimate > options.memory_bytes:
        raise ValueError(f"Replay needs approximately {estimate/2**30:.1f} GiB. Increase viewer_memory in replay.yaml"
                         + (" or use source: lerobot." if data.source == "raw" else "."))
    key = fingerprint(data)
    cache = options.cache_dir.expanduser().resolve()
    if cache.is_relative_to(data.root) or (data.root.name == "lerobot" and cache.is_relative_to(data.root.parent)):
        raise ValueError("Replay cache must be outside the capture folder")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{key}.rrd"
    summary = {"source": data.source, "recording": str(data.root),
               "devices": {d.device.role: {"serial": d.device.serial, "frames": len(d.times)} for d in data.devices},
               "fps": data.fps, "duration_seconds": data.end_time, "cache": str(target)}
    check_cancelled(cancelled)
    if not target.is_file():
        if shutil.disk_usage(cache).free < payload*1.2 + 128*2**20:
            raise ValueError("Insufficient disk space for replay cache")
        temp = cache / f".{key}-{uuid.uuid4().hex}.rrd"
        try:
            with rr.RecordingStream("ego_umi_DC_replay", recording_id=uuid.UUID(key[:32]),
                                    send_properties=False) as stream:
                stream.save(temp)
                render(data, stream, cancelled, progress)
                stream.flush()
            check_cancelled(cancelled)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    else:
        progress("Opening cached replay...")
    return PreparedReplay(target, executable, options.viewer_memory, summary)


def open_replay(prepared):
    """No camera sockets or global hotkeys. Port auto permits a separate live viewer."""
    argv = [prepared.executable, "--bind", "127.0.0.1", "--port", "auto", "--hide-welcome-screen",
            "--memory-limit", prepared.viewer_memory, str(prepared.path)]
    process = subprocess.Popen(argv)
    print("回放已加载：Rerun 时间轴控制播放、暂停、拖动与倍速；本模式不启动采集。", flush=True)
    print(json.dumps(prepared.summary, ensure_ascii=False, indent=2), flush=True)
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return 0
