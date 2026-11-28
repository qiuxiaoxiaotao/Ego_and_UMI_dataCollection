#!/usr/bin/env python3
"""Read-only runtime check. Does not open cameras, start VIO, or bind hotkeys."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-converter", action="store_true")
    args = parser.parse_args()
    from ego_umi_DC.config import load_config
    from ego_umi_DC.startup_config import load_startup, load_remembered
    from ego_umi_DC.recording.config import load_recording_config, converter_python
    from ego_umi_DC.replay.config import load_replay_config
    from ego_umi_DC.replay.player import check_video_decoder
    from ego_umi_DC.vio_launcher import calibration_summary, resolve_rerun
    from ego_umi_DC.gripper_model import URDF_PATH, load_gripper_model
    from ego_umi_DC.discovery import discover_cameras
    import tkinter
    import rerun
    config, startup = load_config(), load_startup()
    def local(path):
        path = Path(path).resolve()
        if not path.exists() or not path.is_relative_to(ROOT):
            raise RuntimeError(f"Missing or external project resource: {path}")
        return str(path.relative_to(ROOT))
    for path in (startup.binary, startup.vocabulary, startup.calibration_dir, startup.cwd, URDF_PATH):
        local(path)
    calibrations = {d.serial: {"file": local(d.calibration), "summary": calibration_summary(d.calibration)} for d in config.devices}
    for selection in load_remembered(startup.remembered).values():
        local(selection["calibration"])
    models = load_gripper_model()
    libraries = subprocess.run(["ldd", str(startup.binary)], capture_output=True, text=True, check=True).stdout
    if "not found" in libraries:
        raise RuntimeError(libraries)
    for name, folder in (("libDBoW2.so", "DBoW2"), ("libg2o.so", "g2o")):
        line = next((s for s in libraries.splitlines() if s.strip().startswith(name + " ")), "")
        actual = line.split("=>", 1)[-1].strip().split(" ", 1)[0]
        expected = ROOT / "ORB_SLAM3-Cyperstereo/Thirdparty" / folder / "lib" / name
        if not actual or Path(actual).resolve() != expected.resolve():
            raise RuntimeError(f"Library must come from this project: {name}: {line}")
    # No arguments exits before constructing SLAM or opening a camera.
    probe = subprocess.run([str(startup.binary)], capture_output=True, text=True, timeout=10)
    if "usage:" not in probe.stdout.lower():
        raise RuntimeError(f"VIO executable load failed: {probe.stderr}")
    binary = startup.binary.read_bytes()
    for token in (b"VIO_RECORD_ENDPOINT", b"VIO_STABLE_WORLD_V1", b"VIO_POSE_STATUS_V1", b"VIO_INIT_PARENT"):
        if token not in binary:
            raise RuntimeError(f"VIO is missing interface: {token!r}")
    viewer = resolve_rerun(startup.rerun_binary)
    check_video_decoder()
    record = load_recording_config()
    interpreter = converter_python(record)
    if not args.skip_converter:
        check = subprocess.run([interpreter, str(ROOT/"run_converter.py"), "check"], capture_output=True, text=True, timeout=90)
        if check.returncode:
            raise RuntimeError(check.stdout + check.stderr)
    print(json.dumps({"ok": True, "project": str(ROOT), "python": sys.executable,
        "viewer": viewer, "rerun_sdk": rerun.__version__, "converter_python": interpreter,
        "converter_checked": not args.skip_converter, "native": local(startup.binary),
        "native_libraries": "project-local", "calibrations": calibrations,
        "gripper_meshes": len(models.visuals), "trajectory_seconds": config.settings.trajectory_seconds,
        "recording_output": record.output_root, "replay_cache": str(load_replay_config().cache_dir),
        "detected_cameras": [c.serial for c in discover_cameras()]}, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Environment check failed: {error}", file=sys.stderr)
        raise SystemExit(1)
