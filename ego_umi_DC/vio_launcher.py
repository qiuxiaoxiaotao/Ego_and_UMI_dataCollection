"""Own selected headless VIO processes, observe readiness, and reap only owned PIDs."""
from collections import deque
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit

from .discovery import discover_cameras
from .startup_config import selected_config
from .transport import PacketBuffer, ZmqSource
from .recording.config import capture_endpoint
from .environment_board import board_endpoint, make_board_detectors


def check_free_port(port):
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    except OSError as exc:
        raise RuntimeError(f"Port {port} is busy or unavailable. Close the program using it first: {exc}") from exc


def calibration_summary(path):
    """Read OpenCV YAML in its native parser; never repair calibration implicitly."""
    import cv2
    import math
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Settings file not found: {path}")
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f"Cannot parse ORB_SLAM3 settings: {path}")
    try:
        if fs.getNode("Camera.type").string() != "KannalaBrandt8":
            raise ValueError("Camera.type must be KannalaBrandt8 for stereo fisheye")
        values = {}
        keys = ("Camera.width", "Camera.height", "Camera.fps", "IMU.Frequency",
                "IMU.NoiseGyro", "IMU.NoiseAcc", "IMU.GyroWalk", "IMU.AccWalk")
        keys += tuple(f"{camera}.{item}" for camera in ("Camera", "Camera2")
                      for item in ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"))
        for key in keys:
            node = fs.getNode(key)
            value = node.real()
            if node.empty() or not math.isfinite(value):
                raise ValueError(f"Missing or invalid parameter: {key}")
            values[key] = value
        for key in (*keys[:8], "Camera.fx", "Camera.fy", "Camera2.fx", "Camera2.fy"):
            if values[key] <= 0:
                raise ValueError(f"Parameter must be positive: {key}")
        for key, shapes in (("Tlr", ((3, 4), (4, 4))), ("Tbc", ((4, 4),))):
            node = fs.getNode(key)
            matrix = None if node.empty() else node.mat()
            if matrix is None or matrix.shape not in shapes or not np.isfinite(matrix).all():
                raise ValueError(f"Missing or invalid matrix: {key}")
        width, height = values["Camera.width"], values["Camera.height"]
        summary = f"YAML size: {int(width)}x{int(height)}; VIO target: {values['Camera.fps']:g} fps"
        warning = any(not (0 <= values[f"{camera}.cx"] < width and 0 <= values[f"{camera}.cy"] < height)
                      for camera in ("Camera", "Camera2"))
        if warning:
            summary += "; principal point outside configured size - verify capture resolution and calibration"
        return summary
    finally:
        fs.release()


def resolve_rerun(command):
    executable = shutil.which(command)
    if executable is None:
        raise RuntimeError(f"Rerun executable not found: {command}")
    result = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=5)
    if result.returncode or "0.34.1" not in result.stdout.split():
        raise RuntimeError(f"Rerun Viewer 0.34.1 required; got: {result.stdout.strip()} {result.stderr.strip()}")
    return executable


def preflight(base, options, selections):
    config = selected_config(base, selections)
    board_mode = config.aprilgrid.enabled and config.aprilgrid.mode == "environment_board"
    if board_mode:
        make_board_detectors(config)
    else:
        from .aprilgrid import make_detector
        make_detector(config)
    connected = {c.serial for c in discover_cameras()}
    for selection in selections:
        if selection.serial not in connected:
            raise ValueError(f"Camera disconnected: {selection.serial}")
        calibration_summary(selection.calibration)
    for name, path in (("VIO executable", options.binary), ("Vocabulary", options.vocabulary)):
        if not path.is_file() or not os.access(path, os.R_OK):
            raise ValueError(f"{name} is missing or unreadable: {path}")
    if not os.access(options.binary, os.X_OK) or not options.cwd.is_dir():
        raise ValueError("VIO binary is not executable, or working directory does not exist")
    # This launch path relies on the repository publisher's pose gate. Reject
    # binaries without these interfaces instead of declaring raw visual poses ready.
    binary = options.binary.read_bytes()
    if board_mode and any(t not in binary for t in (b"VIO_ENV_BOARD", b"VIO_BOARD_ENDPOINT", b"GetWorldReference")):
        raise ValueError("VIO binary lacks environment-board support; rebuild cyperstereo_online")
    if board_mode and b"VIO_STABLE_WORLD_V1" not in binary:
        raise ValueError("VIO binary lacks stable-world compensation; rebuild cyperstereo_online")
    if config.preset.enabled and any(t not in binary for t in (b"VIO_STABLE_WORLD_V1", b"VIO_STABLE_WORLD", b"VIO_POSE_STATUS_V1")):
        raise ValueError("VIO binary lacks preset/loss-status support; rebuild cyperstereo_online")
    if (config.aprilgrid.enabled or config.preset.enabled) and b"VIO_POSE_EPOCH" not in binary:
        raise ValueError("VIO binary lacks tracking epochs; rebuild cyperstereo_online")
    for token in (b"VIO_HEADLESS", b"CYPERSTEREO_SERIAL", b"VIO_POSE_ZMQ_ENDPOINT",
                  b"VIO_IMG_ZMQ_ENDPOINT", b"GetTimeFromIMUInit", b"GetTrackingState",
                  b"VIO_INIT_PARENT", b"VIO_INIT_STOP_FILE"):
        if token not in binary:
            raise ValueError(f"VIO binary lacks {token.decode()}; build cyperstereo_online from this repository")
    rerun_binary = resolve_rerun(options.rerun_binary)
    for device in config.devices:
        for endpoint in (device.pose_endpoint, device.image_endpoint):
            check_free_port(urlsplit(endpoint).port)
        endpoint = capture_endpoint(device)
        if endpoint.startswith("tcp://"):
            check_free_port(urlsplit(endpoint).port)
        if board_mode and board_endpoint(device).startswith("tcp://"):
            check_free_port(urlsplit(board_endpoint(device)).port)
    check_free_port(config.settings.viewer_port)
    return config, rerun_binary


class OwnedProcess:
    """Bounded log tail; continuously drain stdout so the child cannot block on it."""
    def __init__(self, name, argv, cwd, env=None):
        self.name, self.argv, self.cwd, self.env = name, argv, cwd, env
        self.process = None
        self.logs = deque(maxlen=150)
        self.lock = threading.Lock()
        self.reader = None

    def start(self):
        child_env = os.environ.copy()
        child_env.update(self.env or {})
        self.process = subprocess.Popen(self.argv, cwd=str(self.cwd), env=child_env,
                                        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        start_new_session=True, bufsize=0)
        self.reader = threading.Thread(target=self._read, args=(self.process,), name=f"log-{self.name}", daemon=True)
        self.reader.start()

    def _read(self, process):
        pending = b""
        try:
            while chunk := process.stdout.read(4096):
                pending += chunk
                lines = pending.split(b"\n")
                pending = lines.pop()
                with self.lock:
                    self.logs.extend(line[-1500:].decode("utf-8", errors="replace") for line in lines)
                if len(pending) > 4096:
                    with self.lock:
                        self.logs.append(pending[:1500].decode("utf-8", errors="replace"))
                    pending = b""
            if pending:
                with self.lock:
                    self.logs.append(pending[-1500:].decode("utf-8", errors="replace"))
        finally:
            process.stdout.close()

    def poll(self):
        return self.process.poll() if self.process is not None else -1

    def tail(self):
        with self.lock:
            return "\n".join(self.logs)

    def send(self, sig):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                pass


def stop_owned(processes):
    """Escalate only within groups created with start_new_session=True."""
    for sig, timeout in ((signal.SIGINT, 1.5), (signal.SIGTERM, 1.0), (signal.SIGKILL, 1.0)):
        active = [p for p in processes if p.process is not None and p.poll() is None]
        if not active:
            break
        for process in active:
            process.send(sig)
        deadline = time.monotonic() + timeout
        while any(p.poll() is None for p in active) and time.monotonic() < deadline:
            time.sleep(.025)
    for process in processes:
        if process.process is not None:
            try:
                process.process.wait(timeout=.2)
            except subprocess.TimeoutExpired:
                pass
        if process.reader is not None:
            process.reader.join(timeout=.2)


@dataclass
class ReadyState:
    images: float = -float("inf")
    image_time: float = -float("inf")
    poses: deque = field(default_factory=lambda: deque(maxlen=512))
    pose_time: float = -float("inf")
    pose_epoch: int | None = None
    loss_count: int | None = None


class Readiness:
    def __init__(self, devices, options):
        self.options = options
        self.states = {d.serial: ReadyState() for d in devices}

    def reset(self, serial):
        self.states[serial] = ReadyState()

    def observe(self, packet):
        state = self.states[packet.serial]
        if packet.kind == "image":
            if packet.device_time < state.image_time:
                state.poses.clear()
                state.pose_time = -float("inf")
            elif packet.device_time == state.image_time:
                return
            state.images, state.image_time = packet.receive_time, packet.device_time
        elif packet.kind == "pose":
            if packet.loss_count is not None:
                if state.loss_count is not None and packet.loss_count != state.loss_count:
                    state.poses.clear()
                state.loss_count = packet.loss_count
            if packet.pose_valid is False:
                state.poses.clear()
                state.pose_time = -float("inf")
                return
            if packet.pose_epoch is not None:
                if state.pose_epoch is not None and packet.pose_epoch != state.pose_epoch:
                    state.poses.clear()
                    state.pose_time = -float("inf")
                state.pose_epoch = packet.pose_epoch
            if packet.device_time == state.pose_time:
                return
            if (packet.device_time < state.pose_time or
                (state.poses and packet.receive_time - state.poses[-1][0] > self.options.fresh_seconds)):
                state.poses.clear()
            state.pose_time = packet.device_time
            state.poses.append((packet.receive_time, packet.device_time))

    def status(self, serial, now):
        state = self.states[serial]
        freshness = self.options.fresh_seconds
        if now - state.images > freshness:
            state.poses.clear()
            return "Waiting for images"
        if not state.poses or now - state.poses[-1][0] > freshness:
            state.poses.clear()
            return "Initializing / waiting for stable VIO"
        first, last = state.poses[0], state.poses[-1]
        if (len(state.poses) >= self.options.ready_pose_count and
            last[0] - first[0] >= self.options.ready_seconds and
            last[1] - first[1] >= self.options.ready_seconds and
            abs(state.image_time - state.pose_time) <= freshness):
            return "Ready"
        return "Initializing / waiting for stable VIO"


class LaunchSession:
    def __init__(self, config, options, selections, rerun_binary):
        self.config, self.options, self.selections = config, options, selections
        self.rerun_binary = rerun_binary
        self.start_time = time.monotonic()
        self.buffer = PacketBuffer(config.devices, config.settings.queue_capacity)
        self.source = ZmqSource(config, self.buffer, self.start_time)
        self.readiness = Readiness(config.devices, options)
        self.processes = {}
        self.errors = {}
        self.viewer = None
        self.preview_directory = None
        self.preview_stop_files = {}
        self.closed = False
        by_serial = {s.serial: s for s in selections}
        for device in config.devices:
            self.processes[device.serial] = OwnedProcess(device.serial,
                [str(options.binary), str(options.vocabulary), str(by_serial[device.serial].calibration)], options.cwd,
                {"CYPERSTEREO_SERIAL": device.serial, "VIO_HEADLESS": "1",
                 "VIO_POSE_EPOCH": "1" if config.aprilgrid.enabled or config.preset.enabled else "0",
                 "VIO_POSE_STATUS": "1" if config.preset.enabled else "0",
                 "VIO_STABLE_WORLD": "1" if config.preset.enabled else "0",
                 "VIO_ENV_BOARD": "0", "VIO_BOARD_ENDPOINT": "",
                 "VIO_RECORD_ENDPOINT": capture_endpoint(device),
                 "VIO_POSE_ZMQ_ENDPOINT": device.pose_endpoint, "VIO_IMG_ZMQ_ENDPOINT": device.image_endpoint})
            if config.aprilgrid.enabled and config.aprilgrid.mode == "environment_board":
                self.processes[device.serial].env.update(
                    VIO_ENV_BOARD="1", VIO_BOARD_ENDPOINT=board_endpoint(device))

    def start(self, cancel, native_parents=None):
        if cancel.is_set():
            return
        self.start_preview(native_parents)
        self.source.start()  # subscribers first: do not miss the first valid output
        for serial, process in self.processes.items():
            if cancel.is_set():
                return
            try:
                process.start()  # no wait for initialization: selected devices run concurrently
            except OSError as exc:
                self.errors[serial] = str(exc)

    def poll(self):
        if self.source.failure is not None:
            raise RuntimeError(f"Receiver failed: {self.source.failure}")
        for packet in self.buffer.drain():
            self.readiness.observe(packet)
        now = time.monotonic() - self.start_time
        statuses = {}
        for sn, process in self.processes.items():
            if sn in self.errors:
                statuses[sn] = "Start failed: " + self.errors[sn]
            elif process.poll() is not None:
                statuses[sn] = f"VIO exited ({process.poll()})"
            else:
                statuses[sn] = self.readiness.status(sn, now)
                stop_file = self.preview_stop_files.get(sn)
                if stop_file is not None:
                    error_file = Path(str(stop_file) + ".error")
                    if error_file.exists():
                        statuses[sn] = "Preview failed: " + error_file.read_text(errors="replace")[:200]
                    elif not Path(str(stop_file) + ".ready").exists():
                        statuses[sn] = "Waiting for native ORB preview"
                    elif statuses[sn] == "Ready":
                        try:
                            drawn = float(Path(str(stop_file) + ".frame").read_text())
                            fresh = abs(self.readiness.states[sn].image_time - drawn) < .5
                        except (OSError, ValueError):
                            fresh = False
                        if not fresh:
                            statuses[sn] = "Waiting for live preview image"
        return statuses

    def retry(self, serial):
        process = self.processes[serial]
        stop_owned([process])
        self.readiness.reset(serial)
        # Discard only this camera's buffered messages; other initializations continue.
        self.buffer.discard(serial)
        if serial in self.preview_stop_files:
            stop_file = self.preview_stop_files[serial]
            for suffix in ("", ".ready", ".closed", ".error", ".frame", ".frame.tmp"):
                Path(str(stop_file) + suffix).unlink(missing_ok=True)
        self.errors.pop(serial, None)
        try:
            device = next(d for d in self.config.devices if d.serial == serial)
            for endpoint in (device.pose_endpoint, device.image_endpoint):
                check_free_port(urlsplit(endpoint).port)
            process.start()
        except (OSError, RuntimeError) as exc:
            self.errors[serial] = str(exc)

    def start_preview(self, native_parents):
        if not native_parents or set(native_parents) != set(self.processes):
            raise RuntimeError("Each selected camera needs its own native preview container")
        if any(type(parent) is not int or parent <= 0 for parent in native_parents.values()):
            raise RuntimeError("Invalid native preview parent window ID")
        self.preview_directory = tempfile.TemporaryDirectory(prefix="ego-vio-init-")
        for sn, process in self.processes.items():
            stop_file = Path(self.preview_directory.name) / f"{sn}.stop"
            self.preview_stop_files[sn] = stop_file
            process.env.update(VIO_INIT_PARENT=str(native_parents[sn]), VIO_INIT_STOP_FILE=str(stop_file))

    def finish_initialization(self):
        """Wait for native child windows to close before Tk destroys their parents."""
        for path in self.preview_stop_files.values():
            path.touch()
        deadline = time.monotonic() + 5
        pending = dict(self.preview_stop_files)
        while pending:
            for sn, path in list(pending.items()):
                if self.processes[sn].poll() is not None:
                    raise RuntimeError(f"VIO {sn} exited while closing initialization preview")
                if Path(str(path) + ".closed").exists():
                    del pending[sn]
            if pending and time.monotonic() >= deadline:
                raise RuntimeError("Native ORB preview did not close: " + ", ".join(pending))
            if pending:
                time.sleep(.025)

    def start_viewer(self):
        cfg = self.config.settings
        check_free_port(cfg.viewer_port)
        self.viewer = OwnedProcess("rerun", [self.rerun_binary,
            "--bind", "127.0.0.1", "--port", str(cfg.viewer_port),
            "--memory-limit", cfg.viewer_memory, "--server-memory-limit", cfg.server_memory,
            "--hide-welcome-screen", "--expect-data-soon"], self.options.cwd)
        self.viewer.start()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self.viewer.poll() is not None:
                raise RuntimeError("Rerun Start failed: \n" + self.viewer.tail())
            try:
                with socket.create_connection(("127.0.0.1", cfg.viewer_port), timeout=.2):
                    return
            except OSError:
                time.sleep(.05)
        raise RuntimeError("Rerun startup timed out: \n" + self.viewer.tail())

    def close(self):
        if self.closed:
            return
        self.closed = True
        owned = list(self.processes.values()) + ([self.viewer] if self.viewer else [])
        stop_owned(owned)
        self.source.close()
        if self.preview_directory is not None:
            self.preview_directory.cleanup()
