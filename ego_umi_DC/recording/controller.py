"""Global-key capture state machine; Viewer geometry is never the data source."""
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import uuid
from zoneinfo import ZoneInfo

import numpy as np

from .bridge import CaptureClient
from .config import ROLES, capture_endpoint, converter_python
from .hotkeys import GlobalSpace
from .raw import write_json


def notify(message):
    print(f"[采集] {message}", flush=True)
    executable = shutil.which("notify-send")
    if executable:
        # Local desktop feedback only; no new persistent panel and no remote messages.
        subprocess.Popen([executable, "UMI recording", message], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def anchor_snapshot(view, devices, now):
    result = {}
    has_head = any(d.role == "head" for d in devices)
    for device in devices:
        state = view.states[device.serial]
        if device.serial in getattr(view, "frozen", set()):
            raise ValueError(f"{device.name}: 地图重建或进程结束后已冻结，重新启动后才能采集")
        if device.serial in getattr(view, "waiting", set()):
            raise ValueError(f"{device.name}: 等待恢复有效 VIO 跟踪")
        if state.input_ended or not state.history or now-state.last_pose_received > 1.0:
            raise ValueError(f"{device.name}: 等待新鲜有效 VIO 位姿")
        if getattr(view, "board_mode", False) and state.relative is None:
            raise ValueError(f"{device.name}: 请让本机相机观察环境大标定板，等待定位确认")
        if has_head and view.anchoring and device.role != "head" and state.relative is None:
            raise ValueError(f"{device.name}: 请先让头部相机识别 AprilGrid，确定夹爪起点")
        if state.relative is not None:
            q = state.relative.rotation
            t = state.relative.start-state.relative.matrix @ state.relative.origin
        elif state.anchor.origin is not None and has_head:
            q = np.array([0., 0., 0., 1.])
            t = state.anchor.offset-state.anchor.origin
        elif not has_head:
            q, t = np.array([0., 0., 0., 1.]), np.zeros(3)
        else:
            raise ValueError(f"{device.name}: 展示坐标尚未就绪")
        offset = state.midpoint_offset if state.midpoint_offset is not None else np.zeros(3)
        result[device.role] = {
            "serial": device.serial, "role": device.role, "name": device.name,
            "calibration_source": device.calibration, "swap_eyes": device.swap_eyes,
            "reference_point": "stereo_midpoint" if device.role != "head" else "left_camera",
            "reference_offset_m": np.asarray(offset).tolist(), "pose_epoch": state.pose_epoch,
            "display_segment": state.segment,
            "world_from_vio": {"translation_m": t.tolist(), "quaternion_xyzw": q.tolist()}}
        if getattr(view, "board_mode", False):
            result[device.role]["alignment_quality"] = state.alignment_quality
            result[device.role]["epoch_semantics"] = "vio_map_lifetime"
            result[device.role]["vio_output_frame"] = "stable_vio_world_v1"
        if getattr(view, "preset_mode", False):
            result[device.role]["initial_pose"] = asdict(getattr(view.config.preset, device.role))
            result[device.role]["epoch_semantics"] = "vio_map_lifetime"
            result[device.role]["vio_output_frame"] = "stable_vio_world_v1"
            result[device.role]["map_rebuild"] = "freeze_until_restart"
            result[device.role]["temporary_tracking_loss"] = "hold_color_and_resume"
    return result


class RecordingController:
    def __init__(self, config, cfg, view, viewer_start, enable_hotkey=True):
        self.config, self.cfg, self.view = config, cfg, view
        self.viewer_start = viewer_start
        self.devices = tuple(sorted(config.devices, key=lambda d: ROLES.index(d.role) if d.role in ROLES else 99))
        if any(d.role not in ROLES for d in self.devices):
            raise ValueError("采集要求每台相机具有 head / left_hand / right_hand 角色")
        self.clients = {d.role: CaptureClient(d, capture_endpoint(d), cfg) for d in self.devices}
        self.hotkey = GlobalSpace(cfg.hotkey_backend) if enable_hotkey and cfg.hotkey_backend != "disabled" else None
        self.key_ready = False
        self.state = "IDLE"
        self.session = None
        self.manifest = None
        self.completed = []
        self.conversion = None
        self.conversion_log = None
        self.python = converter_python(cfg)
        self.converter_script = Path(__file__).resolve().parents[1] / "run_converter.py"
        self.prepare_error = ""
        self.prepared = threading.Event()
        self.last_space = -float("inf")
        self.last_disk_check = 0.
        self.disk_mbps = 0.
        self.preparer = threading.Thread(target=self._prepare, name="record-preflight", daemon=True)
        for client in self.clients.values():
            client.start()
        self.preparer.start()

    def _prepare(self):
        probe = None
        try:
            result = subprocess.run([self.python, str(self.converter_script), "check"], capture_output=True,
                                    text=True, timeout=40)
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout).strip()[-1500:])
            root = Path(self.cfg.output_root)
            root.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(root).free < self.cfg.min_free_gb*1e9:
                raise RuntimeError("保存磁盘剩余空间不足")
            probe = root / (".umi-write-check-" + uuid.uuid4().hex)
            block = os.urandom(1024*1024)
            start = time.monotonic()
            with probe.open("xb") as f:
                for _ in range(64):
                    f.write(block)
                f.flush()
                os.fsync(f.fileno())
            self.disk_mbps = 64*1024*1024/(time.monotonic()-start)/1e6
        except Exception as exc:
            self.prepare_error = str(exc)
        finally:
            if probe is not None:
                probe.unlink(missing_ok=True)
            self.prepared.set()

    def _check_sources(self):
        now = time.monotonic()
        total_bandwidth = 0.
        for role, client in self.clients.items():
            status = client.snapshot()
            if not client.thread.is_alive():
                raise ValueError(f"{role}: 采集通道已退出: {status['error']}")
            if now-status["hello"] > self.cfg.fresh_seconds:
                raise ValueError(f"{role}: 原始采集通道未连接；确认 VIO 使用新版 VIO_RECORD_ENDPOINT")
            if status["error"]:
                raise ValueError(f"{role}: {status['error']}")
            images, pose = status["images"], status["pose"]
            if len(images) < 8 or now-images[-1][1] > self.cfg.fresh_seconds:
                raise ValueError(f"{role}: 等待原始图像时间信息")
            if (pose is None or not pose[0]["valid"] or now-pose[1] > self.cfg.fresh_seconds
                    or time.monotonic_ns()-pose[0]["host_ns"] > self.cfg.fresh_seconds*1e9):
                raise ValueError(f"{role}: VIO 无效或处理延迟过大")
            recent = [x[0] for x in images if now-x[1] < 2.]
            if len(recent) < 8:
                raise ValueError(f"{role}: 等待稳定帧率")
            span = recent[-1]["device_time"]-recent[0]["device_time"]
            rate = (len(recent)-1)/span if span > 0 else 0
            if rate < self.cfg.target_fps*.90:
                raise ValueError(f"{role}: 实测 {rate:.1f} fps，低于目标 {self.cfg.target_fps}；调整 recording.yaml")
            h = recent[-1]
            total_bandwidth += h["width"]*h["height"]*6*rate/1e6
        if self.disk_mbps < total_bandwidth:
            raise ValueError(f"无损写盘预检 {self.disk_mbps:.0f} MB/s，低于输入约 {total_bandwidth:.0f} MB/s；请更换保存磁盘或降低帧率")

    def begin(self, start_ns=None):
        if self.state != "IDLE":
            raise ValueError("正在结束或转换上一轮采集，请等待")
        if not self.prepared.is_set():
            raise ValueError("正在检查 LeRobot 环境和写盘速度，请稍候")
        if self.prepare_error:
            raise ValueError("采集预检失败: " + self.prepare_error)
        self._check_sources()
        bindings = anchor_snapshot(self.view, self.devices, time.monotonic()-self.viewer_start)
        for role, info in bindings.items():
            native_epoch = self.clients[role].snapshot()["pose"][0]["epoch"]
            if info["pose_epoch"] is not None and info["pose_epoch"] != native_epoch:
                raise ValueError(f"{role}: 等待显示与原始位姿跟踪阶段一致")
            info["pose_epoch"] = native_epoch
            path = Path(info["calibration_source"])
            if not path.is_file():
                raise ValueError(f"{role}: 缺少实际标定文件，不能使用展示用默认外参采集")
        sid = uuid.uuid4().hex
        self.session = Path(self.cfg.output_root) / (".umi-capture-" + sid)
        self.session.mkdir(exist_ok=False)
        calibration = self.session / "raw/calibration"
        calibration.mkdir(parents=True)
        for role, info in bindings.items():
            data = Path(info["calibration_source"]).read_bytes()
            (calibration / f"{role}.yaml").write_bytes(data)
            info["calibration_sha256"] = hashlib.sha256(data).hexdigest()
        if self.config.aprilgrid.enabled and self.config.aprilgrid.target and Path(self.config.aprilgrid.target).is_file():
            shutil.copy2(self.config.aprilgrid.target, calibration / "target.yaml")
        self.manifest = {"raw_format": "umi_rgb_v1", "capture_id": sid, "status": "recording",
            "start_monotonic_ns": start_ns or time.monotonic_ns(), "start_unix_ns": time.time_ns(),
            "config": self.cfg.snapshot(), "viewer_config": asdict(self.config), "devices": bindings,
            "coordinate_mode": ("approximate_head_world" if self.view.anchoring else "display_offsets")
                               if "head" in bindings else "independent_role_origins",
            "source_color": "ISP BGR8 -> lossless RGB8; no resize, undistortion, overlay, JPEG",
            "timestamp_precision": "device double seconds preserved; host CLOCK_MONOTONIC ns; no hardware sync"}
        if getattr(self.view, "board_mode", False):
            self.manifest["coordinate_mode"] = "environment_board_world"
            self.manifest["environment_board"] = self.view.board_metadata()
        if getattr(self.view, "preset_mode", False):
            self.manifest["coordinate_mode"] = "preset_initial_world"
            self.manifest["preset_initialization"] = self.view.preset_metadata()
        write_json(self.session / "recording.json", self.manifest)
        self.state = "RECORDING"
        for client in self.clients.values():
            client.begin(self.session / "raw", sid, self.manifest["start_monotonic_ns"])
        notify("开始采集。再次按空格结束。")

    def stop(self, reason="space", stop_ns=None):
        if self.state != "RECORDING":
            return
        self.state = "STOPPING"
        self.manifest.update(stop_monotonic_ns=stop_ns or time.monotonic_ns(), stop_unix_ns=time.time_ns(),
                             stop_reason=reason, status="draining")
        write_json(self.session / "recording.json", self.manifest)
        for client in self.clients.values():
            if client.thread.is_alive():
                client.end(self.manifest["stop_monotonic_ns"])
        notify("采集结束，正在等待在途位姿并转换。")

    def _launch_conversion(self):
        stop = datetime.fromtimestamp(self.manifest["stop_unix_ns"]/1e9, ZoneInfo("Asia/Shanghai"))
        name = stop.strftime("%Y-%m-%d_%H-%M-%S-") + f"{stop.microsecond//1000:03d}"
        destination = self.session.parent / name
        number = 1
        while destination.exists():
            destination = self.session.parent / f"{name}_{number:02d}"
            number += 1
        os.rename(self.session, destination)
        self.session = destination
        errors = {r: c.snapshot()["error"] for r, c in self.clients.items() if c.snapshot()["error"]}
        self.manifest.update(status="converting", transport_errors=errors, stop_local_time=stop.isoformat())
        write_json(self.session / "recording.json", self.manifest)
        if errors:
            # Sequence/transport errors may hide data. Retain raw, require explicit inspection/retry.
            self.manifest["status"] = "raw_saved_export_failed"
            write_json(self.session / "recording.json", self.manifest)
            notify(f"原始数据已保留，通道异常，未自动导出：{self.session}\n{errors}")
            self.state = "IDLE"
            for client in self.clients.values():
                client.reset_error()
            return
        self.conversion_log = (self.session / "conversion.log").open("ab")
        self.conversion = subprocess.Popen([self.python, str(self.converter_script), "convert", str(self.session)],
            stdin=subprocess.DEVNULL, stdout=self.conversion_log, stderr=subprocess.STDOUT)
        self.state = "CONVERTING"

    def tick(self):
        if self.hotkey:
            for event in self.hotkey.drain():
                if event["event"] == "ready":
                    self.key_ready = True
                    notify("全局空格已启用：按一次开始，再按一次结束；Rerun 播放请使用鼠标。")
                elif event["event"] in ("error", "pending"):
                    self.key_ready = False
                    notify(event.get("message", "全局空格不可用"))
                elif event["event"] == "toggle" and self.key_ready:
                    now = time.monotonic()
                    if now-self.last_space < .4:
                        continue
                    self.last_space = now
                    try:
                        if self.state == "RECORDING":
                            self.stop(stop_ns=event["monotonic_ns"])
                        else:
                            self.begin(event["monotonic_ns"])
                    except (ValueError, OSError, RuntimeError) as exc:
                        notify(str(exc))
            if self.hotkey.process.poll() is not None:
                if self.key_ready:
                    self.key_ready = False
                    notify("全局按键监听已退出；当前采集将结束。")
                    self.stop("hotkey_listener_exited")
        if self.state == "RECORDING":
            try:
                current = anchor_snapshot(self.view, self.devices, time.monotonic()-self.viewer_start)
                for role, client in self.clients.items():
                    status = client.snapshot()
                    initial = self.manifest["devices"][role]
                    if (current[role]["display_segment"] != initial["display_segment"] or
                            current[role]["world_from_vio"] != initial["world_from_vio"]):
                        raise ValueError(f"{role}: 展示坐标重置")
                    p = status["pose"]
                    if (status["error"] or not client.thread.is_alive() or p is None or not p[0]["valid"]
                            or p[0]["epoch"] != initial["pose_epoch"]
                            or time.monotonic_ns()-p[0]["host_ns"] > self.cfg.fresh_seconds*1e9):
                        raise ValueError(f"{role}: 位姿中断或采集异常 {status['error']}")
                    if not status["images"] or time.monotonic()-status["images"][-1][1] > self.cfg.fresh_seconds:
                        raise ValueError(f"{role}: 图像中断")
                if time.monotonic()-self.last_disk_check > 1:
                    self.last_disk_check = time.monotonic()
                    if shutil.disk_usage(self.session).free < self.cfg.min_free_gb*1e9:
                        raise ValueError("磁盘剩余空间低于设定阈值")
            except ValueError as exc:
                self.stop(str(exc))
        if self.state == "STOPPING" and all(c.finished.is_set() for c in self.clients.values()):
            try:
                self._launch_conversion()
            except (OSError, ValueError, RuntimeError) as exc:
                self.state = "IDLE"
                if self.conversion_log is not None:
                    self.conversion_log.close()
                    self.conversion_log = None
                notify(f"保存/转换启动失败，原始目录保留在 {self.session}：{exc}")
        if self.state == "CONVERTING" and self.conversion.poll() is not None:
            code = self.conversion.returncode
            self.conversion_log.close()
            self.conversion_log = None
            self.manifest["status"] = "complete" if code == 0 else "raw_saved_export_failed"
            write_json(self.session / "recording.json", self.manifest)
            if code == 0:
                self.completed.append(str(self.session))
                notify(f"保存成功：{self.session}\n按空格可开始下一次。")
            else:
                notify(f"转换失败，原始数据已保留：{self.session}\n请查看 conversion.log，可离线重试。")
            self.state = "IDLE"
            self.conversion = None
            for client in self.clients.values():
                client.reset_error()

    def close(self):
        if self.hotkey:
            self.hotkey.close()
            self.hotkey = None
        if self.state == "RECORDING":
            self.stop("application_exit")
        # Keep the owning VIOs alive until in-flight poses and conversion finish.
        while self.state in ("STOPPING", "CONVERTING"):
            self.tick()
            time.sleep(.05)
        for client in self.clients.values():
            client.close()
