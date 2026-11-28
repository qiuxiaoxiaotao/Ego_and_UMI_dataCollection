"""Dedicated per-device receivers/writers; all PAIR operations stay on one thread."""
from collections import deque
import json
import math
from pathlib import Path
import queue
import threading
import time

import zmq

from .raw import RawWriter


def parse_message(parts):
    if not parts or len(parts[0]) > 16384:
        raise ValueError("无效采集消息头")
    h = json.loads(parts[0])
    if h.get("version") != 1 or h.get("kind") not in ("hello", "image", "pose", "started", "stopped", "reset"):
        raise ValueError("采集协议版本或消息类型错误；请重编译 VIO")
    kind = h["kind"]
    if kind in ("image", "pose"):
        for key in ("seq", "host_ns"):
            if type(h.get(key)) is not int or h[key] <= 0:
                raise ValueError(f"无效采集 {key}")
        if not isinstance(h.get("device_time"), (int, float)) or not math.isfinite(h["device_time"]):
            raise ValueError("无效设备时间戳")
    if kind == "image":
        if any(type(h.get(k)) is not int or not 0 < h[k] <= 8192 for k in ("height", "width")):
            raise ValueError("无效图像大小")
        if len(parts) not in (1, 3) or bool(h.get("capture")) != (len(parts) == 3):
            raise ValueError("原始图像消息不完整")
        if len(parts) == 3 and any(len(x) != h["height"]*h["width"]*3 for x in parts[1:]):
            raise ValueError("原始图像字节数不匹配")
    else:
        if len(parts) != 1:
            raise ValueError("元数据消息不应包含图像")
    if kind == "pose":
        if (h.get("convention") != "T_cw" or type(h.get("valid")) is not bool
                or type(h.get("epoch")) is not int or not 0 <= h["epoch"] < 2**64
                or not isinstance(h.get("pose"), list) or len(h["pose"]) != 7
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in h["pose"])):
            raise ValueError("无效原始 VIO 位姿")
    return h


class CaptureClient:
    def __init__(self, device, endpoint, cfg):
        self.device, self.endpoint, self.cfg = device, endpoint, cfg
        self.commands = queue.Queue(maxsize=8)
        self.quit = threading.Event()
        self.finished = threading.Event()
        self.finished.set()
        self.lock = threading.Lock()
        self.images = deque(maxlen=90)
        self.last_pose = None
        self.last_hello = 0.0
        self.error = ""
        self.capture = ""
        self.writer = None
        self.received_full = 0
        self.expected_full = None
        self.start_ns = 0
        self.stop_ns = None
        self.stop_deadline = None
        self.started = False
        self.thread = threading.Thread(target=self._run, name=f"record-{device.role}", daemon=True)

    def start(self):
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return {"images": list(self.images), "pose": self.last_pose,
                    "hello": self.last_hello, "error": self.error, "started": self.started}

    def begin(self, root, capture, start_ns):
        self.finished.clear()
        self.commands.put_nowait(("start", root, capture, start_ns))

    def end(self, stop_ns):
        self.commands.put_nowait(("stop", stop_ns))

    def reset_error(self):
        if self.thread.is_alive():
            self.commands.put_nowait(("reset",))

    def close(self):
        self.quit.set()
        self.thread.join(timeout=5)

    def _error(self, text):
        with self.lock:
            self.error = self.error or str(text)

    def _finish(self):
        if self.writer is not None:
            self.writer.event({"kind": "transport_summary", "received": self.received_full,
                               "expected": self.expected_full, "error": self.error})
            self.writer.close()
            self.writer = None
        self.capture = ""
        self.stop_deadline = None
        with self.lock:
            self.started = False
        self.finished.set()

    def _run(self):
        context = zmq.Context()
        sock = context.socket(zmq.PAIR)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVHWM, 8)
        sock.setsockopt(zmq.SNDTIMEO, 200)
        sock.setsockopt(zmq.MAXMSGSIZE, 256*1024*1024)
        try:
            sock.connect(self.endpoint)
            while not self.quit.is_set():
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    command = None
                if command:
                    if command[0] == "start":
                        _, root, capture, self.start_ns = command
                        if self.writer is not None:
                            raise RuntimeError("上一轮采集尚未结束")
                        self.capture = capture
                        self.stop_ns = self.stop_deadline = self.expected_full = None
                        self.received_full = 0
                        self.writer = RawWriter(Path(root) / self.device.role, self.cfg.chunk_frames)
                        with self.lock:
                            self.error = ""
                            self.started = False
                        sock.send_string("START " + capture)
                    elif command[0] == "stop":
                        self.stop_ns = command[1]
                        self.stop_deadline = time.monotonic() + self.cfg.drain_seconds
                        sock.send_string("STOP " + self.capture)
                    else:
                        sock.send_string("RESET")
                if sock.poll(10):
                    parts = sock.recv_multipart()
                    h = parse_message(parts)
                    now = time.monotonic()
                    kind = h["kind"]
                    with self.lock:
                        if kind == "hello":
                            self.last_hello = now
                            if h.get("error"):
                                self.error = self.error or h["error"]
                        elif kind == "image":
                            self.images.append((h, now))
                        elif kind == "pose":
                            self.last_pose = (h, now)
                        elif kind == "started" and h.get("capture") == self.capture:
                            self.started = True
                        elif kind == "reset" and self.writer is None:
                            self.error = ""
                    if self.writer is not None:
                        if kind == "image" and h.get("capture") == self.capture:
                            self.received_full += 1
                            if h["host_ns"] >= self.start_ns and (self.stop_ns is None or h["host_ns"] <= self.stop_ns):
                                self.writer.image(h, parts[1:])
                        elif kind == "pose":
                            # Include in-flight boundary poses; export chooses the requested interval.
                            self.writer.pose(h)
                        elif kind in ("started", "stopped", "hello"):
                            self.writer.event(h)
                            if kind == "stopped" and h.get("capture") == self.capture:
                                self.expected_full = h["images"]
                if self.stop_deadline is not None and time.monotonic() >= self.stop_deadline:
                    if self.expected_full is None or self.expected_full != self.received_full:
                        self._error(f"采集结束确认不完整: received={self.received_full}, expected={self.expected_full}")
                    self._finish()
        except Exception as exc:
            self._error(exc)
        finally:
            try:
                if self.capture:
                    sock.send_string("STOP " + self.capture, flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass
            try:
                self._finish()
            except Exception as exc:
                self._error(exc)
                self.finished.set()
            sock.close(linger=0)
            context.term()
