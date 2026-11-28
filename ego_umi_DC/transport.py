"""Bounded, threaded receivers for the repository's two ZMQ wire formats."""
from collections import Counter, deque
from dataclasses import dataclass
import math
import re
import struct
import threading
import time

import zmq


@dataclass(frozen=True)
class Packet:
    serial: str
    kind: str
    device_time: float
    receive_time: float  # seconds from ONE process-wide monotonic start
    payload: tuple
    pose_epoch: int | None = None
    pose_valid: bool | None = None
    loss_count: int | None = None


def parse_pose(serial, data, received):
    try:
        fields = data.decode("ascii").split()
        values = tuple(float(x) for x in fields[:8])
    except (ValueError, UnicodeError) as exc:
        raise ValueError("位姿包应为 ASCII: timestamp tx ty tz qx qy qz qw") from exc
    if len(fields) not in (8, 9, 11) or len(values) != 8 or not all(math.isfinite(x) for x in values):
        raise ValueError("位姿包应为 8 字段、9 字段（含 epoch）或 11 字段（含 epoch/valid/loss_count）")
    epoch = None
    if len(fields) >= 9:
        if not re.fullmatch(r"[0-9]{1,20}", fields[8]):
            raise ValueError("Invalid tracking epoch")
        epoch = int(fields[8])  # Do not lose uint64 precision by converting via float.
        if epoch >= 2**64:
            raise ValueError("Tracking epoch exceeds uint64")
    if sum(x*x for x in values[4:]) < 1e-16:
        raise ValueError("位姿四元数不能为零")
    valid, loss_count = None, None
    if len(fields) == 11:
        if fields[9] not in ("0", "1") or not re.fullmatch(r"[0-9]{1,20}", fields[10]):
            raise ValueError("Invalid tracking status/loss count")
        valid, loss_count = fields[9] == "1", int(fields[10])
        if loss_count >= 2**64:
            raise ValueError("Loss count exceeds uint64")
    return Packet(serial, "pose", values[0], received, (values[1:4], values[4:]), epoch, valid, loss_count)


def parse_images(serial, parts, received, endian="little"):
    if len(parts) != 3 or len(parts[0]) != 8:
        raise ValueError("图像包应为三段: double timestamp, left JPEG, right JPEG")
    timestamp = struct.unpack("<d" if endian == "little" else ">d", parts[0])[0]
    if not math.isfinite(timestamp):
        raise ValueError("图像时间戳不是有限数")
    if any(not p.startswith(b"\xff\xd8") or not p.endswith(b"\xff\xd9") for p in parts[1:]):
        raise ValueError("左右目必须是完整 JPEG 编码")
    return Packet(serial, "image", timestamp, received, (parts[1], parts[2]))


class PacketBuffer:
    """A pair is one packet. Overflow drops oldest PREVIEW data, never one eye."""
    def __init__(self, devices, capacity):
        self._queues = {(d.serial, k): deque(maxlen=4 if k == "image" else capacity)
                        for d in devices for k in ("image", "pose")}
        self._counts = Counter()
        self._errors = {}
        self._lock = threading.Lock()

    def put(self, packet):
        key = (packet.serial, packet.kind)
        with self._lock:
            queue = self._queues[key]
            self._counts[(packet.serial, packet.kind)] += 1
            if len(queue) == queue.maxlen:
                self._counts[(packet.serial, "queue_drops")] += 1
            queue.append(packet)

    def error(self, serial, message):
        with self._lock:
            self._counts[(serial, "invalid")] += 1
            self._errors[serial] = str(message)[:200]

    def drain(self):
        with self._lock:
            packets = [p for queue in self._queues.values() for p in queue]
            for queue in self._queues.values():
                queue.clear()
        return sorted(packets, key=lambda p: p.receive_time)

    def snapshot(self):
        with self._lock:
            return dict(self._counts), dict(self._errors)

    def discard(self, serial=None):
        with self._lock:
            for (sn, _), queue in self._queues.items():
                if serial is None or sn == serial:
                    queue.clear()
            if serial is None:
                self._errors.clear()
            else:
                self._errors.pop(serial, None)


class ZmqSource:
    def __init__(self, config, buffer, start_time):
        self.config, self.buffer, self.start_time = config, buffer, start_time
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._run, name="vio-zmq", daemon=True)

    def start(self):
        self.thread.start()
        if not self.ready.wait(3):
            self.close()
            raise RuntimeError("ZMQ 接收线程启动超时")
        if self.failure:
            raise RuntimeError(f"ZMQ 接收失败: {self.failure}")

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=3)

    def _run(self):
        context = zmq.Context()
        sockets = {}
        try:
            poller = zmq.Poller()
            for device in self.config.devices:
                for kind, endpoint in (("pose", device.pose_endpoint), ("image", device.image_endpoint)):
                    sock = context.socket(zmq.SUB)
                    sockets[sock] = (device.serial, kind)
                    sock.setsockopt(zmq.LINGER, 0)
                    sock.setsockopt(zmq.RCVHWM, 8 if kind == "image" else self.config.settings.queue_capacity)
                    sock.setsockopt(zmq.MAXMSGSIZE, 16 * 1024 * 1024)
                    sock.setsockopt(zmq.SUBSCRIBE, b"")
                    # CONFLATE is intentionally not used: images are multipart.
                    sock.connect(endpoint)
                    poller.register(sock, zmq.POLLIN)
            self.ready.set()
            while not self.stop_event.is_set():
                for sock, event in poller.poll(50):
                    if not event & zmq.POLLIN:
                        continue
                    serial, kind = sockets[sock]
                    for _ in range(16):  # fairness across all six subscriptions
                        try:
                            parts = sock.recv_multipart(flags=zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        received = time.monotonic() - self.start_time
                        try:
                            if kind == "pose":
                                if len(parts) != 1:
                                    raise ValueError("位姿包必须只有一段")
                                packet = parse_pose(serial, parts[0], received)
                            else:
                                packet = parse_images(serial, parts, received, self.config.settings.timestamp_endian)
                            self.buffer.put(packet)
                        except ValueError as exc:
                            self.buffer.error(serial, exc)
        except Exception as exc:
            self.failure = exc
        finally:
            self.ready.set()
            for sock in sockets:
                sock.close(linger=0)
            context.term()
