"""Synthetic stereo feeds and known camera poses; never accesses a camera."""
import math
import threading
import time

import cv2
import numpy as np

from .geometry import quaternion_matrix
from .transport import Packet


def demo_image(index, eye, seconds, serial):
    image = np.full((512, 640, 3), (24, 27, 32), np.uint8)
    color = [(130, 210, 70), (255, 155, 75), (60, 165, 255)][index % 3]
    for radius in (70, 140, 220):
        cv2.circle(image, (320, 270), radius, (65, 70, 78), 1, cv2.LINE_AA)
    cv2.line(image, (80, 270), (560, 270), (70, 75, 80), 1)
    cv2.line(image, (320, 45), (320, 490), (70, 75, 80), 1)
    x = int(320 + 140 * math.sin(seconds * 0.8 + index)) + (12 if eye == "RIGHT" else -12)
    y = int(270 + 95 * math.cos(seconds * 0.6 + index))
    cv2.circle(image, (x, y), 28, color, -1, cv2.LINE_AA)
    cv2.putText(image, f"SIMULATED  {serial}  {eye}", (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(image, f"t = {seconds:07.2f} s", (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 225, 230), 1)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("模拟 JPEG 编码失败")
    return encoded.tobytes()


class DemoSource:
    def __init__(self, config, buffer, start_time):
        self.config, self.buffer, self.start_time = config, buffer, start_time
        self.stop_event = threading.Event()
        self.failure = None
        self.thread = threading.Thread(target=self._run, name="vio-demo", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def _run(self):
        try:
            last_image = -math.inf
            fps = max(self.config.settings.pose_fps, self.config.settings.image_fps)
            while not self.stop_event.is_set():
                t = time.monotonic() - self.start_time
                image_due = t - last_image >= 1 / self.config.settings.image_fps
                for i, device in enumerate(self.config.devices):
                    # Different device clock origins, with the SAME host timeline.
                    stamp = 10000.0 * (i + 1) + t
                    if image_due:
                        images = tuple(demo_image(i, eye, t, device.serial) for eye in ("LEFT", "RIGHT"))
                        self.buffer.put(Packet(device.serial, "image", stamp, t, images))
                    yaw = 0.5 * t + i * 0.4
                    q = np.array([0, 0, math.sin(yaw/2), math.cos(yaw/2)])
                    p = np.array([i * 3 + 0.45 * math.sin(t * 0.6),
                                  0.35 * math.sin(t * 0.9 + i),
                                  0.2 * math.sin(t * 0.5 + i)])
                    if device.pose_convention == "T_cw":
                        p, q = -quaternion_matrix(q).T @ p, q * [-1, -1, -1, 1]
                    self.buffer.put(Packet(device.serial, "pose", stamp, t, (tuple(p), tuple(q))))
                if image_due:
                    last_image = t
                self.stop_event.wait(max(0.001, 1/fps - (time.monotonic()-self.start_time-t)))
        except Exception as exc:
            self.failure = exc
