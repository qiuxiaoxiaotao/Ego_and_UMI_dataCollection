"""AprilTag observations for approximate one-time trajectory placement.

There is no tag-ID-to-device binding. Spatially adjacent tags form one visible
board; its visible tag centers supply the approximate starting position.
"""
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Full, Queue
import math
import threading

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class Target:
    rows: int
    cols: int
    size: float
    spacing: float
    family: str
    border_bits: int = 1

    @classmethod
    def load(cls, path, family):
        with Path(path).open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
        if not isinstance(raw, dict) or raw.get("target_type") != "aprilgrid":
            raise ValueError("target.yaml must describe an aprilgrid")
        rows, cols = raw.get("tagRows"), raw.get("tagCols")
        size, spacing = raw.get("tagSize"), raw.get("tagSpacing")
        if any(type(x) is not int or x < 1 for x in (rows, cols)):
            raise ValueError("tagRows/tagCols must be positive integers")
        if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
               for x in (size, spacing)) or size <= 0 or spacing < 0:
            raise ValueError("Invalid measured tagSize or tagSpacing")
        border_bits = raw.get("tagBorderBits", 1)
        if type(border_bits) is not int or border_bits < 1:
            raise ValueError("tagBorderBits must be a positive integer")
        return cls(rows, cols, float(size), float(spacing), raw.get("tagFamily", family), border_bits)


@dataclass
class FisheyeCamera:
    K: np.ndarray
    D: np.ndarray
    size: tuple
    reference_rotation: np.ndarray
    reference_translation: np.ndarray

    @classmethod
    def load(cls, device, size):
        path = Path(device.calibration)
        if not device.calibration or not path.is_file():
            raise ValueError(f"Camera {device.serial} settings missing: {path}")
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        try:
            if not fs.isOpened() or fs.getNode("Camera.type").string() != "KannalaBrandt8":
                raise ValueError("AprilGrid preview requires KannalaBrandt8 fisheye settings")
            prefix = "Camera2" if device.swap_eyes else "Camera"
            def number(key):
                node = fs.getNode(f"{prefix}.{key}")
                value = node.real()
                if node.empty() or not math.isfinite(value):
                    raise ValueError(f"Invalid {prefix}.{key}")
                return value
            fx, fy, cx, cy = [number(k) for k in ("fx", "fy", "cx", "cy")]
            if fx <= 0 or fy <= 0 or not (0 <= cx < size[0] and 0 <= cy < size[1]):
                raise ValueError(f"Camera {device.serial} intrinsics do not match aprilgrid.calibration_size")
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
            D = np.array([number(f"k{i}") for i in range(1, 5)], float)
            R, t = np.eye(3), np.zeros(3)
            if device.swap_eyes:
                # The displayed left view is now Camera2. Tlr converts this
                # eye back to the Camera/TrackStereo reference before anchoring.
                transform = fs.getNode("Tlr").mat()
                if transform is None or transform.shape not in ((3, 4), (4, 4)) or not np.isfinite(transform).all():
                    raise ValueError("Swapped head eyes require right-to-left Tlr")
                R, t = transform[:3, :3].copy(), transform[:3, 3].copy()
            return cls(K, D, tuple(size), R, t)
        finally:
            fs.release()

    def scaled_intrinsics(self, width, height):
        sx, sy = width/self.size[0], height/self.size[1]
        if abs(sx/sy - 1) > .02:
            raise ValueError("Camera JPEG aspect ratio differs from calibration_size; check crop/rotation")
        K = self.K.copy()
        K[0, :] *= sx
        K[1, :] *= sy
        return K


@dataclass(frozen=True)
class BoardObservation:
    role: str
    position: np.ndarray  # Head VIO reference-camera coordinates, meters.
    center: tuple
    tag_count: int
    error: float


@dataclass(frozen=True)
class DetectionFrame:
    stamp: float
    generation: int
    observations: tuple
    error: str = ""


class AprilGridDetector:
    def __init__(self, target, camera, max_error=3.):
        self.target, self.camera, self.max_error = target, camera, max_error
        families = {name: getattr(cv2.aruco, "DICT_APRILTAG_" + name[3:])
                    for name in ("tag16h5", "tag25h9", "tag36h10", "tag36h11")}
        if target.family not in families:
            raise ValueError(f"Unsupported AprilTag family: {target.family}")
        parameters = cv2.aruco.DetectorParameters()
        # Traditional Kalibr prints can use two black border cells. OpenCV's
        # default of one cannot decode those tags, even with the correct family.
        parameters.markerBorderBits = target.border_bits
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(families[target.family]), parameters)
        s = target.size / 2
        self.square = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)

    def marker_position(self, corners, K):
        points = np.asarray(corners, float).reshape(4, 1, 2)
        normalized = cv2.fisheye.undistortPoints(points, K, self.camera.D)
        if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 50:
            return None
        solved = cv2.solvePnPGeneric(self.square, normalized, np.eye(3), None,
                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
        candidates = []
        for rvec, tvec in zip(solved[1], solved[2]):
            if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
                continue
            R = cv2.Rodrigues(rvec)[0]
            if np.min((self.square @ R.T + tvec.reshape(3))[:, 2]) <= .02:
                continue
            projected = cv2.fisheye.projectPoints(self.square.reshape(-1, 1, 3), rvec, tvec, K, self.camera.D)[0]
            error = float(np.sqrt(np.mean(np.sum((projected - points)**2, axis=2))))
            if error <= self.max_error:
                candidates.append((error, tvec.reshape(3)))
        return min(candidates, key=lambda x: x[0]) if candidates else None

    def detect(self, jpeg):
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Cannot decode head image for AprilGrid")
        height, width = gray.shape
        K = self.camera.scaled_intrinsics(width, height)
        corners, ids, _ = self.detector.detectMarkers(gray)
        if ids is None:
            return ()
        tags = []
        for quad in corners:
            quad = quad.reshape(4, 2).astype(float)
            size = float(np.mean(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)))
            if size < 8:
                continue
            pose = self.marker_position(quad, K)
            if pose is not None:
                error, position = pose
                tags.append((quad.mean(axis=0), size, position, error))
        # Cluster before classifying left/right, so a board across the center
        # does not create two hand anchors. Duplicate IDs on two boards are OK.
        groups, remaining = [], set(range(len(tags)))
        while remaining:
            group = [remaining.pop()]
            cursor = 0
            while cursor < len(group):
                i = group[cursor]
                for j in list(remaining):
                    distance = np.linalg.norm(tags[i][0] - tags[j][0])
                    if distance <= 1.55 * (1 + self.target.spacing) * (tags[i][1] + tags[j][1]) / 2:
                        group.append(j)
                        remaining.remove(j)
                cursor += 1
            groups.append(group)
        best = {}
        for group in groups:
            center = np.mean([tags[i][0] for i in group], axis=0)
            position = np.mean([tags[i][2] for i in group], axis=0)
            position = self.camera.reference_rotation @ position + self.camera.reference_translation
            role = "left_hand" if center[0] < width/2 else "right_hand"
            error = float(np.mean([tags[i][3] for i in group]))
            observation = BoardObservation(role, position, tuple(center), len(group), error)
            score = (len(group), sum(tags[i][1]**2 for i in group))
            if role not in best or score > best[role][0]:
                best[role] = (score, observation)
        return tuple(value[1] for value in best.values())


def make_detector(config):
    if not config.aprilgrid.enabled:
        return None
    if any(not d.role for d in config.devices):
        raise ValueError("AprilGrid mode requires explicit device roles in config.yaml")
    head = next((d for d in config.devices if d.role == "head"), None)
    if head is None or not any(d.role in {"left_hand", "right_hand"} for d in config.devices):
        return None
    options = config.aprilgrid
    return AprilGridDetector(Target.load(options.target, options.family),
                             FisheyeCamera.load(head, options.calibration_size), options.max_reprojection_error)


class DetectionWorker:
    """Bounded latest-frame mailbox; slow detection cannot block the viewer."""
    def __init__(self, detector):
        self.detector = detector
        self.inputs, self.outputs = Queue(maxsize=1), Queue(maxsize=2)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._run, name="aprilgrid-detection", daemon=True)
        self.thread.start()

    @staticmethod
    def _latest(queue, item):
        try:
            queue.put_nowait(item)
        except Full:
            try:
                queue.get_nowait()
            except Empty:
                pass
            queue.put_nowait(item)

    def submit(self, stamp, generation, jpeg):
        self._latest(self.inputs, (stamp, generation, jpeg))

    def drain(self):
        result = []
        while True:
            try:
                result.append(self.outputs.get_nowait())
            except Empty:
                return result

    def _run(self):
        while not self.stopped.is_set():
            try:
                stamp, generation, jpeg = self.inputs.get(timeout=.1)
            except Empty:
                continue
            try:
                result = DetectionFrame(stamp, generation, self.detector.detect(jpeg))
            except Exception as error:
                result = DetectionFrame(stamp, generation, (), str(error))
            if not self.stopped.is_set():
                self._latest(self.outputs, result)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
