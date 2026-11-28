"""The supplied b1 URDF, placed around the user-selected stereo midpoint.

Meshes keep their original metric coordinates. The fixed model transform maps
base_link into an optical frame (X right, Y down, Z forward) whose origin is P.
This is a display mounting convention, not a measured CAD-to-optical extrinsic.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import rerun as rr


URDF_PATH = Path(__file__).with_name("b1") / "urdf/b1.urdf"
REFERENCE_POINT = np.array([-.1274220496416092, 0., .06898445636034012])
# The two lens axes in the supplied CAD point 20 degrees below base_link +X.
_pitch = np.deg2rad(20.)
CAMERA_IN_BASE = np.column_stack((
    [0., -1., 0.],
    [-np.sin(_pitch), 0., -np.cos(_pitch)],
    [np.cos(_pitch), 0., -np.sin(_pitch)],
))
BASE_IN_REFERENCE = np.eye(4)
BASE_IN_REFERENCE[:3, :3] = CAMERA_IN_BASE.T
BASE_IN_REFERENCE[:3, 3] = -CAMERA_IN_BASE.T @ REFERENCE_POINT
# No live finger positions are published. Use the same fixed opening as the
# model confirmation figure; this does not command the physical gripper.
DISPLAY_JOINTS = {"gripper_finger_joint1": -.02, "gripper_finger_joint2": .02}
HAND_ROLES = {"left_hand", "right_hand"}


def _vector(text, default):
    values = np.asarray(default, float) if text is None else np.array([float(v) for v in text.split()])
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("URDF vectors must contain three finite numbers")
    return values


def _origin(element):
    transform = np.eye(4)
    if element is None:
        return transform
    transform[:3, 3] = _vector(element.get("xyz"), [0, 0, 0])
    roll, pitch, yaw = _vector(element.get("rpy"), [0, 0, 0])
    sr, sp, sy = np.sin([roll, pitch, yaw])
    cr, cp, cy = np.cos([roll, pitch, yaw])
    transform[:3, :3] = [
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr],
    ]
    return transform


@dataclass(frozen=True)
class VisualMesh:
    name: str
    transform: np.ndarray
    contents: bytes
    color: tuple


@dataclass(frozen=True)
class GripperModel:
    visuals: tuple

    def log(self, emit, stamp, root, color):
        """Log geometry temporally once per appearance, never once per pose."""
        emit(stamp, root, rr.Transform3D(
            translation=BASE_IN_REFERENCE[:3, 3], mat3x3=BASE_IN_REFERENCE[:3, :3]))
        for visual in self.visuals:
            # A light role tint distinguishes the two devices without altering
            # their mesh dimensions or introducing a ball at the reference point.
            tint = np.r_[.7*np.array(visual.color[:3]) + .3*np.array(color)/255., visual.color[3]]
            emit(stamp, f"{root}/{visual.name}",
                 rr.Transform3D(translation=visual.transform[:3, 3], mat3x3=visual.transform[:3, :3]),
                 rr.Asset3D(contents=visual.contents, media_type=rr.MediaType.STL, albedo_factor=tint))


@lru_cache(maxsize=1)
def load_gripper_model():
    """Read only URDF visuals (not collision duplicates); no ROS dependency."""
    robot = ET.parse(URDF_PATH).getroot()
    links = {link.get("name"): link for link in robot.findall("link")}
    if "base_link" not in links:
        raise ValueError("b1 URDF must contain base_link")
    transforms = {"base_link": np.eye(4)}
    pending = list(robot.findall("joint"))
    while pending:
        progress = False
        for joint in list(pending):
            parent, child = joint.find("parent").get("link"), joint.find("child").get("link")
            if parent not in transforms:
                continue
            local = _origin(joint.find("origin"))
            kind = joint.get("type")
            if kind == "prismatic":
                axis_node = joint.find("axis")
                axis = _vector(None if axis_node is None else axis_node.get("xyz"), [1, 0, 0])
                length = np.linalg.norm(axis)
                if length < 1e-12:
                    raise ValueError("URDF prismatic joint axis cannot be zero")
                value = DISPLAY_JOINTS.get(joint.get("name"), 0.)
                limit = joint.find("limit")
                if limit is not None and not float(limit.get("lower")) <= value <= float(limit.get("upper")):
                    raise ValueError(f"Display opening exceeds {joint.get('name')} limits")
                local[:3, 3] += local[:3, :3] @ (axis/length*value)
            elif kind != "fixed":
                raise ValueError(f"Unsupported b1 display joint type: {kind}")
            if child in transforms:
                raise ValueError("URDF link has multiple parents or a cycle")
            transforms[child] = transforms[parent] @ local
            pending.remove(joint)
            progress = True
        if not progress:
            raise ValueError("URDF joints are not connected to base_link")
    visuals = []
    for name, link in links.items():
        if name not in transforms:
            raise ValueError(f"URDF link is disconnected: {name}")
        for index, visual in enumerate(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                raise ValueError("b1 visual geometry must be an STL mesh")
            filename = mesh.get("filename", "")
            prefix = f"package://{robot.get('name')}/"
            path = (URDF_PATH.parent.parent / filename[len(prefix):] if filename.startswith(prefix)
                    else URDF_PATH.parent / filename)
            if path.suffix.lower() != ".stl":
                raise ValueError(f"Unsupported b1 mesh: {filename}")
            transform = transforms[name] @ _origin(visual.find("origin"))
            scale = _vector(mesh.get("scale"), [1, 1, 1])
            if np.any(scale <= 0):
                raise ValueError("URDF mesh scale must be positive")
            transform[:3, :3] = transform[:3, :3] @ np.diag(scale)
            color_node = visual.find("material/color")
            color = tuple(map(float, color_node.get("rgba").split())) if color_node is not None else (.7,.7,.7,1.)
            if len(color) != 4 or not np.isfinite(color).all() or any(c < 0 or c > 1 for c in color):
                raise ValueError("Invalid URDF material color")
            contents = path.read_bytes()
            if len(contents) < 84:
                raise ValueError(f"Empty or truncated b1 mesh: {path}")
            visuals.append(VisualMesh(f"{name}/visual_{index}", transform, contents, color))
    if not visuals:
        raise ValueError("b1 URDF has no visuals")
    return GripperModel(tuple(visuals))


def camera_to_midpoint(device):
    """Midpoint of the optical centers in the published reference (left) eye.

    swap_eyes changes image presentation only; it does not change the VIO pose frame.
    The lack of a CAD-to-optical depth extrinsic is intentionally left as the same
    display approximation used when the user selected the model reference point.
    """
    if not device.calibration:
        print(f"{device.serial}: no stereo calibration; using b1 nominal 60 mm baseline for P.", flush=True)
        return np.array([.03, 0., 0.])
    path = Path(device.calibration)
    if not path.is_file():
        raise ValueError(f"Hand camera calibration missing: {path}")
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    try:
        transform = fs.getNode("Tlr").mat() if fs.isOpened() else None
        if (transform is None or transform.shape not in ((3,4), (4,4)) or not np.isfinite(transform).all()
                or np.linalg.norm(transform[:3,3]) < 1e-6):
            raise ValueError(f"Hand camera needs valid right-to-left Tlr for the midpoint: {path}")
        return transform[:3,3].astype(float)/2
    finally:
        fs.release()
