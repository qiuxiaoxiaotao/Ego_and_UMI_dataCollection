"""SE(3) conversion and translation-only display anchoring."""
import numpy as np


def normalize_quaternion(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("四元数必须为四个有限数，顺序 xyzw")
    scale = np.max(np.abs(q))
    if scale < 1e-12:
        raise ValueError("四元数长度为零")
    scaled = q / scale
    return scaled / np.linalg.norm(scaled)


def quaternion_matrix(q):
    x, y, z, w = normalize_quaternion(q)
    return np.array([
        [1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)],
    ])


def camera_in_world(translation, quaternion, convention):
    t = np.asarray(translation, dtype=np.float64)
    if t.shape != (3,) or not np.isfinite(t).all():
        raise ValueError("平移必须为三个有限数")
    q = normalize_quaternion(quaternion)
    if convention == "T_wc":
        return t, q
    if convention != "T_cw":
        raise ValueError(f"未知位姿约定: {convention}")
    # T_wc = inv(T_cw), including the rotation of the translated origin.
    return -quaternion_matrix(q).T @ t, q * [-1, -1, -1, 1]


class DisplayAnchor:
    def __init__(self, offset):
        self.offset = np.asarray(offset, dtype=np.float64)
        self.origin = None

    def reset(self):
        self.origin = None

    def apply(self, world_position):
        p = np.asarray(world_position, dtype=np.float64)
        if self.origin is None:
            self.origin = p.copy()
        return p - self.origin + self.offset


def quaternion_product(a, b):
    """Compose rotations in xyzw order: R(result) = R(a) @ R(b)."""
    a, b = normalize_quaternion(a), normalize_quaternion(b)
    return normalize_quaternion(np.r_[a[3]*b[:3] + b[3]*a[:3] + np.cross(a[:3], b[:3]),
                                      a[3]*b[3] - np.dot(a[:3], b[:3])])


def matrix_quaternion(matrix):
    """Stable SO(3) -> xyzw, including rotations near 180 degrees."""
    r = np.asarray(matrix, dtype=float)
    k = np.array([[r[0,0]-r[1,1]-r[2,2], r[0,1]+r[1,0], r[0,2]+r[2,0], r[2,1]-r[1,2]],
                  [r[0,1]+r[1,0], r[1,1]-r[0,0]-r[2,2], r[1,2]+r[2,1], r[0,2]-r[2,0]],
                  [r[0,2]+r[2,0], r[1,2]+r[2,1], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
                  [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)]])
    return normalize_quaternion(np.linalg.eigh(k)[1][:, -1])


class RigidAnchor:
    """Fixed transform into the shared world; compatible with saved bindings."""
    def __init__(self, transform):
        self.matrix = np.asarray(transform[:3, :3], float).copy()
        self.start = np.asarray(transform[:3, 3], float).copy()
        self.origin = np.zeros(3)
        self.rotation = matrix_quaternion(self.matrix)

    def apply(self, position, quaternion):
        return self.matrix @ position + self.start, quaternion_product(self.rotation, quaternion)


def quaternion_interpolate(a, b, fraction):
    a, b = normalize_quaternion(a), normalize_quaternion(b)
    dot = float(a @ b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > .9995:
        return normalize_quaternion((1-fraction)*a + fraction*b)
    angle = np.arccos(np.clip(dot, -1, 1))
    return (np.sin((1-fraction)*angle)*a + np.sin(fraction*angle)*b) / np.sin(angle)


class RelativeAnchor:
    """One visual position and assumed head orientation, fixed for this segment."""
    def __init__(self, start_position, head_quaternion, local_position, local_quaternion):
        self.start = np.asarray(start_position, dtype=float).copy()
        self.origin = np.asarray(local_position, dtype=float).copy()
        self.rotation = quaternion_product(head_quaternion,
                                           normalize_quaternion(local_quaternion) * [-1, -1, -1, 1])
        self.matrix = quaternion_matrix(self.rotation)

    def apply(self, position, quaternion):
        return (self.start + self.matrix @ (np.asarray(position) - self.origin),
                quaternion_product(self.rotation, quaternion))
