"""Fixed AprilGrid geometry, full-board fisheye pose and bounded image requests."""
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue, Empty, Full
from urllib.parse import urlsplit
import hashlib
import json
import math
import threading
import time

import cv2
import numpy as np
import yaml
import zmq

from .aprilgrid import Target, FisheyeCamera
from .geometry import quaternion_matrix, matrix_quaternion


def board_endpoint(device):
    url = urlsplit(device.pose_endpoint)
    if url.scheme == "tcp" and url.hostname in ("localhost", "127.0.0.1") and 0 < url.port < 65533:
        return f"tcp://127.0.0.1:{url.port + 3}"
    if device.pose_endpoint.startswith("ipc://"):
        return device.pose_endpoint + ".board"
    raise ValueError("Environment board requires local VIO endpoints")


def pose_matrix(sample):
    result = np.eye(4)
    result[:3, :3] = quaternion_matrix(sample.quaternion)
    result[:3, 3] = sample.position
    return result


def inverse(transform):
    result = np.eye(4)
    result[:3, :3] = transform[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ transform[:3, 3]
    return result


def rotation_angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1, 1))))


def upright_world(board_from_vio):
    """Board origin retained; fix Z-up once using an initialized VIO's gravity."""
    z = board_from_vio[:3, :3] @ np.array([0., 0., 1.])
    z /= np.linalg.norm(z)
    x = np.array([1., 0., 0.]) - z*z[0]
    if np.linalg.norm(x) < .1:
        x = np.array([0., 1., 0.]) - z*z[1]
    x /= np.linalg.norm(x)
    result = np.eye(4)
    result[:3, :3] = np.stack((x, np.cross(z, x), z))
    return result


class BoardSpec:
    def __init__(self, path, family="tag36h11"):
        self.path = Path(path)
        self.target = Target.load(path, family)
        raw = yaml.safe_load(self.path.read_text())
        ids = raw.get("tagIdsBottomToTop")
        t = self.target
        if (not isinstance(ids, list) or len(ids) != t.rows or
                any(not isinstance(row, list) or len(row) != t.cols for row in ids)):
            raise ValueError("Environment board needs its actual tagIdsBottomToTop layout")
        flat = [i for row in ids for i in row]
        if any(type(i) is not int or i < 0 for i in flat) or len(set(flat)) != len(flat):
            raise ValueError("Environment board IDs must be unique nonnegative integers")
        order = raw.get("decodedCornerOrder")
        if not isinstance(order, list) or len(order) != 4 or set(order) != {"TL", "TR", "BR", "BL"}:
            raise ValueError("decodedCornerOrder must specify the printed marker orientation")
        self.ids, self.corners, self.cells = ids, {}, {}
        d, h = t.size*(1+t.spacing), t.size/2
        offsets = {"TL": [-h,h,0], "TR": [h,h,0], "BR": [h,-h,0], "BL": [-h,-h,0]}
        for row, values in enumerate(ids):
            for col, tag in enumerate(values):
                center = np.array([(col-(t.cols-1)/2)*d, (row-(t.rows-1)/2)*d, 0.])
                self.corners[tag] = np.array([center+offsets[k] for k in order])
                self.cells[tag] = (row, col)
        self.size = np.array([t.cols*t.size+(t.cols-1)*t.size*t.spacing,
                              t.rows*t.size+(t.rows-1)*t.size*t.spacing])
        self.metadata = dict(raw, origin="tag_area_center", axes="X right, Y up, Z out of printed front",
                             config_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest())
        source = self.path.parent / raw.get("sourcePdf", "")
        if source.is_file():
            self.metadata["source_pdf_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Observation:
    board_from_camera: np.ndarray
    ids: tuple
    error: float  # RMS pixels at calibration resolution


class BoardDetector:
    def __init__(self, spec, camera, options):
        self.spec, self.camera, self.options = spec, camera, options
        self.diagnostics = {}
        params = cv2.aruco.DetectorParameters()
        params.markerBorderBits = spec.target.border_bits
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, "DICT_APRILTAG_"+spec.target.family[3:]))
        if max(spec.corners) >= len(dictionary.bytesList):
            raise ValueError("Board ID exceeds dictionary size")
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def detect(self, jpeg):
        self.diagnostics = {}
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Invalid environment-board image")
        corners, ids, _ = self.detector.detectMarkers(gray)
        self.visible_tags = 0 if ids is None else sum(int(i) in self.spec.corners for i in ids.ravel())
        if ids is None:
            self.diagnostics = {"visible_tags": 0, "image_size": [gray.shape[1], gray.shape[0]]}
            return self._reject("NO_TAGS", "No AprilTags decoded")
        return self.solve(corners, ids.ravel(), gray.shape[1], gray.shape[0])

    def _reject(self, stage, reason):
        self.diagnostics.update(stage=stage, reason=reason)
        return None

    def solve(self, corners, ids, width, height):
        known = [(int(i), np.asarray(c, float).reshape(4, 2)) for i, c in zip(ids, corners) if int(i) in self.spec.corners]
        self.diagnostics = dict(visible_tags=len(known), image_size=[int(width), int(height)],
            ids=[int(i) for i in ids], corners=[np.asarray(c).reshape(4,2).tolist() for c in corners],
            pixel_limit=self.options.max_reprojection_error)
        if len({i for i, _ in known}) != len(known):
            raise ValueError("Duplicate target IDs: hide other copies of the board")
        known = [(i,c) for i,c in known if np.mean(np.linalg.norm(c-np.roll(c,1,axis=0),axis=1)) >= 12*width/self.camera.size[0]]
        self.diagnostics["large_enough_tags"] = len(known)
        if len(known) < self.options.min_tags:
            return self._reject("TAG_SIZE_COUNT", f"{len(known)}/{self.diagnostics['visible_tags']} tags have usable size; need {self.options.min_tags}")
        K = self.camera.scaled_intrinsics(width, height)
        scale = width/self.camera.size[0]
        obj = np.concatenate([self.spec.corners[i] for i, _ in known])
        pixels = np.concatenate([c for _, c in known]).reshape(-1, 1, 2)
        normalized = cv2.fisheye.undistortPoints(pixels, K, self.camera.D)
        if not np.isfinite(normalized).all() or np.max(np.abs(normalized)) > 50:
            return self._reject("FISHEYE_RAYS", "Invalid/extreme undistorted rays; check image/calibration correspondence")
        # A planar board is degenerate for EPNP's minimal RANSAC samples.
        # Reject outliers with its homography, then estimate metric pose by IPPE.
        # Equal sensor-pixel errors become very different ray errors near the
        # fisheye edge. Use the local inverse-projection Jacobian ONLY to seed
        # RANSAC; decide final corner inliers in the original sensor pixels.
        dx = (cv2.fisheye.undistortPoints(pixels + [.25,0.], K, self.camera.D)-normalized)/.25
        dy = (cv2.fisheye.undistortPoints(pixels + [0.,.25], K, self.camera.D)-normalized)/.25
        jacobian = np.stack((dx[:,0,:], dy[:,0,:]), axis=2)
        if not np.isfinite(jacobian).all():
            return self._reject("FISHEYE_RAYS", "Invalid inverse-projection derivative")
        ray_per_pixel = np.linalg.svd(jacobian, compute_uv=False)[:,0]
        pixel_limit = self.options.max_reprojection_error * scale
        homography, mask = cv2.findHomography(obj[:,:2], normalized.reshape(-1,2), cv2.RANSAC,
            pixel_limit*float(ray_per_pixel.max()), maxIters=1000, confidence=.999)
        if homography is None or mask is None:
            return self._reject("BOARD_HOMOGRAPHY", "No consistent planar layout from decoded IDs/corners")
        predicted_rays = cv2.perspectiveTransform(obj[:,:2].reshape(-1,1,2), homography)
        predicted_pixels = cv2.fisheye.distortPoints(predicted_rays, K, self.camera.D)
        corner_errors = np.linalg.norm((predicted_pixels-pixels).reshape(-1,2), axis=1)
        corner_inliers = np.isfinite(corner_errors) & (corner_errors <= pixel_limit)
        counts = corner_inliers.reshape(-1,4).sum(axis=1)
        # Keep the good corners of a tag with one damaged corner; do not discard
        # three geometrically consistent observations because of the fourth.
        selected = [k for k,n in enumerate(counts) if n>=3]
        good_ids = tuple(known[k][0] for k in selected)
        cells = [self.spec.cells[i] for i in good_ids]
        rows, cols = len({c[0] for c in cells}), len({c[1] for c in cells})
        self.diagnostics.update(inlier_tags=len(good_ids), inlier_tag_ids=list(good_ids),
                                inlier_corners=int(corner_inliers.sum()), rows=rows, columns=cols)
        if (len(good_ids)<self.options.min_tags or len({c[0] for c in cells})<2 or len({c[1] for c in cells})<2):
            return self._reject("BOARD_INLIERS", f"{len(known)} usable tags -> {len(good_ids)} geometrically consistent tags in {rows} rows/{cols} columns; need {self.options.min_tags} tags in >=2 rows/columns")
        ix = np.array([4*k+j for k in selected for j in range(4) if corner_inliers[4*k+j]])
        obj, pixels, normalized = obj[ix].copy(), pixels[ix].copy(), normalized[ix].copy()
        solved = cv2.solvePnPGeneric(obj, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        hypotheses = list(zip(solved[1], solved[2]))
        # IPPE has a numerical singularity for exactly fronto-parallel views in
        # some OpenCV versions. A planar iterative seed covers that case.
        ok, rv, tv = cv2.solvePnP(obj, normalized, np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            hypotheses.append((rv, tv))
        candidates = []
        errors = []
        front_facing = 0
        for rvec, tvec in hypotheses:
            R, t = cv2.Rodrigues(rvec)[0], tvec.reshape(3)
            if not np.isfinite(R).all() or not np.isfinite(t).all():
                continue
            if np.min((obj @ R.T+t)[:,2]) <= .02 or R[:,2] @ t >= 0:
                continue
            front_facing += 1
            projected = cv2.fisheye.projectPoints(obj.reshape(-1,1,3), rvec, tvec, K, self.camera.D)[0]
            error = float(np.sqrt(np.mean(np.sum((projected-pixels)**2,axis=2)))/scale)
            if math.isfinite(error): errors.append(error)
            if error <= self.options.max_reprojection_error:
                T = np.eye(4); T[:3,:3], T[:3,3] = R, t
                candidates.append((error, inverse(T)))
        candidates.sort(key=lambda c:c[0])
        self.diagnostics.update(front_facing_candidates=front_facing, candidate_rms_pixels=errors)
        if not candidates:
            if errors:
                return self._reject("REPROJECTION", f"Best fisheye RMS {min(errors):.3f}px exceeds {self.options.max_reprojection_error:g}px")
            return self._reject("POSE_FACING", "No finite front-facing pose; check printed corner orientation/calibration")
        if any(error-candidates[0][0]<.1 and
               rotation_angle(candidates[0][1][:3,:3],T[:3,:3])>5 for error,T in candidates[1:]):
            return self._reject("POSE_AMBIGUITY", "Two different board orientations have nearly identical pixel error")
        self.diagnostics.update(stage="POSE_OK", reason=f"{len(good_ids)} tags, RMS={candidates[0][0]:.3f}px")
        return Observation(candidates[0][1], good_ids, candidates[0][0])


class AlignmentWindow:
    def __init__(self, options):
        self.options, self.samples = options, deque(maxlen=128)
        self.progress = "No matched board/VIO samples"

    def clear(self):
        self.samples.clear()
        self.progress = "No matched board/VIO samples"

    def add(self, stamp, board_from_vio, observation):
        if self.samples and stamp <= self.samples[-1][0]:
            return None
        self.samples.append((stamp, board_from_vio, observation))
        while self.samples and stamp-self.samples[0][0] > self.options.confirm_window:
            self.samples.popleft()
        self.progress = (f"{len(self.samples)}/{self.options.confirm_frames} matched frames, "
                         f"span {stamp-self.samples[0][0]:.2f}/{self.options.confirm_seconds:g}s")
        if len(self.samples)<self.options.confirm_frames or stamp-self.samples[0][0]<self.options.confirm_seconds:
            return None
        positions = np.array([s[1][:3,3] for s in self.samples])
        quats = np.array([matrix_quaternion(s[1][:3,:3]) for s in self.samples])
        rotation = quaternion_matrix(np.linalg.eigh(quats.T @ quats)[1][:,-1])
        center = np.median(positions,axis=0)
        spread = float(np.max(np.linalg.norm(positions-center,axis=1)))
        angle = max(rotation_angle(rotation,s[1][:3,:3]) for s in self.samples)
        self.progress += (f"; transform spread {spread:.4f}/{self.options.translation_spread_m:g}m, "
                          f"{angle:.2f}/{self.options.rotation_spread_deg:g}deg")
        if spread>self.options.translation_spread_m or angle>self.options.rotation_spread_deg:
            return None
        T = np.eye(4); T[:3,:3],T[:3,3]=rotation,center
        quality = dict(frames=len(self.samples),span_seconds=stamp-self.samples[0][0],
                       translation_spread_m=spread,rotation_spread_deg=angle,
                       rms_pixels=max(s[2].error for s in self.samples),tag_ids=list(observation.ids))
        return T, quality


def make_board_detectors(config):
    spec = BoardSpec(config.aprilgrid.target,config.aprilgrid.family)
    detectors = {d.serial: BoardDetector(spec,FisheyeCamera.load(replace(d,swap_eyes=False),
                    config.aprilgrid.calibration_size),config.aprilgrid) for d in config.devices}
    return spec, detectors


@dataclass(frozen=True)
class BoardResult:
    generation: int
    device_time: float
    observation: Observation | None
    error: str = ""


class BoardWorker:
    """One bounded worker per device; request full-resolution images only while needed."""
    def __init__(self, endpoint, detector, fps, diagnostics_path=None):
        self.endpoint,self.detector,self.fps=endpoint,detector,fps
        self.diagnostics_path = Path(diagnostics_path) if diagnostics_path else None
        self.last_diagnostic_write = {}
        self.diagnostic_write_error = ""
        self.results=Queue(maxsize=4)
        self.lock=threading.Lock()
        self.enabled,self.generation=True,0
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,name="board-detection",daemon=True)
        self.thread.start()

    def enable(self, value, generation):
        with self.lock:
            self.enabled,self.generation=value,generation

    def drain(self):
        output=[]
        while True:
            try: output.append(self.results.get_nowait())
            except Empty: return output

    def _save_diagnostic(self, stamp, generation, accepted):
        """Bounded numerical evidence for reproducing a rejected physical frame.

        No RGB image or recording is saved: two atomically replaced JSON files
        per camera, at most once per two seconds for each outcome.
        """
        if self.diagnostics_path is None:
            return
        outcome = "accepted" if accepted else "rejected"
        now = time.monotonic()
        if now-self.last_diagnostic_write.get(outcome, -math.inf) < 2:
            return
        self.last_diagnostic_write[outcome] = now
        camera = self.detector.camera
        data = dict(format="umi_board_diagnostic_v1", saved_unix_time=time.time(),
                    device_time=stamp, generation=generation, endpoint=self.endpoint,
                    camera=dict(K=camera.K.tolist(), D=camera.D.tolist(), calibration_size=list(camera.size)),
                    board=self.detector.spec.metadata, detection=self.detector.diagnostics)
        try:
            self.diagnostics_path.mkdir(parents=True, exist_ok=True)
            path = self.diagnostics_path / f"latest_{outcome}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            self.diagnostic_write_error = ""
        except (OSError, ValueError) as exc:
            if self.diagnostic_write_error != str(exc):
                print(f"Board diagnostic snapshot unavailable: {exc}", flush=True)
                self.diagnostic_write_error = str(exc)

    def _run(self):
        ctx=zmq.Context(); sock=None; last_stamp=-math.inf; previous_generation=-1
        try:
            while not self.stop.is_set():
                with self.lock: enabled,generation=self.enabled,self.generation
                if not enabled:
                    self.stop.wait(.1); continue
                begin=time.monotonic()
                if generation!=previous_generation:
                    last_stamp=-math.inf; previous_generation=generation
                result=None
                try:
                    if sock is None:
                        sock=ctx.socket(zmq.REQ); sock.setsockopt(zmq.LINGER,0)
                        sock.setsockopt(zmq.SNDTIMEO,100); sock.setsockopt(zmq.RCVTIMEO,500)
                        sock.setsockopt(zmq.MAXMSGSIZE,16*1024*1024); sock.connect(self.endpoint)
                    sock.send(b"FRAME")
                    parts=sock.recv_multipart()
                    header=json.loads(parts[0])
                    if len(parts)==2 and header.get("kind")=="board_image":
                        stamp=float(header["device_time"])
                        if math.isfinite(stamp) and stamp>last_stamp:
                            last_stamp=stamp
                            observation=self.detector.detect(parts[1])
                            details=self.detector.diagnostics
                            error="" if observation is not None else (
                                f"[{details.get('stage', 'UNKNOWN')}] {details.get('reason', 'No accepted board pose')}; "
                                f"visible={self.detector.visible_tags}")
                            self._save_diagnostic(stamp, generation, observation is not None)
                            result=BoardResult(generation,stamp,observation,error)
                except zmq.ZMQError:
                    if sock is not None: sock.close(); sock=None
                    result=BoardResult(generation,-math.inf,None,"Waiting for full-resolution board stream")
                except Exception as exc:
                    result=BoardResult(generation,-math.inf,None,str(exc))
                if result is not None:
                    try: self.results.put_nowait(result)
                    except Full:
                        try: self.results.get_nowait()
                        except Empty: pass
                        self.results.put_nowait(result)
                self.stop.wait(max(0,1/self.fps-(time.monotonic()-begin)))
        finally:
            if sock is not None: sock.close()
            ctx.term()

    def close(self):
        self.stop.set(); self.thread.join(timeout=2)
