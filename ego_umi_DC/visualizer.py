"""Stateful visualization, with bounded trajectories and replayable validity."""
from collections import Counter, deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
import rerun as rr

from .geometry import DisplayAnchor, RelativeAnchor, camera_in_world, quaternion_matrix
from .anchoring import PoseSample, sample_at
from .gripper_model import HAND_ROLES, camera_to_midpoint, load_gripper_model
from .timeline import ClockMapper, TIMELINE
from .upper_body import BodyPose, UpperBodyRenderer


def placeholder(text):
    image = np.full((256, 320, 3), 28, np.uint8)
    cv2.putText(image, text, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (165, 165, 165), 1)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("无法创建等待画面")
    return encoded.tobytes()


class Trajectory:
    """A bounded chunk ring with a time-limited tail and temporal expiration.

    Expiration is logged on the sample timeline, so seeking restores the tail
    that existed then. Full chunk samples stay bounded and allow a delayed pose
    to revise an expiration already emitted by the host timer.
    """
    def __init__(self, root, color, chunk_points, max_chunks, seconds=5.0):
        self.root, self.color = root, color
        self.chunk_points, self.max_chunks = chunk_points, max_chunks
        self.seconds = seconds
        self.index = 0
        self.points = []
        self._chunks = {}
        self._pending_expiry = set()
        self._expired_until = -math.inf

    def break_path(self):
        if self.points:
            self.index += 1
        self.points = []

    def discard(self):
        """Forget expiration work after an explicit recursive entity clear."""
        self.break_path()
        self._chunks.clear()
        self._pending_expiry.clear()

    def _emit_chunk(self, slot, stamp, emit):
        samples, _ = self._chunks[slot]
        points = [p for t, p in samples if t <= stamp < t+self.seconds]
        emit(stamp, f"{self.root}/chunk_{slot:04d}",
             rr.LineStrips3D([points], colors=[self.color], radii=.008)
             if points else rr.Clear(recursive=True))

    def expire(self, now, emit):
        """Also called without fresh poses, including for lost/stopped devices."""
        if now <= self._expired_until:
            return
        for slot in tuple(self._pending_expiry):
            samples, next_expiry = self._chunks[slot]
            while next_expiry < len(samples) and samples[next_expiry][0]+self.seconds <= now:
                self._emit_chunk(slot, samples[next_expiry][0]+self.seconds, emit)
                next_expiry += 1
            self._chunks[slot] = samples, next_expiry
            if next_expiry == len(samples):
                self._pending_expiry.discard(slot)
        self._expired_until = now

    def append(self, point, stamp, emit):
        self.expire(stamp, emit)
        slot = self.index % self.max_chunks
        if self.points and self._chunks[slot][0][-1][0]+self.seconds <= stamp:
            self.break_path()  # never bridge a gap longer than the visible tail
        carry = []
        if len(self.points) >= self.chunk_points:
            carry = [self._chunks[slot][0][-1]]
            self.points = [self.points[-1]]
            self.index += 1
        slot = self.index % self.max_chunks
        prior_deadlines = []
        if not self.points or carry:
            # A reused slot may already contain timer events newer than this
            # delayed sample; replace those snapshots as well as its geometry.
            prior_deadlines = [t+self.seconds for t, _ in self._chunks.get(slot, ([], 0))[0]]
            self._chunks[slot] = carry, 0
        point = tuple(float(x) for x in point)
        self.points.append(point)
        samples, _ = self._chunks[slot]
        samples.append((float(stamp), point))
        self._emit_chunk(slot, stamp, emit)
        # A timer can be ahead of a delayed sample. Recompute affected temporal
        # snapshots so an earlier clear cannot hide the newly received point.
        for deadline in sorted(set(prior_deadlines + [t+self.seconds for t, _ in samples])):
            if stamp < deadline <= self._expired_until:
                self._emit_chunk(slot, deadline, emit)
        next_expiry = sum(t+self.seconds <= self._expired_until for t, _ in samples)
        self._chunks[slot] = samples, next_expiry
        if next_expiry < len(samples):
            self._pending_expiry.add(slot)
        else:
            self._pending_expiry.discard(slot)


@dataclass
class DeviceState:
    device: object
    anchor: DisplayAnchor
    trajectory: Trajectory
    clock: ClockMapper = field(default_factory=ClockMapper)
    pending: deque = field(default_factory=lambda: deque(maxlen=128))
    last_pose_sample: float = -math.inf
    last_image_sample: float = -math.inf
    last_pose_received: float = -math.inf
    last_image_received: float = -math.inf
    last_pose_logged: float = -math.inf
    last_image_logged: float = -math.inf
    pose_floor: float = -math.inf
    image_floor: float = -math.inf
    pose_stale: bool = True
    image_stale: bool = True
    last_images: tuple | None = None
    last_position: object = None
    last_quaternion: object = None
    segment: int = 0
    note: str = "等待双目图像建立时间映射"
    history: deque = field(default_factory=lambda: deque(maxlen=256))
    relative: object = None
    started: bool = False
    pose_epoch: int | None = None
    midpoint_offset: object = None
    model_visible: bool = False
    input_ended: bool = False


class Visualizer:
    def __init__(self, config, recording, detection_worker=None):
        self.config, self.recording = config, recording
        self.states = {}
        self.metrics = Counter()
        self.skeleton = UpperBodyRenderer(config.skeleton)
        self.anchoring = config.aprilgrid.enabled
        self.generation = 0
        self.detections = deque(maxlen=4)
        self.last_detection = -math.inf
        self.last_detection_error = ""
        self.model = load_gripper_model() if any(d.role in HAND_ROLES for d in config.devices) else None
        midpoint_offsets = {d.serial: camera_to_midpoint(d) for d in config.devices if d.role in HAND_ROLES}
        self.worker = detection_worker
        if self.anchoring and self.worker is None:
            from .aprilgrid import DetectionWorker, make_detector
            detector = make_detector(config)
            if detector is not None:
                self.worker = DetectionWorker(detector)
        self.waiting_image = placeholder("WAITING FOR STREAM")
        for device in config.devices:
            root = f"world/devices/{device.serial}"
            self.states[device.serial] = DeviceState(
                device, DisplayAnchor((0, 0, 0) if self.anchoring else device.offset),
                Trajectory(f"{root}/trajectory", device.color,
                           config.settings.chunk_points, config.settings.trajectory_chunks,
                           config.settings.trajectory_seconds),
                pending=deque(maxlen=config.settings.queue_capacity),
                midpoint_offset=midpoint_offsets.get(device.serial),
            )
            for eye in ("left", "right"):
                self.emit(0, f"images/{device.serial}/{eye}",
                          rr.EncodedImage(contents=self.waiting_image, media_type="image/jpeg"),
                          rr.AnyValues(state="WAITING"))
        self.head = next((s for s in self.states.values() if s.device.role == "head"), None)
        self.hands = {s.device.role: s for s in self.states.values()
                      if s.device.role in {"left_hand", "right_hand"}}
        if self.anchoring:
            print("AprilGrid: hands wait for a marker in the corresponding half of the Head Left image; "
                  "initial hand orientation follows the head.", flush=True)
            if self.head is None:
                print("Head is not selected: images remain visible; hand trajectories stay hidden.", flush=True)

    def emit(self, stamp, path, *values):
        self.recording.set_time(TIMELINE, duration=max(0.0, float(stamp)))
        self.recording.log(path, *values, strict=True)

    def process(self, packet):
        state = self.states[packet.serial]
        if state.input_ended:
            return
        if packet.kind == "image":
            self._image(state, packet)
        elif packet.kind == "pose":
            if state.clock.offset is None:
                if len(state.pending) == state.pending.maxlen:
                    self.metrics["pending_pose_drops"] += 1
                state.pending.append(packet)
            else:
                self._pose(state, packet)

    def _image(self, state, packet):
        stamp, reset = state.clock.image(packet.device_time, packet.receive_time)
        if stamp is None:
            self.metrics["out_of_order_images"] += 1
            return
        if reset:
            self._reset(state, stamp, "设备时钟跳变，已重新设置展示起点", keep_visual=True)
        state.last_image_received = packet.receive_time
        state.last_image_sample = stamp
        if stamp <= state.image_floor:
            return
        images = packet.payload[::-1] if state.device.swap_eyes else packet.payload
        if (self.worker is not None and state is self.head
                and any(s.relative is None and not s.input_ended for s in self.hands.values())
                and stamp - self.last_detection >= 1/self.config.aprilgrid.detection_fps):
            self.worker.submit(stamp, self.generation, images[0])
            self.last_detection = stamp
        if stamp - state.last_image_logged >= 1/self.config.settings.image_fps - 1e-6:
            for eye, jpeg in zip(("left", "right"), images):
                self.emit(stamp, f"images/{packet.serial}/{eye}",
                          rr.EncodedImage(contents=jpeg, media_type="image/jpeg", opacity=1.0),
                          rr.AnyValues(state="VALID", device_time=float(packet.device_time),
                              sample_time=float(stamp), receive_time=float(packet.receive_time),
                              anchor_state=self.anchor_state(state)))
            state.last_images = images
            state.last_image_logged = stamp
            state.image_stale = False
            self.metrics["image_pairs_displayed"] += 1
        pending = list(state.pending)
        state.pending.clear()
        for pose in pending:
            self._pose(state, pose)

    def _pose(self, state, packet):
        stamp = state.clock.pose(packet.device_time, packet.receive_time)
        if stamp is None or stamp <= max(state.last_pose_sample, state.pose_floor):
            self.metrics["unmatched_or_old_poses"] += 1
            return
        if packet.receive_time - stamp > self.config.settings.stale_seconds:
            self.metrics["late_poses"] += 1
            return
        try:
            position, quaternion = camera_in_world(*packet.payload, state.device.pose_convention)
            if state.midpoint_offset is not None:
                # Track P rather than the published left optical center. Doing
                # this before anchoring also preserves P's motion during turns.
                position = position + quaternion_matrix(quaternion) @ state.midpoint_offset
        except ValueError:
            self.metrics["invalid_poses"] += 1
            return
        if packet.pose_epoch is not None:
            if (self.anchoring and state.pose_epoch is not None and packet.pose_epoch != state.pose_epoch):
                self._reset(state, stamp, "VIO tracking segment changed; waiting for AprilGrid", keep_visual=True)
            state.pose_epoch = packet.pose_epoch
        # Break on sample-time gaps even if a buffered burst bypassed the timeout tick.
        if stamp - state.last_pose_sample > self.config.settings.stale_seconds:
            state.trajectory.break_path()
            if self.anchoring and math.isfinite(state.last_pose_sample):
                if state is self.head:
                    self._invalidate_hands(stamp, "Head VIO gap; waiting for a new tag observation")
                elif state.relative is not None:
                    self._reset(state, stamp, "Hand VIO gap; waiting for a new tag observation", keep_visual=True)
        state.last_pose_sample, state.last_pose_received = stamp, packet.receive_time
        sample = PoseSample(stamp, position, quaternion, packet.device_time, packet.receive_time)
        state.history.append(sample)
        if self.anchoring and state is not self.head and state.relative is None:
            state.note = "Waiting for AprilGrid" if self.head is not None else "Waiting for Head camera"
            return
        self._show_pose(state, sample)

    def anchor_state(self, state):
        if not self.anchoring:
            return "DISPLAY_OFFSET"
        if state is self.head:
            return "HEAD_REFERENCE"
        return "LOCKED" if state.relative is not None else "WAITING_TAG"

    def _show_pose(self, state, sample, *, display_stamp=None):
        stamp = sample.stamp if display_stamp is None else display_stamp
        if stamp - state.last_pose_logged < 1/self.config.settings.pose_fps - 1e-6:
            return
        if state.relative is not None:
            shown_position, quaternion = state.relative.apply(sample.position, sample.quaternion)
        else:
            shown_position, quaternion = state.anchor.apply(sample.position), sample.quaternion
        state.last_position = shown_position
        state.last_quaternion = np.asarray(quaternion, float).copy()
        device_root = f"world/devices/{state.device.serial}"
        if not state.started:
            if state.midpoint_offset is None and state is not self.head:
                self.emit(stamp, f"{device_root}/start", rr.Points3D([shown_position], colors=[state.device.color],
                    radii=.055, labels=[f"{state.device.name} Start"], show_labels=True))
            elif state.midpoint_offset is not None:
                # A small world-fixed cross marks the start without leaving the
                # previous large start sphere inside the camera model.
                cross = [[shown_position-axis*.008, shown_position+axis*.008] for axis in np.eye(3)]
                self.emit(stamp, f"{device_root}/start", rr.LineStrips3D(cross, colors=[state.device.color], radii=.0015))
            state.started = True
        root = f"{device_root}/pose"
        self.emit(stamp, root, rr.Transform3D(translation=shown_position, rotation=rr.Quaternion(xyzw=quaternion)),
                  rr.AnyValues(device_time=float(sample.device_time), sample_time=float(sample.stamp),
                      receive_time=float(sample.receive_time), segment=state.segment,
                      source_convention=state.device.pose_convention, anchor_state=self.anchor_state(state),
                      reference_point="stereo_midpoint" if state.midpoint_offset is not None else "left_camera"))
        if state.midpoint_offset is not None:
            if not state.model_visible:
                self.model.log(self.emit, stamp, f"{root}/model", state.device.color)
                state.model_visible = True
            self._model_label(state, stamp, stale=False)
        else:
            self.emit(stamp, f"{root}/marker", rr.Points3D([[0, 0, 0]],
                      colors=[state.device.color], radii=0.04,
                      labels=[f"{state.device.name} {state.device.serial}"], show_labels=True))
        axis_length = min(self.config.settings.axis_length, .04) if state.midpoint_offset is not None else self.config.settings.axis_length
        self.emit(stamp, f"{root}/axes", rr.TransformAxes3D(axis_length=axis_length))
        state.trajectory.append(shown_position, stamp, self.emit)
        state.last_pose_logged = stamp
        state.pose_stale = False
        state.note = self.anchor_state(state)
        self.metrics["poses_displayed"] += 1
        self._refresh_skeleton(stamp)

    def _refresh_skeleton(self, stamp):
        shown = [s for s in self.states.values()
                 if s.last_position is not None and s.last_quaternion is not None]
        poses = {s.device.role: BodyPose(s.last_position, s.last_quaternion, s.pose_stale) for s in shown}
        stamp = max([stamp, *(s.last_pose_logged for s in shown)])
        self.skeleton.log(stamp, poses, self.emit)

    def _try_anchors(self, now):
        if self.worker is None:
            return
        self.detections.extend(self.worker.drain())
        pending = deque(maxlen=4)
        options = self.config.aprilgrid
        for frame in self.detections:
            if frame.generation != self.generation or now - frame.stamp > options.max_result_age:
                continue
            if frame.error:
                self.metrics["aprilgrid_errors"] += 1
                if frame.error != self.last_detection_error:
                    print(f"AprilGrid: {frame.error}", flush=True)
                    self.last_detection_error = frame.error
                continue
            if self.head is None or self.head.input_ended or self.head.anchor.origin is None:
                pending.append(frame)
                continue
            head = sample_at(self.head.history, frame.stamp, options.pose_tolerance)
            if head is None:
                pending.append(frame)
                continue
            current_head = self.head.history[-1]
            freshness = min(options.pose_tolerance, self.config.settings.stale_seconds)
            if abs(now - current_head.stamp) > freshness:
                pending.append(frame)
                continue
            waiting = False
            for observation in frame.observations:
                state = self.hands.get(observation.role)
                if state is None or state.input_ended or state.relative is not None or frame.stamp <= state.pose_floor:
                    continue
                hand = state.history[-1] if state.history else None
                if hand is None or abs(now - hand.stamp) > freshness:
                    waiting = True
                    continue
                start = self.head.anchor.apply(head.position) + quaternion_matrix(head.quaternion) @ observation.position
                state.relative = RelativeAnchor(start, current_head.quaternion, hand.position, hand.quaternion)
                # Use the latest accepted hand pose as the motion reference, but
                # make it visible only now. Never replay the detection-time cache,
                # including old samples that arrive after this lock.
                display_stamp = max(now, hand.stamp, current_head.stamp)
                state.pose_floor = max(state.pose_floor, display_stamp)
                state.history.clear()
                state.history.append(hand)
                self._show_pose(state, hand, display_stamp=display_stamp)
                self.metrics["hands_anchored"] += 1
                print(f"AprilGrid: {state.device.name} ({state.device.serial}) anchored at "
                      f"{np.round(start, 3).tolist()} m; initial orientation = head.", flush=True)
            if waiting:
                pending.append(frame)
        self.detections = pending

    def _invalidate_hands(self, now, reason, *, keep_visual=True):
        for hand in self.hands.values():
            self._reset(hand, now, reason, keep_visual=keep_visual)

    def _model_label(self, state, stamp, *, stale):
        # Zero radius adds a native 3D label without restoring the old ball.
        # Keep it above the camera, in the model's optical reference frame.
        color = [130, 130, 130] if stale else state.device.color
        suffix = " Stale" if stale else ""
        self.emit(stamp, f"world/devices/{state.device.serial}/pose/name",
                  rr.Points3D([[0, -.06, 0]], radii=0., colors=[color],
                              labels=[f"{state.device.name} {state.device.serial}{suffix}"], show_labels=True))

    def _stale_pose(self, state, now):
        state.pose_stale = True
        state.pose_floor = max(state.pose_floor, now)
        state.trajectory.break_path()
        root = f"world/devices/{state.device.serial}/pose"
        self.emit(now, f"{root}/axes", rr.Clear(recursive=True))
        if state.midpoint_offset is not None:
            if state.model_visible:
                self._model_label(state, now, stale=True)
        elif state.last_position is not None:
            self.emit(now, f"{root}/marker", rr.Points3D([[0, 0, 0]],
                      colors=[[130, 130, 130]], radii=0.04,
                      labels=[f"{state.device.name} {state.device.serial} Stale"], show_labels=True))
        self._refresh_skeleton(now)

    def _reset(self, state, now, reason, *, keep_visual=False):
        self._stale_pose(state, now)
        if self.anchoring:
            self.generation += 1
            self.detections.clear()
            self.last_detection = -math.inf
            if not keep_visual:
                self.emit(now, f"world/devices/{state.device.serial}", rr.Clear(recursive=True))
                state.trajectory.discard()
            if state is self.head:
                self._invalidate_hands(now, reason, keep_visual=keep_visual)
        elif not keep_visual and state.model_visible:
            self.emit(now, f"world/devices/{state.device.serial}/pose", rr.Clear(recursive=True))
        state.anchor.reset()
        state.relative = None
        state.started = False
        if not keep_visual:
            state.last_position = None
            state.model_visible = False
        state.history.clear()
        state.pending.clear()
        state.last_pose_sample = state.last_pose_logged = -math.inf
        state.last_image_logged = -math.inf
        state.segment += 1
        state.note = reason
        self._refresh_skeleton(now)

    def reset_origins(self, now, serial=None):
        if serial is not None and serial not in self.states:
            raise ValueError(f"未知设备 SN: {serial}")
        if self.anchoring and serial is None and self.head is not None:
            self._reset(self.head, now, "Manual reset; waiting for AprilGrid")
            return
        for key, state in self.states.items():
            if serial is None or key == serial:
                self._reset(state, now, "手动重新设置展示起点；下一有效位姿作为新起点")

    def tick(self, now):
        if self.anchoring:
            self._try_anchors(now)
        for state in self.states.values():
            state.trajectory.expire(now, self.emit)
            if not state.pose_stale and now - state.last_pose_sample > self.config.settings.stale_seconds:
                if self.anchoring and state is not self.head:
                    self._reset(state, now, "Hand VIO stale; waiting for AprilGrid", keep_visual=True)
                else:
                    self._stale_pose(state, now)
                    if self.anchoring:
                        self._invalidate_hands(now, "Head VIO stale; waiting for AprilGrid")
            if not state.image_stale and now - state.last_image_sample > self.config.settings.stale_seconds:
                state.image_stale = True
                state.image_floor = now
                for eye, jpeg in zip(("left", "right"), state.last_images):
                    self.emit(now, f"images/{state.device.serial}/{eye}",
                              rr.EncodedImage(contents=jpeg, media_type="image/jpeg", opacity=0.25),
                              rr.AnyValues(state="STALE", sample_time=float(state.last_image_logged)))

    def stop_device(self, now, serial):
        """A managed VIO has exited; retain its final display and reject its tail."""
        state = self.states[serial]
        if state.input_ended:
            return
        state.input_ended = True
        now = max(now, state.last_pose_logged)
        if self.anchoring:
            self._reset(state, now, "VIO exited; final pose retained", keep_visual=True)
        else:
            self._stale_pose(state, now)

    def finish(self, now):
        """Mark the final visible poses stale before the recording disconnects."""
        for state in self.states.values():
            if state.last_position is not None and not state.pose_stale:
                self._stale_pose(state, max(now, state.last_pose_logged))

    def close(self):
        if self.worker is not None:
            self.worker.close()
