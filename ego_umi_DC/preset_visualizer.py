"""Fixed starting poses; hold through temporary loss, freeze on map replacement."""
from dataclasses import asdict, replace
import rerun as rr
from .anchoring import PoseSample
from .geometry import RelativeAnchor, camera_in_world, quaternion_matrix
from .visualizer import Visualizer


class PresetVisualizer(Visualizer):
    def __init__(self, config, recording):
        super().__init__(replace(config, aprilgrid=replace(config.aprilgrid, enabled=False)), recording)
        self.config = config
        self.preset_mode = True
        self.frozen = set()
        self.waiting = set()
        self.loss_counts = {}
        for state in self.states.values():
            state.note = "WAITING_FIRST_POSE"
        print("Preset starts: one initial placement per role; no AprilGrid. "
              "Temporary loss can resume; a rebuilt map freezes that device until the next run.", flush=True)

    def anchor_state(self, state):
        if state.device.serial in self.frozen:
            return "FROZEN_MAP_RESET"
        if state.input_ended:
            return "ENDED"
        if state.device.serial in self.waiting:
            return "WAITING_TRACKING"
        return "PRESET_LOCKED" if state.relative is not None else "WAITING_FIRST_POSE"

    def process(self, packet):
        state = self.states[packet.serial]
        if packet.kind == "pose" and state.relative is None and state.clock.offset is None:
            state.pending.clear()  # retain only the newest pre-clock pose
        super().process(packet)

    def process_batch(self, packets):
        latest = {p.serial: i for i, p in enumerate(packets)
                  if p.kind == "pose" and self.states[p.serial].relative is None}
        for i, packet in enumerate(packets):
            if packet.kind == "pose" and packet.serial in latest and i != latest[packet.serial]:
                continue
            self.process(packet)

    def freeze(self, state, now, reason):
        sn = state.device.serial
        if sn in self.frozen:
            return
        self.frozen.add(sn)
        self.waiting.discard(sn)
        self._stale_pose(state, max(now, state.last_pose_logged))
        if state.model_visible and state.midpoint_offset is not None:
            self.model.log(self.emit, max(now, state.last_pose_logged),
                           f"world/devices/{sn}/pose/model", (130, 130, 130))
        state.note = "FROZEN_MAP_RESET"
        state.pending.clear()
        self.metrics["devices_frozen"] += 1
        print(f"Preset FROZEN: {state.device.name} {sn}: {reason}; restart to resume", flush=True)

    def _wait_for_tracking(self, state):
        """No pose extrapolation, gray color, or change to the initial transform."""
        sn = state.device.serial
        if state.relative is None or sn in self.frozen or sn in self.waiting:
            return
        self.waiting.add(sn)
        state.trajectory.break_path()
        state.history.clear()
        state.note = "WAITING_TRACKING"
        self.metrics["temporary_tracking_gaps"] += 1

    def _pose(self, state, packet):
        sn = state.device.serial
        if sn in self.frozen:
            return
        stamp = state.clock.pose(packet.device_time, packet.receive_time)
        if stamp is None or stamp <= max(state.last_pose_sample, state.pose_floor):
            self.metrics["unmatched_or_old_poses"] += 1
            return
        if packet.pose_valid is None or packet.loss_count is None or packet.pose_epoch is None:
            state.note = "VIO needs preset status support; rebuild cyperstereo_online"
            self.metrics["missing_tracking_status"] += 1
            return
        # Only a changed map lifetime invalidates the fixed placement. Temporary
        # losses (including a missed invalid packet) just split the trajectory.
        if state.relative is not None:
            if packet.pose_epoch != state.pose_epoch:
                self.freeze(state, packet.receive_time, "VIO map was rebuilt/replaced")
                return
            if (not packet.pose_valid or packet.loss_count != self.loss_counts.get(sn) or
                  stamp-state.last_pose_sample > self.config.settings.stale_seconds or
                  packet.receive_time-state.last_pose_received > self.config.settings.stale_seconds):
                self._wait_for_tracking(state)
        self.loss_counts[sn] = packet.loss_count
        if packet.pose_valid is False:
            return  # initialization before the first display is not a loss
        if packet.receive_time-stamp > self.config.settings.stale_seconds:
            self.metrics["late_poses"] += 1
            return
        try:
            position, q = camera_in_world(*packet.payload, state.device.pose_convention)
        except ValueError:
            self._wait_for_tracking(state)
            self.metrics["invalid_poses"] += 1
            return
        if state.midpoint_offset is not None:
            position = position + quaternion_matrix(q) @ state.midpoint_offset
        if state.relative is None:
            initial = getattr(self.config.preset, state.device.role)
            state.relative = RelativeAnchor(initial.position_m, initial.quaternion_xyzw, position, q)
            print(f"Preset LOCKED: {state.device.name} {sn}; position={initial.position_m}", flush=True)
        self.waiting.discard(sn)
        state.pose_epoch = packet.pose_epoch
        state.last_pose_sample, state.last_pose_received = stamp, packet.receive_time
        sample = PoseSample(stamp, position, q, packet.device_time, packet.receive_time)
        state.history.append(sample)
        self._show_pose(state, sample)

    def tick(self, now):
        for state in self.states.values():
            state.trajectory.expire(now, self.emit)
            if (state.relative is not None and state.device.serial not in self.frozen and
                    now-state.last_pose_received > self.config.settings.stale_seconds):
                self._wait_for_tracking(state)
            # Image opacity still indicates stale RGB. Pose color changes only
            # on an actual map reset (or when the process/session ends).
            if not state.image_stale and now-state.last_image_sample > self.config.settings.stale_seconds:
                state.image_stale = True
                state.image_floor = now
                for eye, jpeg in zip(("left", "right"), state.last_images):
                    self.emit(now, f"images/{state.device.serial}/{eye}",
                              rr.EncodedImage(contents=jpeg, media_type="image/jpeg", opacity=.25),
                              rr.AnyValues(state="STALE", sample_time=float(state.last_image_logged)))

    def _reset(self, state, now, reason, *, keep_visual=False):
        # A device clock reset alone is not evidence of a rebuilt VIO map.
        self._wait_for_tracking(state)
        state.pending.clear()
        state.history.clear()

    def reset_origins(self, now, serial=None):
        print("Preset mode: initial transforms and frozen devices cannot be reset in this run. Restart to begin again.", flush=True)

    def stop_device(self, now, serial):
        state = self.states[serial]
        self.freeze(state, now, "VIO process exited")
        state.input_ended = True

    def preset_metadata(self):
        return dict(poses=asdict(self.config.preset), world_axes="X right, Y forward, Z up",
                    origin="initial Head reference point", map_rebuild="freeze_until_restart",
                    temporary_tracking_loss="hold_color_and_resume")
