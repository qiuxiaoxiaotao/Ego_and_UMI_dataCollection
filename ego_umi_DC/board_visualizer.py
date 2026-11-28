"""Independent device alignment against one fixed environment board."""
from collections import deque
from dataclasses import replace
from pathlib import Path
import math

import numpy as np
import rerun as rr

from .anchoring import PoseSample, sample_at
from .environment_board import (AlignmentWindow, BoardWorker, board_endpoint, inverse,
                                make_board_detectors, pose_matrix, upright_world)
from .geometry import RigidAnchor, camera_in_world, quaternion_matrix
from .visualizer import Visualizer


class BoardVisualizer(Visualizer):
    def __init__(self, config, recording, workers=None):
        # Reuse the native six-image/model/trajectory presentation, not the old
        # head-image left/right classification or head-dependent invalidation.
        super().__init__(replace(config,aprilgrid=replace(config.aprilgrid,enabled=False)),recording)
        self.config,self.anchoring,self.board_mode=config,True,True
        self.spec,detectors=make_board_detectors(config)
        self.diagnostics_path=Path(__file__).resolve().parent / "diagnostics" / "aprilgrid"
        self.workers=workers if workers is not None else {
            d.serial:BoardWorker(board_endpoint(d),detectors[d.serial],config.aprilgrid.detection_fps,
                                 diagnostics_path=self.diagnostics_path / d.serial)
            for d in config.devices}
        self.windows={sn:AlignmentWindow(config.aprilgrid) for sn in self.states}
        self.pending_boards={sn:deque(maxlen=8) for sn in self.states}
        self.generations={sn:0 for sn in self.states}
        self.world_from_board=None
        self.errors={}
        self.error_times={}
        for state in self.states.values():
            state.alignment_quality=None
            state.note="WAITING_BOARD"
        print("Environment board: each selected camera must observe the same fixed 6x6 board. "
              "Models remain hidden until stable alignment; no initialization history is drawn.",flush=True)

    def anchor_state(self,state):
        if state.input_ended: return "ENDED"
        if state.relative is not None: return "TRACKING_LOST" if state.pose_stale else "LOCKED"
        return "CONFIRMING_BOARD" if self.windows[state.device.serial].samples else "WAITING_BOARD"

    def _report_wait(self,state,now,message):
        sn=state.device.serial
        if self.errors.get(sn)!=message and now-self.error_times.get(sn,-math.inf)>=2:
            print(f"Board {state.device.name}: {message}",flush=True)
            self.errors[sn]=message
            self.error_times[sn]=now

    def _pose(self,state,packet):
        stamp=state.clock.pose(packet.device_time,packet.receive_time)
        if stamp is None or stamp<=max(state.last_pose_sample,state.pose_floor):
            self.metrics["unmatched_or_old_poses"]+=1; return
        if packet.receive_time-stamp>self.config.settings.stale_seconds:
            self.metrics["late_poses"]+=1; return
        if packet.pose_epoch is None:
            state.note="VIO needs world epochs; rebuild cyperstereo_online"
            self.metrics["missing_world_epoch"]+=1; return
        try:
            position,quaternion=camera_in_world(*packet.payload,state.device.pose_convention)
        except ValueError:
            self.metrics["invalid_poses"]+=1; return
        if state.pose_epoch is not None and packet.pose_epoch!=state.pose_epoch:
            self._reset(state,stamp,"VIO map replaced; observe the fixed board again",keep_visual=True)
        state.pose_epoch=packet.pose_epoch
        if stamp-state.last_pose_sample>self.config.settings.stale_seconds:
            state.trajectory.break_path()
            if math.isfinite(state.last_pose_sample):
                # Do not interpolate calibration samples through a tracking gap.
                state.history.clear(); self.windows[state.device.serial].clear()
        state.last_pose_sample,state.last_pose_received=stamp,packet.receive_time
        sample=PoseSample(stamp,position,quaternion,packet.device_time,packet.receive_time)
        state.history.append(sample)  # optical camera frame, not the midpoint
        if state.relative is not None:
            self._show_pose(state,sample)

    def _show_pose(self,state,sample,*,display_stamp=None):
        if state.relative is None:
            return
        if state.midpoint_offset is not None:
            sample=replace(sample,position=sample.position+quaternion_matrix(sample.quaternion)@state.midpoint_offset)
        state.pose_stale=False
        super()._show_pose(state,sample,display_stamp=display_stamp)

    def _draw_board(self,stamp):
        T=self.world_from_board
        w,h=self.spec.size/2
        corners=np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0],[-w,-h,0]])
        self.emit(stamp,"world/reference_board",rr.Transform3D(translation=T[:3,3],mat3x3=T[:3,:3]),
                  rr.LineStrips3D([corners],colors=[[170,170,170]],radii=.0015))

    def tick(self,now):
        options=self.config.aprilgrid
        for sn,state in self.states.items():
            state.trajectory.expire(now,self.emit)
            pending=self.pending_boards[sn]
            pending.extend(self.workers[sn].drain())
            if state.input_ended or state.relative is not None:
                pending.clear()
            else:
                retry=deque(maxlen=8)
                for result in pending:
                    if result.generation!=self.generations[sn]: continue
                    if result.error:
                        self.metrics["board_pose_rejections"]+=1
                        self._report_wait(state,now,result.error)
                        continue
                    if state.clock.offset is None:
                        self._report_wait(state,now,"[WAIT_VIO_CLOCK] Board pose accepted; waiting for image timestamp mapping")
                        retry.append(result); continue
                    stamp=result.device_time+state.clock.offset
                    if now-stamp>options.max_result_age:
                        self._report_wait(state,now,f"[IMAGE_AGE] Board pose accepted but image is {now-stamp:.2f}s old (limit {options.max_result_age:g}s)")
                        continue
                    if stamp<=state.pose_floor: continue
                    if result.observation is None: continue
                    # Wait for the matching processed frame (or a bracket), never
                    # substitute an earlier pose while VIO is still processing it.
                    if not state.history or stamp > state.history[-1].stamp + 1e-5:
                        lag="no valid VIO pose" if not state.history else f"VIO is {stamp-state.history[-1].stamp:.3f}s behind this image"
                        self._report_wait(state,now,f"[WAIT_VIO_POSE] Board pose accepted; {lag}")
                        retry.append(result); continue
                    sample=sample_at(state.history,stamp,options.pose_tolerance,allow_nearest=False)
                    if sample is None:
                        self._report_wait(state,now,"[POSE_PAIRING] Board pose accepted; no same-frame or bracketed VIO pose")
                        retry.append(result); continue
                    if now-state.history[-1].stamp>options.max_result_age:
                        self._report_wait(state,now,"[STALE_VIO] Board pose accepted; latest VIO pose is too old")
                        retry.append(result); continue
                    candidate=result.observation.board_from_camera @ inverse(pose_matrix(sample))
                    aligned=self.windows[sn].add(stamp,candidate,result.observation)
                    if aligned is None:
                        self._report_wait(state,now,"[CONFIRMING] "+self.windows[sn].progress)
                        continue
                    board_from_vio,quality=aligned
                    if self.world_from_board is None:
                        self.world_from_board=upright_world(board_from_vio)
                        self._draw_board(now)
                    state.relative=RigidAnchor(self.world_from_board @ board_from_vio)
                    state.alignment_quality=dict(quality,locked_session_time=now,world_epoch=state.pose_epoch)
                    latest=state.history[-1]
                    display_stamp=max(now,latest.stamp)
                    state.pose_floor=max(state.pose_floor,display_stamp)
                    self.workers[sn].enable(False,self.generations[sn])
                    self._show_pose(state,latest,display_stamp=display_stamp)
                    self.metrics["devices_aligned"]+=1
                    print(f"Board LOCKED: {state.device.name} {sn}; "
                          f"IDs={quality['tag_ids']}, RMS={quality['rms_pixels']:.2f}px, "
                          f"spread={quality['translation_spread_m']:.4f}m/{quality['rotation_spread_deg']:.2f}deg; "
                          f"world_epoch={state.pose_epoch}",flush=True)
                    retry.clear(); break
                pending.clear(); pending.extend(retry)
            if not state.pose_stale and now-state.last_pose_sample>self.config.settings.stale_seconds:
                self._stale_pose(state,now)
            if not state.image_stale and now-state.last_image_sample>self.config.settings.stale_seconds:
                state.image_stale=True; state.image_floor=now
                for eye,jpeg in zip(("left","right"),state.last_images):
                    self.emit(now,f"images/{sn}/{eye}",rr.EncodedImage(contents=jpeg,media_type="image/jpeg",opacity=.25),
                              rr.AnyValues(state="STALE"))
            state.note=self.anchor_state(state)

    def _reset(self,state,now,reason,*,keep_visual=False):
        # A map replacement invalidates alignment, not the last known display.
        # Keep it gray until this device re-locks; never invalidate other devices.
        sn=state.device.serial
        if keep_visual and state.last_position is not None:
            self._stale_pose(state,now)
        else:
            self.emit(now,f"world/devices/{sn}/pose",rr.Clear(recursive=True))
            state.model_visible=False; state.last_position=None
        # The original start marker and completed path remain in place.
        state.relative=None; state.pose_stale=True; state.alignment_quality=None
        state.history.clear(); state.pending.clear(); state.trajectory.break_path()
        state.pose_floor=max(state.pose_floor,now)
        state.last_pose_sample=state.last_pose_logged=-math.inf
        state.segment+=1; state.note=reason
        self.generations[sn]+=1
        self.windows[sn].clear(); self.pending_boards[sn].clear()
        self.workers[sn].enable(True,self.generations[sn])
        self._refresh_skeleton(now)
        print(f"Board WAITING: {state.device.name} {sn}: {reason}",flush=True)

    def reset_origins(self,now,serial=None):
        if serial is not None and serial not in self.states: raise ValueError(f"Unknown camera: {serial}")
        for sn,state in self.states.items():
            if (serial is None or serial==sn) and not state.input_ended:
                self._reset(state,now,"Manual re-alignment requested",keep_visual=True)

    def stop_device(self,now,serial):
        state=self.states[serial]
        if state.input_ended: return
        state.input_ended=True
        self.workers[serial].enable(False,self.generations[serial])
        if state.last_position is not None:
            self._stale_pose(state,max(now,state.last_pose_logged))

    def close(self):
        for worker in self.workers.values(): worker.close()

    def board_metadata(self):
        return dict(self.spec.metadata,world_from_board=None if self.world_from_board is None
                    else self.world_from_board.tolist())
