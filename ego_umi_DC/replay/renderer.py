"""Build a complete temporal recording so seeking is handled by native Rerun."""
import cv2
import heapq
import numpy as np
import rerun as rr

from ..blueprint import build_blueprint
from ..gripper_model import HAND_ROLES, load_gripper_model
from ..recording.raw import read_pair
from ..timeline import TIMELINE
from ..visualizer import Trajectory
from ..upper_body import BodyPose, UpperBodyRenderer


def render_upper_body(data, emit, cancelled=None):
    """Merge device timelines, so scrubbing never reveals a future hand pose."""
    skeleton = UpperBodyRenderer(data.config.skeleton)
    if not data.config.skeleton.enabled or not any(t.device.role == "head" for t in data.devices):
        return

    def events(track):
        for stamp, pose in zip(track.times, track.poses):
            yield float(stamp), track.device.role, pose

    poses = {}
    for index, (stamp, role, pose) in enumerate(heapq.merge(*(events(t) for t in data.devices))):
        if index % 64 == 0:
            check_cancelled(cancelled)
        poses[role] = BodyPose(pose[:3], pose[3:])
        skeleton.log(stamp, poses, emit)
    end = max(data.end_time, *(float(t.times[-1])+1e-6 for t in data.devices))
    skeleton.log(end, {r: BodyPose(p.position, p.quaternion, True) for r, p in poses.items()}, emit)


def check_cancelled(cancelled):
    if cancelled is not None and cancelled.is_set():
        raise InterruptedError("Replay loading cancelled")


def render(data, stream, cancelled=None, progress=lambda message: None):
    model = load_gripper_model() if any(d.device.role in HAND_ROLES for d in data.devices) else None
    xyz = np.concatenate([d.poses[:, :3] for d in data.devices])
    center = (xyz.min(axis=0) + xyz.max(axis=0))/2
    distance = max(.35, float(np.linalg.norm(np.ptp(xyz, axis=0)))*.65)
    stream.send_blueprint(build_blueprint(data.config, replay=True, center=center.tolist(), distance=distance),
                          make_active=True, make_default=True)

    def emit(stamp, path, *values):
        stream.set_time(TIMELINE, duration=float(stamp))
        stream.log(path, *values, strict=True)

    def label(device, stamp, ended=False):
        hand = device.role in HAND_ROLES
        color = (130, 130, 130) if ended else device.color
        emit(stamp, f"world/devices/{device.serial}/pose/{'name' if hand else 'marker'}",
             rr.Points3D([[0, -.06, 0] if hand else [0, 0, 0]],
                         radii=0. if hand else .04, colors=[color], show_labels=True,
                         labels=[f"{device.name} {device.serial}" + (" End" if ended else "")]))

    if data.environment_board is not None:
        b = data.environment_board
        T = np.asarray(b["world_from_board"], dtype=float)
        w = float(b["tagSize"]) * (int(b["tagCols"]) + (int(b["tagCols"])-1)*float(b["tagSpacing"])) / 2
        h = float(b["tagSize"]) * (int(b["tagRows"]) + (int(b["tagRows"])-1)*float(b["tagSpacing"])) / 2
        if (T.shape != (4,4) or not np.isfinite(T).all() or not np.isfinite([w,h]).all()
                or min(w,h)<=0 or not np.allclose(T[3],[0,0,0,1])
                or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5)
                or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-5)):
            raise ValueError("Invalid saved environment-board transform or dimensions")
        emit(0, "world/reference_board", rr.Transform3D(translation=T[:3,3],mat3x3=T[:3,:3]),
             rr.LineStrips3D([[[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0],[-w,-h,0]]],
                            colors=[[170,170,170]],radii=.0015))

    for track in data.devices:
        check_cancelled(cancelled)
        device = track.device
        root = f"world/devices/{device.serial}"
        progress(f"Loading {device.name} | {device.serial}: {len(track.times)} frames...")
        first = float(track.times[0])
        if device.role in HAND_ROLES:
            model.log(emit, first, f"{root}/pose/model", device.color)
            point = track.poses[0, :3]
            emit(first, f"{root}/start", rr.LineStrips3D(
                [[point-axis*.008, point+axis*.008] for axis in np.eye(3)], colors=[device.color], radii=.0015))
        label(device, first)
        length = min(data.config.settings.axis_length, .04) if device.role in HAND_ROLES else data.config.settings.axis_length
        emit(first, f"{root}/pose/axes", rr.TransformAxes3D(axis_length=length))
        # More slots than frames: offline history is never overwritten by the live ring.
        trajectory = Trajectory(f"{root}/trajectory", device.color, data.config.settings.chunk_points,
                                max_chunks=len(track.times)+1, seconds=data.config.settings.trajectory_seconds)
        for index, (stamp, pose) in enumerate(zip(track.times, track.poses)):
            if index % 64 == 0:
                check_cancelled(cancelled)
            emit(stamp, f"{root}/pose", rr.Transform3D(
                translation=pose[:3], rotation=rr.Quaternion(xyzw=pose[3:])))
            trajectory.append(pose[:3], float(stamp), emit)
        # Shorter device streams must also age out while the other devices play.
        trajectory.expire(data.end_time, emit)

        if data.source == "lerobot":
            for eye, (path, offset, shape) in zip(("left", "right"), track.videos):
                check_cancelled(cancelled)
                asset = rr.AssetVideo(path=path)
                video_ns = np.asarray(asset.read_frame_timestamps_nanos(), dtype=np.int64)
                expected = offset + np.arange(len(track.times))/data.fps
                indices = np.searchsorted(video_ns, np.rint(expected*1e9).astype(np.int64))
                # Match to the closest PTS; timestamps in Parquet are float32.
                indices = np.minimum(indices, max(0, len(video_ns)-1))
                before = np.maximum(indices-1, 0)
                if not len(video_ns):
                    raise ValueError(f"No video frames: {path}")
                use_before = np.abs(video_ns[before]/1e9-expected) < np.abs(video_ns[indices]/1e9-expected)
                indices = np.where(use_before, before, indices)
                if (len(np.unique(indices)) != len(indices)
                        or np.max(np.abs(video_ns[indices]/1e9-expected)) > 1e-4):
                    raise ValueError(f"Video PTS/frame count does not match the episode: {path}")
                cap = cv2.VideoCapture(str(path))
                try:
                    ok, frame = cap.read()
                    if not ok or tuple(frame.shape) != shape:
                        raise ValueError(f"Cannot decode video / wrong dimensions: {path}")
                finally:
                    cap.release()
                entity = f"images/{device.serial}/{eye}"
                stream.log(entity, asset, static=True, strict=True)
                stream.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=track.times)],
                                    columns=rr.VideoFrameReference.columns_nanos(video_ns[indices]))
        else:
            for index, (stamp, row) in enumerate(zip(track.times, track.raw_rows)):
                check_cancelled(cancelled)
                pair = read_pair(track.raw_dir, row)
                if device.swap_eyes:
                    pair = pair[::-1]
                for eye, rgb in zip(("left", "right"), pair):
                    emit(stamp, f"images/{device.serial}/{eye}", rr.Image(rgb, color_model="RGB"))
                if index % 32 == 0:
                    progress(f"Loading original RGB: {device.name} {index+1}/{len(track.times)}")
        # End state is temporal, not based on wall clock; scrubbing backwards restores color.
        end = max(data.end_time, float(track.times[-1])+1e-6)
        label(device, end, ended=True)
        emit(end, f"{root}/pose/axes", rr.Clear(recursive=True))
    render_upper_body(data, emit, cancelled)
    check_cancelled(cancelled)
