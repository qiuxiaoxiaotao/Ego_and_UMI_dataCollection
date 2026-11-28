"""Strict fixed-rate synchronization. Never concatenate across a missing interval."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from ..geometry import (camera_in_world, quaternion_matrix, quaternion_product,
                        quaternion_interpolate, normalize_quaternion)
from .raw import read_jsonl


def inverse_q(q):
    return normalize_quaternion(q) * [-1, -1, -1, 1]


def relative_action(a, b):
    q = quaternion_product(inverse_q(a[3:]), b[3:])
    if q[3] < 0:
        q = -q
    length = np.linalg.norm(q[:3])
    rotvec = q[:3] * (2*np.arctan2(length, q[3])/length if length > 1e-12 else 2.)
    return np.r_[quaternion_matrix(a[3:]).T @ (b[:3]-a[:3]), rotvec]


def interpolate_pose(times, poses, query, max_gap_ns):
    i = int(np.searchsorted(times, query))
    # Device timestamps arrive as float seconds. Treat <= 1 us rounding as an
    # exact sample match, including at boundaries; never bridge a real gap.
    for j in (i, i-1):
        if 0 <= j < len(times) and abs(int(times[j])-int(query)) <= 1000:
            return poses[j].copy()
    if i == 0 or i == len(times) or times[i]-times[i-1] > max_gap_ns:
        raise ValueError("位姿插值缺少有效边界或间隔过大")
    fraction = (query-times[i-1]) / (times[i]-times[i-1])
    return np.r_[poses[i-1, :3]*(1-fraction)+poses[i, :3]*fraction,
                 quaternion_interpolate(poses[i-1, 3:], poses[i, 3:], fraction)]


@dataclass
class Synchronized:
    manifest: dict
    roles: list
    rows: dict
    indices: dict
    times: np.ndarray
    states: np.ndarray
    actions: np.ndarray | None
    report: dict


def synchronize(session):
    session = Path(session)
    manifest = json.loads((session / "recording.json").read_text())
    if manifest.get("raw_format") != "umi_rgb_v1":
        raise ValueError("不支持的原始数据格式")
    cfg = manifest["config"]
    roles = [r for r in ("head", "left_hand", "right_hand") if r in manifest["devices"]]
    if not roles:
        raise ValueError("没有采集设备")
    rows, image_times, pose_times, poses, offsets, audit = {}, {}, {}, {}, {}, {}
    start, end = int(manifest["start_monotonic_ns"]), int(manifest["stop_monotonic_ns"])
    if end <= start:
        raise ValueError("采集起止时间无效")
    requested_end = end
    for role in roles:
        rows[role] = read_jsonl(session / "raw" / role / "images.jsonl")
        pp = read_jsonl(session / "raw" / role / "poses.jsonl")
        rr = rows[role]
        if len(rr) < 2 or len(pp) < 2:
            raise ValueError(f"{role}: 图像或位姿不足")
        for name, data in (("images", rr), ("poses", pp)):
            ts = np.array([p["device_time"] for p in data], dtype=np.float64)
            seq = [p["seq"] for p in data]
            if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0) or any(b <= a for a, b in zip(seq, seq[1:])):
                raise ValueError(f"{role}: {name} 时间戳或帧号非严格递增")
        if any(b["seq"] != a["seq"]+1 for a, b in zip(rr, rr[1:])):
            raise ValueError(f"{role}: 原始图像帧号有缺口")
        sizes = {(r["height"], r["width"], r["color"]) for r in rr}
        if len(sizes) != 1 or next(iter(sizes))[2] != "RGB8":
            raise ValueError(f"{role}: 图像大小或颜色格式不一致")
        # Lower-envelope offset removes variable USB/scheduling delay, not the
        # unknown constant latency. No hardware synchronization is claimed.
        device_ns = np.array([round(r["device_time"]*1e9) for r in rr], dtype=np.int64)
        host_ns = np.array([r["host_ns"] for r in rr], dtype=np.int64)
        if np.any(np.diff(host_ns) <= 0):
            raise ValueError(f"{role}: 主机单调时间戳回退")
        offset = int(np.min(host_ns-device_ns))
        offsets[role] = offset
        image_times[role] = device_ns+offset
        audit[role] = {"source_frames": len(rr), "clock_offset_ns": offset,
                       "arrival_jitter_ms": float(np.ptp(host_ns-device_ns)/1e6),
                       "actual_fps": (len(rr)-1)*1e9/float(device_ns[-1]-device_ns[0])}
        device = manifest["devices"][role]
        epoch = device.get("pose_epoch")
        if epoch is None:
            epoch = next((p["epoch"] for p in pp if p["valid"]), None)
        valid = []
        for p in pp:
            t = round(p["device_time"]*1e9)+offset
            if not p["valid"] or p["epoch"] != epoch:
                if t >= start:
                    end = min(end, t-1)
                    audit[role]["invalid_at_ns"] = t
                    break
                continue
            valid.append(p)
        if len(valid) < 2:
            raise ValueError(f"{role}: 同一跟踪阶段的有效位姿不足")
        pose_times[role] = np.array([round(p["device_time"]*1e9)+offset for p in valid], dtype=np.int64)
        transform = device["world_from_vio"]
        rq = np.array(transform["quaternion_xyzw"])
        rt = np.array(transform["translation_m"])
        midpoint = np.array(device["reference_offset_m"])
        converted = []
        for p in valid:
            pos, q = camera_in_world(p["pose"][:3], p["pose"][3:], p["convention"])
            pos = pos + quaternion_matrix(q) @ midpoint
            converted.append(np.r_[quaternion_matrix(rq) @ pos + rt, quaternion_product(rq, q)])
        poses[role] = np.array(converted)
        start = max(start, int(image_times[role][0]), int(pose_times[role][0]))
        end = min(end, int(image_times[role][-1]), int(pose_times[role][-1]))
    if end <= start:
        raise ValueError("各设备没有共同的有效采集区间")
    fps = cfg["target_fps"]
    origin = manifest["start_monotonic_ns"]
    k0 = max(0, int(np.ceil((start-origin-1000)*fps/1e9)))
    k1 = int(np.floor((end-origin+1000)*fps/1e9))
    grid = origin + np.rint(np.arange(k0, k1+1)*1e9/fps).astype(np.int64)
    indices = {r: [] for r in roles}
    previous = {r: -1 for r in roles}
    selected, state_rows = [], []
    rejected = []
    for query in grid:
        candidate, ps = {}, []
        try:
            for role in roles:
                ts = image_times[role]
                i = int(np.searchsorted(ts, query))
                choices = [j for j in (i-1, i) if 0 <= j < len(ts) and j > previous[role]]
                if not choices:
                    raise ValueError(f"{role}: 无新图像，不重复旧帧")
                j = min(choices, key=lambda j: abs(int(ts[j])-int(query)))
                if abs(int(ts[j])-int(query)) > cfg["image_tolerance_ms"]*1e6:
                    raise ValueError(f"{role}: 图像超出匹配容差")
                candidate[role] = j
                ps.append(interpolate_pose(pose_times[role], poses[role], query, cfg["max_pose_gap_ms"]*1e6))
            camera_times = [int(image_times[r][candidate[r]]) for r in roles]
            if max(camera_times)-min(camera_times) > cfg["max_camera_skew_ms"]*1e6:
                raise ValueError("相机间图像时间差超出阈值")
            if state_rows:
                for role, old, new in zip(roles, state_rows[-1], ps):
                    delta = relative_action(old, new)
                    if np.linalg.norm(delta[:3]) > cfg["max_translation_step_m"] or np.linalg.norm(delta[3:]) > cfg["max_rotation_step_rad"]:
                        raise ValueError(f"{role}: 位姿发生异常跳变")
        except ValueError as exc:
            rejected.append({"time_ns": int(query), "reason": str(exc)})
            if selected:
                break  # Keep a contiguous prefix. Never compress a gap in time.
            continue
        selected.append(query)
        state_rows.append(ps)
        for role in roles:
            indices[role].append(candidate[role])
            previous[role] = candidate[role]
    hand_roles = [r for r in roles if r != "head"]
    derive = cfg["derive_actions"] and bool(hand_roles)
    if len(selected)-int(derive) < cfg["min_frames"]:
        raise ValueError(f"有效连续帧不足 {cfg['min_frames']}；同步问题: {rejected[:3]}")
    state = np.array(state_rows)
    # One fixed episode reference, shared by all devices. Without a head,
    # independent per-role origins are explicitly declared in the manifest.
    independent = manifest["coordinate_mode"] == "independent_role_origins"
    reference = state[0, roles.index("head") if "head" in roles else 0].copy()
    episode_origins = {}
    for ri, role in enumerate(roles):
        base = state[0, ri].copy() if independent else reference
        episode_origins[role] = base.tolist()
        inv = inverse_q(base[3:])
        for k in range(len(state)):
            state[k, ri, :3] = quaternion_matrix(inv) @ (state[k, ri, :3]-base[:3])
            state[k, ri, 3:] = quaternion_product(inv, state[k, ri, 3:])
            if k and state[k-1, ri, 3:] @ state[k, ri, 3:] < 0:
                state[k, ri, 3:] *= -1
    actions = None
    if derive:
        actions = np.array([np.concatenate([relative_action(state[k, roles.index(r)], state[k+1, roles.index(r)])
                                           for r in hand_roles]) for k in range(len(state)-1)], dtype=np.float32)
    n = len(selected)-int(derive)
    report = {"roles": roles, "samples": n, "synchronized_frames": len(selected), "fps": fps,
              "action_roles": hand_roles if derive else [], "devices": audit,
              "clock_method": "per-device lower-envelope host acquisition offset; NOT hardware synchronized",
              "coordinate_mode": manifest["coordinate_mode"], "episode_origins": episode_origins,
              "first_sample_monotonic_ns": int(selected[0]), "last_sample_monotonic_ns": int(selected[n-1]),
              "trimmed_start_seconds": (int(selected[0])-origin)/1e9,
              "trimmed_end_seconds": (requested_end-int(selected[-1]))/1e9, "sync_rejections": rejected}
    return Synchronized(manifest, roles, rows, {r: indices[r][:n] for r in roles},
                        np.array(selected[:n]), state[:n].reshape(n, -1).astype(np.float32), actions, report)
