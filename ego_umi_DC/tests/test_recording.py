"""Offline fixtures only: no camera, no Viewer, no synthetic live demonstration."""
from dataclasses import asdict, replace
import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ego_umi_DC.geometry import quaternion_matrix, quaternion_product
from ego_umi_DC.recording.config import RecordingConfig, load_recording_config
from ego_umi_DC.recording.raw import RawWriter, read_pair, read_jsonl, write_json
from ego_umi_DC.recording.sync import synchronize, relative_action


def make_session(root, count=42, roles=("head", "left_hand", "right_hand"), actions=True):
    root = Path(root)
    root.mkdir(exist_ok=True)
    start = 1_000_000_000_000
    cfg = replace(RecordingConfig(), min_frames=4, derive_actions=actions)
    devices = {}
    for ri, role in enumerate(roles):
        writer = RawWriter(root / "raw" / role, chunk_frames=8)
        devices[role] = {"serial": f"fixture{ri}", "role": role, "swap_eyes": False,
            "pose_epoch": 12345, "reference_offset_m": [0., 0., 0.],
            "world_from_vio": {"translation_m": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]}}
        for i in range(count):
            device_t = 10000*(ri+1)+i/15
            host = start+round(i*1e9/15)
            header = {"version": 1, "kind": "image", "capture": "a"*32,
                "seq": i+1, "device_time": device_t, "host_ns": host,
                "width": 64, "height": 48, "color": "BGR8"}
            left = np.empty((48, 64, 3), np.uint8)
            left[:] = [10+i, 30+ri, 180]
            right = np.empty_like(left)
            right[:] = [150, 20+ri, 10+i]
            writer.image(header, [left.tobytes(), right.tobytes()])
            q = np.array([0., 0., np.sin(i*.005), np.cos(i*.005)])
            p = np.array([ri*.5+i*.002, ri*.2, 1.])
            cw = np.r_[-quaternion_matrix(q).T @ p, q*[-1,-1,-1,1]]
            if i % 2:
                cw[3:] *= -1
            writer.pose({"version": 1, "kind": "pose", "seq": i+1, "device_time": device_t,
                         "host_ns": host, "epoch": 12345, "valid": True, "convention": "T_cw", "pose": cw.tolist()})
        writer.close()
    write_json(root / "recording.json", {"raw_format": "umi_rgb_v1", "devices": devices,
        "start_monotonic_ns": start, "stop_monotonic_ns": start+round((count-1)*1e9/15)+1_000_000,
        "coordinate_mode": "approximate_head_world", "config": asdict(cfg), "stop_reason": "offline_fixture"})
    return root


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="umi-offline-test-")
        self.root = make_session(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_raw_roundtrip_color_pair_and_chunk_boundary(self):
        root = self.root / "raw/left_hand"
        rows = read_jsonl(root / "images.jsonl")
        for i in (0, 7, 8, 41):
            left, right = read_pair(root, rows[i])
            np.testing.assert_array_equal(left[0, 0], [180, 31, 10+i])
            np.testing.assert_array_equal(right[0, 0], [10+i, 21, 150])
        self.assertNotEqual(rows[7]["file"], rows[8]["file"])

    def test_hash_detects_corrupt_raw(self):
        root = self.root / "raw/head"
        row = read_jsonl(root / "images.jsonl")[0]
        with (root / row["file"]).open("r+b") as f:
            f.write(b"\0")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            read_pair(root, row)

    def test_three_devices_state_actions_and_common_origin(self):
        s = synchronize(self.root)
        self.assertEqual(s.states.shape, (41, 21))
        self.assertEqual(s.actions.shape, (41, 12))
        np.testing.assert_allclose(s.states[0, :7], [0,0,0,0,0,0,1], atol=1e-7)
        np.testing.assert_allclose(s.states[0, 7:10], [.5,.2,0], atol=1e-7)
        np.testing.assert_allclose(s.states[0, 14:17], [1,.4,0], atol=1e-7)
        for k in range(len(s.states)-1):
            for ri in (1, 2):
                old, new = s.states[k, ri*7:(ri+1)*7], s.states[k+1, ri*7:(ri+1)*7]
                delta = s.actions[k, (ri-1)*6:ri*6]
                np.testing.assert_allclose(old[:3]+quaternion_matrix(old[3:]) @ delta[:3], new[:3], atol=1e-6)
                self.assertGreater(float(old[3:] @ new[3:]), .99)

    def test_no_action_keeps_last_frame(self):
        manifest = json.loads((self.root / "recording.json").read_text())
        manifest["config"]["derive_actions"] = False
        write_json(self.root / "recording.json", manifest)
        s = synchronize(self.root)
        self.assertEqual(len(s.states), 42)
        self.assertIsNone(s.actions)

    def test_epoch_change_truncates_no_history_stitch(self):
        path = self.root / "raw/left_hand/poses.jsonl"
        rows = read_jsonl(path)
        for row in rows[22:]:
            row["epoch"] += 1
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        s = synchronize(self.root)
        self.assertLessEqual(len(s.states), 21)
        self.assertGreater(s.report["trimmed_end_seconds"], 1.)

    def test_pose_gap_stops_contiguous_prefix(self):
        path = self.root / "raw/right_hand/poses.jsonl"
        rows = read_jsonl(path)
        rows[20:25] = []
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        s = synchronize(self.root)
        self.assertLess(len(s.states), 21)
        self.assertTrue(s.report["sync_rejections"])

    def test_missing_image_rejected_instead_of_time_compression(self):
        path = self.root / "raw/head/images.jsonl"
        rows = read_jsonl(path)
        del rows[20]
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "缺口"):
            synchronize(self.root)

    def test_rgb_protocol_requires_payload_and_finite_timestamps(self):
        from ego_umi_DC.recording.bridge import parse_message
        row = read_jsonl(self.root / "raw/head/images.jsonl")[0]
        row["color"] = "BGR8"
        with self.assertRaises(ValueError):
            parse_message([json.dumps(row).encode()])
        parts = [json.dumps(row).encode(), b"\0"*(48*64*3), b"\0"*(48*64*3)]
        self.assertEqual(parse_message(parts)["kind"], "image")
        row["device_time"] = float("nan")
        with self.assertRaises(ValueError):
            parse_message([json.dumps(row).encode(), *parts[1:]])

    def test_relative_actions_rotated_local_frame(self):
        a = np.array([1,2,3,0,0,np.sqrt(.5),np.sqrt(.5)])
        b = a.copy(); b[1] += .1
        np.testing.assert_allclose(relative_action(a, b), [.1,0,0,0,0,0], atol=1e-12)


@unittest.skipUnless(importlib.util.find_spec("lerobot"), "Run these tests in the separate LeRobot environment")
class LeRobotRoundtripTests(unittest.TestCase):
    def test_preset_roundtrip_keeps_shared_placement_without_head(self):
        from ego_umi_DC.config import load_config
        from ego_umi_DC.recording.convert import convert_session, validate_dataset
        with tempfile.TemporaryDirectory(prefix="umi-lerobot-preset-") as root:
            session = make_session(root, count=8, roles=("left_hand", "right_hand"))
            path = session / "recording.json"
            manifest = json.loads(path.read_text())
            preset = load_config().preset
            metadata = dict(poses=asdict(preset), map_rebuild="freeze_until_restart",
                            temporary_tracking_loss="hold_color_and_resume")
            manifest.update(coordinate_mode="preset_initial_world", preset_initialization=metadata)
            for i, role in enumerate(("left_hand", "right_hand")):
                initial = getattr(preset, role)
                R = quaternion_matrix(initial.quaternion_xyzw)
                manifest["devices"][role].update(initial_pose=asdict(initial),
                    epoch_semantics="vio_map_lifetime", vio_output_frame="stable_vio_world_v1",
                    map_rebuild="freeze_until_restart",
                    world_from_vio=dict(translation_m=(np.array(initial.position_m)-R@np.array([i*.5,i*.2,1.])).tolist(),
                                        quaternion_xyzw=list(initial.quaternion_xyzw)))
            write_json(path, manifest)
            synced = synchronize(session)
            self.assertEqual(synced.report["episode_origins"]["left_hand"],
                             synced.report["episode_origins"]["right_hand"])
            np.testing.assert_allclose(synced.states[0,7:10], [.5,0,0], atol=1e-6)
            target = convert_session(session)
            self.assertEqual(validate_dataset(target)["frames"], 7)
            saved = json.loads((target / "meta/umi/coordinate_transforms.json").read_text())
            self.assertEqual(saved["mode"], "preset_initial_world")
            self.assertEqual(saved["preset_initialization"], json.loads(json.dumps(metadata)))
            self.assertIsNone(saved["environment_board"])
            self.assertIn("per-role preset", saved["alignment"])

    def test_environment_board_roundtrip_preserves_shared_world_without_head(self):
        from ego_umi_DC.recording.convert import convert_session, validate_dataset
        with tempfile.TemporaryDirectory(prefix="umi-lerobot-board-") as root:
            session = make_session(root, count=8, roles=("left_hand", "right_hand"))
            path = session / "recording.json"
            manifest = json.loads(path.read_text())
            board = {"tagRows": 6, "tagCols": 6, "tagSize": .055, "tagSpacing": .3,
                     "world_from_board": np.eye(4).tolist()}
            manifest.update(coordinate_mode="environment_board_world", environment_board=board)
            manifest["devices"]["right_hand"]["world_from_vio"]["translation_m"] = [1., 0., 0.]
            for info in manifest["devices"].values():
                info.update(epoch_semantics="vio_world_reference", alignment_quality={"frames": 8})
            write_json(path, manifest)
            synced = synchronize(session)
            self.assertEqual(synced.report["episode_origins"]["left_hand"],
                             synced.report["episode_origins"]["right_hand"])
            target = convert_session(session)
            self.assertEqual(validate_dataset(target)["frames"], 7)
            saved = json.loads((target / "meta/umi/coordinate_transforms.json").read_text())
            self.assertEqual(saved["mode"], "environment_board_world")
            self.assertEqual(saved["environment_board"], board)
            self.assertIn("fixed environment AprilGrid", saved["alignment"])
            bindings = json.loads((target / "meta/umi/device_bindings.json").read_text())
            self.assertEqual(bindings["right_hand"]["epoch_semantics"], "vio_world_reference")

    def test_official_six_video_roundtrip(self):
        from ego_umi_DC.recording.convert import convert_session, validate_dataset
        with tempfile.TemporaryDirectory(prefix="umi-lerobot-roundtrip-") as root:
            session = make_session(root, count=18)
            target = convert_session(session)
            self.assertEqual(validate_dataset(target)["frames"], 17)
            info = json.loads((target / "meta/info.json").read_text())
            self.assertEqual(info["features"]["observation.state"]["shape"], [21])
            self.assertEqual(info["features"]["action"]["shape"], [12])
            self.assertEqual(len(list((target / "videos").rglob("*.mp4"))), 6)
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            loaded = LeRobotDataset(repo_id="local/umi_capture", root=target, video_backend="pyav")
            sample = loaded[0]
            left = np.asarray(sample["observation.images.head_left"]).mean(axis=(1,2))*255
            right = np.asarray(sample["observation.images.head_right"]).mean(axis=(1,2))*255
            np.testing.assert_allclose(left, [180,30,10], atol=5)
            np.testing.assert_allclose(right, [10,20,150], atol=5)
            with self.assertRaises(FileExistsError):
                convert_session(session)

    def test_head_only_observation_dataset(self):
        from ego_umi_DC.recording.convert import convert_session, validate_dataset
        with tempfile.TemporaryDirectory(prefix="umi-lerobot-head-") as root:
            target = convert_session(make_session(root, count=8, roles=("head",)))
            self.assertEqual(validate_dataset(target)["frames"], 8)
            info = json.loads((target / "meta/info.json").read_text())
            self.assertNotIn("action", info["features"])


if __name__ == "__main__":
    unittest.main()
