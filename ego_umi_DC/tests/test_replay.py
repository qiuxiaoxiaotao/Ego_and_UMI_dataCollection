"""Offline data and UI-state tests; no camera, VIO, or live demonstration."""
from dataclasses import replace
import json
from pathlib import Path
from queue import Queue
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ego_umi_DC.geometry import quaternion_matrix
from ego_umi_DC.recording.raw import read_jsonl, write_json
from ego_umi_DC.replay.config import ReplayConfig
from ego_umi_DC.replay.loader import load_recording
from ego_umi_DC.replay.player import PreparedReplay, fingerprint, prepare_replay
from ego_umi_DC.replay.renderer import render
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.tests.test_recording import make_session
from ego_umi_DC.tests import test_startup


def raw_fixture(root, **kwargs):
    root = make_session(root, **kwargs)
    path = root / "recording.json"
    manifest = json.loads(path.read_text())
    for role, binding in manifest["devices"].items():
        binding["reference_point"] = "left_camera" if role == "head" else "stereo_midpoint"
    write_json(path, manifest)
    return root


def dataset_fixture(root):
    root = Path(root)
    extra = root / "meta/umi"
    extra.mkdir(parents=True)
    binding = {"left_hand": {"serial": "different_SN", "role": "left_hand", "reference_point": "stereo_midpoint",
                              "reference_offset_m": [.03, 0, 0], "swap_eyes": True}}
    write_json(extra / "device_bindings.json", binding)
    origin = [1., 2., 3., 0., 0., np.sqrt(.5), np.sqrt(.5)]
    write_json(extra / "coordinate_transforms.json", {"position_unit": "m", "quaternion": "xyzw Hamilton",
        "mode": "independent_role_origins", "episode_origins": {"left_hand": origin}})
    names = [f"left_hand.{k}" for k in ("x", "y", "z", "qx", "qy", "qz", "qw")]
    features = {"observation.state": {"names": names[::-1], "shape": [7]}}
    episode = {"episode_index": 0, "length": 3}
    for eye in ("left", "right"):
        key = f"observation.images.left_hand_{eye}"
        features[key] = {"dtype": "video", "shape": [48, 64, 3]}
        path = root / f"videos/{key}/chunk-000/file-000.mp4"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"offline loader fixture; renderer is not invoked on this file")
        for k, v in {"chunk_index": 0, "file_index": 0, "from_timestamp": 2., "to_timestamp": 2.2}.items():
            episode[f"videos/{key}/{k}"] = v
    write_json(root / "meta/info.json", {"codebase_version": "v3.0", "total_episodes": 1,
        "total_frames": 3, "fps": 15, "features": features,
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"})
    frames = [{"frame_index": k, "episode_index": 0, "timestamp": k/15,
               "observation.state": [k*.1, 0, 0, 0, 0, 0, 1][::-1]} for k in (2, 0, 1)]
    for relative, rows in (("data/chunk-000/file-000.parquet", frames),
                           ("meta/episodes/chunk-000/file-000.parquet", [episode])):
        path = root / relative
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
    return root


class ReplayDataTests(unittest.TestCase):
    def test_preset_raw_replay_keeps_shared_positions_and_has_no_board(self):
        with tempfile.TemporaryDirectory() as folder:
            root = raw_fixture(folder)
            path = root / "recording.json"
            manifest = json.loads(path.read_text())
            manifest["coordinate_mode"] = "preset_initial_world"
            for role in ("left_hand", "right_hand"):
                manifest["devices"][role]["world_from_vio"]["translation_m"] = [0.,.3,-.331]
            write_json(path, manifest)
            data = load_recording(root, "raw")
            self.assertEqual(data.coordinate_mode, "preset_initial_world")
            self.assertFalse(data.config.aprilgrid.enabled)
            hand = next(t for t in data.devices if t.device.role == "left_hand")
            np.testing.assert_allclose(hand.poses[0,:3], [.5,.5,.669], atol=1e-6)
            sink = Capture(); sink.send_blueprint = MagicMock()
            render(data, sink)
            self.assertFalse(any(p == "world/reference_board" for _,p,_ in sink.events))

    def test_preset_standalone_dataset_restores_saved_world_without_new_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = dataset_fixture(folder)
            path = root / "meta/umi/coordinate_transforms.json"
            transforms = json.loads(path.read_text())
            transforms["mode"] = "preset_initial_world"
            write_json(path, transforms)
            data = load_recording(root)
            self.assertEqual(data.coordinate_mode, "preset_initial_world")
            self.assertFalse(data.config.aprilgrid.enabled)
            np.testing.assert_allclose(data.devices[0].poses[:, :3], [[1,2,3],[1,2.1,3],[1,2.2,3]])

    def test_environment_board_metadata_survives_standalone_dataset_loading(self):
        from ego_umi_DC.config import load_config
        from ego_umi_DC.environment_board import BoardSpec
        with tempfile.TemporaryDirectory() as folder:
            root = dataset_fixture(folder)
            path = root / "meta/umi/coordinate_transforms.json"
            transforms = json.loads(path.read_text())
            board = dict(BoardSpec(load_config().aprilgrid.target).metadata, world_from_board=np.eye(4).tolist())
            transforms.update(mode="environment_board_world", environment_board=board)
            write_json(path, transforms)
            data = load_recording(root)
            self.assertEqual(data.coordinate_mode, "environment_board_world")
            self.assertEqual(data.config.aprilgrid.mode, "environment_board")
            self.assertEqual(data.environment_board, board)

    def test_raw_replay_renders_fixed_environment_board(self):
        with tempfile.TemporaryDirectory() as folder:
            root = raw_fixture(folder)
            path = root / "recording.json"
            manifest = json.loads(path.read_text())
            manifest.update(coordinate_mode="environment_board_world", environment_board={
                "world_from_board": np.eye(4).tolist(), "tagCols": 6, "tagRows": 6, "tagSize": .055, "tagSpacing": .3})
            write_json(path, manifest)
            data = load_recording(root, "raw")
            sink = Capture(); sink.send_blueprint = MagicMock()
            render(data, sink)
            events = [(t,p,v) for t,p,v in sink.events if p=="world/reference_board"]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0][0], 0.)

    def test_export_origin_restores_rotation_position_and_does_not_add_midpoint_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            data = load_recording(dataset_fixture(folder))
            track = data.devices[0]
            self.assertEqual(track.device.serial, "different_SN")
            np.testing.assert_allclose(track.poses[:, :3], [[1, 2, 3], [1, 2.1, 3], [1, 2.2, 3]])
            np.testing.assert_allclose(track.times, [0, 1/15, 2/15])
            self.assertEqual(track.videos[0][1], 2.)
            np.testing.assert_allclose(quaternion_matrix(track.poses[0, 3:]),
                                       [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)

    def test_missing_video_and_missing_transform_fail_before_opening_viewer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = dataset_fixture(folder)
            video = next((root / "videos").rglob("*.mp4"))
            video.unlink()
            with self.assertRaisesRegex(ValueError, "data file"):
                load_recording(root)
        with tempfile.TemporaryDirectory() as folder:
            root = dataset_fixture(folder)
            write_json(root / "meta/umi/coordinate_transforms.json", {"position_unit": "m", "quaternion": "xyzw Hamilton"})
            with self.assertRaisesRegex(ValueError, "episode origin"):
                load_recording(root)

    def test_raw_uses_common_clock_and_saved_reference_point(self):
        with tempfile.TemporaryDirectory() as folder:
            root = raw_fixture(folder, count=8, roles=("head", "left_hand"))
            manifest = json.loads((root / "recording.json").read_text())
            binding = manifest["devices"]["left_hand"]
            binding["reference_offset_m"] = [.03, 0, 0]
            binding["world_from_vio"]["translation_m"] = [2, 0, 0]
            write_json(root / "recording.json", manifest)
            for name in ("images.jsonl", "poses.jsonl"):
                path = root / "raw/left_hand" / name
                rows = read_jsonl(path)
                for row in rows:
                    row["host_ns"] += 20_000_000
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            data = load_recording(root, "raw")
            head, hand = data.devices
            self.assertAlmostEqual(hand.times[0]-head.times[0], .02)
            np.testing.assert_allclose(hand.poses[0, :3], [2.53, .2, 1.])
            self.assertEqual(len(head.times), 8)
            self.assertEqual(len(hand.times), 7)  # Last frame fell after the recorded stop.

    def test_raw_tracking_change_is_not_silently_drawn_in_old_world(self):
        with tempfile.TemporaryDirectory() as folder:
            root = raw_fixture(folder, count=5, roles=("head",))
            path = root / "raw/head/poses.jsonl"
            rows = read_jsonl(path)
            rows[3]["epoch"] += 1
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "invalid matching pose"):
                load_recording(root, "raw")

    def test_cache_invalidation_and_source_files_unchanged_by_load(self):
        with tempfile.TemporaryDirectory() as folder:
            root = raw_fixture(folder, count=4, roles=("head",))
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            data = load_recording(root, "raw")
            key = fingerprint(data)
            self.assertEqual(before, {p: p.read_bytes() for p in before})
            path = root / "recording.json"
            path.write_text(path.read_text()+"\n")
            self.assertNotEqual(key, fingerprint(data))


class ReplayRenderingTests(unittest.TestCase):
    def test_seek_has_no_future_points_and_end_label_is_temporal(self):
        with tempfile.TemporaryDirectory() as folder:
            data = load_recording(raw_fixture(folder, count=8, roles=("head", "left_hand")), "raw")
            data.config = replace(data.config, settings=replace(data.config.settings, chunk_points=3, trajectory_chunks=2))
            sink = Capture()
            sink.send_blueprint = MagicMock()
            render(data, sink)
            path = "world/devices/fixture0/trajectory/"
            trails = [(t, p, v[0]) for t, p, v in sink.events if p.startswith(path)]
            self.assertEqual(len({p for _, p, _ in trails}), 4)  # Does not reuse the two live slots.
            for query in (7/15, 2/15, 5/15, 0.):
                latest = {}
                for stamp, entity, strip in trails:
                    if stamp <= query+1e-9:
                        latest[entity] = strip
                max_x = max(point[0] for strip in latest.values() for line in strip.strips.as_arrow_array().to_pylist() for point in line)
                self.assertAlmostEqual(max_x, round(query*15)*.002, places=6)
            hand = [(t, v[0]) for t, p, v in sink.events if p == "world/devices/fixture1/pose/name"]
            self.assertEqual(len(hand), 2)
            self.assertEqual(hand[0][0], 0.)
            self.assertEqual(hand[-1][0], data.end_time)
            self.assertNotIn("End", hand[0][1].labels.as_arrow_array().to_pylist()[0])
            self.assertIn("End", hand[-1][1].labels.as_arrow_array().to_pylist()[0])
            self.assertFalse(any(p == "world/devices/fixture0/start" for _, p, _ in sink.events))
            self.assertFalse(any(t == data.end_time and "/model" in p for t, p, _ in sink.events))

    def test_cancelled_load_never_builds_cache_or_opens_viewer(self):
        cancelled = threading.Event()
        cancelled.set()
        with patch("ego_umi_DC.vio_launcher.resolve_rerun") as resolve:
            with self.assertRaises(InterruptedError):
                prepare_replay("missing", ReplayConfig(), cancelled=cancelled)
            resolve.assert_not_called()


class ReplayPanelTests(unittest.TestCase):
    def panel(self):
        panel = test_startup.PanelTests().panel()
        panel.operation = MagicMock()
        panel.operation.get.return_value = "Replay"
        panel.replay_directory = MagicMock()
        panel.replay_options = ReplayConfig()
        panel.progress = Queue()
        for name in ("capture_grid", "replay_fields", "heading", "description", "continue_button",
                     "refresh_button", "cancel_button", "mode_frame", "buttons"):
            setattr(panel, name, MagicMock())
        return panel

    def test_switch_hides_camera_controls_preserves_inputs_and_never_launches(self):
        panel = self.panel()
        panel.change_operation()
        panel.capture_grid.pack_forget.assert_called_once()
        panel.replay_fields.pack.assert_called_once()
        panel.status.pack_forget.assert_called_once()
        panel.operation.get.return_value = "Capture"
        panel.change_operation()
        panel.capture_grid.pack.assert_called_once()
        panel.replay_directory.set.assert_not_called()
        panel.executor.submit.assert_not_called()
        for var in panel.vars.values():
            self.assertIsNotNone(var.get())

    def test_replay_start_does_not_call_vio_preflight_or_preview(self):
        panel = self.panel()
        with tempfile.TemporaryDirectory() as folder:
            panel.replay_directory.get.return_value = folder
            with patch("ego_umi_DC.startup_panel.NativePreviewWindow") as preview, \
                 patch("ego_umi_DC.startup_panel.preflight") as preflight:
                panel.begin()
                preview.assert_not_called()
                preflight.assert_not_called()
        self.assertEqual(panel.job, "replay")
        self.assertEqual(panel.mode, "loading_replay")
        prepared = PreparedReplay(Path("/tmp/replay.rrd"), "rerun", "4GiB", {})
        panel.future.done.return_value = True
        panel.future.result.return_value = prepared
        panel.tick()
        self.assertIs(panel.result, prepared)
        panel.root.destroy.assert_called_once()

    def test_load_error_keeps_panel_open_and_mode_editable(self):
        panel = self.panel()
        panel.mode, panel.job = "loading_replay", "replay"
        panel.future = MagicMock()
        panel.future.done.return_value = True
        panel.future.result.side_effect = ValueError("Missing stereo video")
        panel.tick()
        self.assertEqual(panel.mode, "select")
        panel.set_editable.assert_called_with(True)
        panel.root.destroy.assert_not_called()
        self.assertIsNone(panel.result)

    def test_cancel_after_loading_does_not_open_viewer(self):
        panel = self.panel()
        panel.mode, panel.job = "loading_replay", "replay"
        panel.future = MagicMock()
        panel.future.done.return_value = True
        panel.cancelled.set()
        panel.tick()
        self.assertIsNone(panel.result)
        panel.root.destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
