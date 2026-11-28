"""Temporal visibility of rolling trajectories, without cameras or a Viewer."""
from dataclasses import asdict, replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import MagicMock

import numpy as np
import rerun as rr
import yaml

from ego_umi_DC.config import load_config
from ego_umi_DC.preset_visualizer import PresetVisualizer
from ego_umi_DC.replay.loader import load_recording
from ego_umi_DC.replay.renderer import render
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.tests.test_replay import raw_fixture
from ego_umi_DC.transport import Packet
from ego_umi_DC.visualizer import Trajectory, placeholder


def visible_points(events, query, prefix="world/trail/"):
    """Rerun latest-at semantics: timeline timestamp first, insertion order second."""
    latest = {}
    for order, (stamp, path, values) in enumerate(events):
        if stamp is not None and stamp <= query and path.startswith(prefix):
            if path not in latest or (stamp, order) > latest[path][:2]:
                latest[path] = stamp, order, values[0]
    return [point for _, _, value in latest.values() if isinstance(value, rr.LineStrips3D)
            for line in value.strips.as_arrow_array().to_pylist() for point in line]


class TailTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.emit = lambda stamp, path, *values: self.events.append((stamp, path, values))

    def test_old_points_expire_and_seeking_back_restores_the_old_tail(self):
        tail = Trajectory("world/trail", (10, 20, 30), 4, 16, seconds=2.)
        for t in np.arange(0., 10.25, .25):
            tail.append((t, 0, 0), t, self.emit)
        for query in (10., 1., 5., 2.25, 0.):
            xs = {p[0] for p in visible_points(self.events, query)}
            expected = {t for t in np.arange(0., query+.125, .25) if query-2. < t}
            self.assertEqual(xs, expected)
        tail.expire(13., self.emit)
        self.assertFalse(visible_points(self.events, 13.))
        self.assertTrue(visible_points(self.events, 1.))
        self.assertLessEqual(len(tail._chunks), 16)

    def test_no_new_poses_still_expire_at_sample_deadlines(self):
        tail = Trajectory("world/trail", (1, 2, 3), 64, 128, seconds=1.)
        tail.append((0, 0, 0), 0., self.emit)
        tail.append((.25, 0, 0), .25, self.emit)
        tail.expire(3., self.emit)
        self.assertEqual(visible_points(self.events, 1.), [[.25, 0, 0]])
        self.assertFalse(visible_points(self.events, 1.25))
        self.assertFalse(any(t > 1.25 for t, _, _ in self.events))

    def test_late_pose_revises_timer_snapshot_including_a_reused_slot(self):
        for chunk_points in (3, 64):
            with self.subTest(chunk_points=chunk_points):
                self.events.clear()
                tail = Trajectory("world/trail", (1, 2, 3), chunk_points, 1, seconds=1.)
                for t in (0., .25, .5):
                    tail.append((t, 0, 0), t, self.emit)
                tail.expire(1.3, self.emit)
                tail.append((1.1, 0, 0), 1.1, self.emit)
                for query in (1.1, 1.26, 1.3):
                    xs = {round(p[0], 4) for p in visible_points(self.events, query)}
                    self.assertIn(1.1, xs)
                    self.assertTrue(all(query-1 < t <= query for t in xs))
                tail.expire(2.2, self.emit)
                self.assertFalse(visible_points(self.events, 2.2))

    def test_gaps_never_connect_and_discard_does_not_resurrect_cleared_paths(self):
        tail = Trajectory("world/trail", (1, 2, 3), 64, 128, seconds=2.)
        tail.append((0, 0, 0), 0., self.emit)
        tail.append((1, 0, 0), 1., self.emit)
        tail.break_path()
        tail.append((10, 0, 0), 1.5, self.emit)
        lines = [v[0].strips.as_arrow_array().to_pylist() for _, _, v in self.events
                 if isinstance(v[0], rr.LineStrips3D)]
        self.assertFalse(any({1., 10.} <= {p[0] for p in line} for strips in lines for line in strips))
        tail.discard()
        before = len(self.events)
        tail.expire(5., self.emit)
        self.assertEqual(len(self.events), before)

    def test_frozen_devices_keep_models_but_all_three_trails_expire(self):
        cfg = load_config()
        cfg = replace(cfg, settings=replace(cfg.settings, trajectory_seconds=.5),
                      devices=tuple(replace(d, pose_convention="T_wc") for d in cfg.devices))
        sink = Capture(); view = PresetVisualizer(cfg, sink)
        jpg = placeholder("OFFLINE CHECK")
        try:
            for t in (0., .1):
                for d in cfg.devices:
                    view.process(Packet(d.serial, "image", 100+t, t, (jpg, jpg)))
                    view.process(Packet(d.serial, "pose", 100+t, t, ((t,0,0),(0,0,0,1)), 1, True, 0))
            hand = view.states[cfg.devices[1].serial]
            view.process(Packet(hand.device.serial,"pose",100.2,.2,((0,0,0),(0,0,0,1)),2,False,1))
            old = [s.last_position.copy() for s in view.states.values()]
            index = len(sink.events)
            view.tick(.7)
            for s, p in zip(view.states.values(), old):
                np.testing.assert_allclose(s.last_position, p)
                self.assertFalse(visible_points(sink.events,.7,f"world/devices/{s.device.serial}/trajectory/"))
            self.assertTrue(hand.model_visible and hand.pose_stale)
            self.assertFalse(view.head.pose_stale)  # aging the trail does not gray the device
            self.assertFalse(any("/pose" in path for _, path, _ in sink.events[index:]))
        finally:
            view.close()

    def test_raw_replay_ages_short_stream_and_restores_history_when_seeking(self):
        with tempfile.TemporaryDirectory() as folder:
            data = load_recording(raw_fixture(folder, count=32, roles=("head", "left_hand")), "raw")
            data.config = replace(data.config, settings=replace(data.config.settings, trajectory_seconds=.25, chunk_points=3))
            hand = data.devices[1]
            hand.times = hand.times[:15]; hand.poses = hand.poses[:15]; hand.raw_rows = hand.raw_rows[:15]
            sink = Capture(); sink.send_blueprint = MagicMock()
            render(data, sink)
            prefix = "world/devices/fixture0/trajectory/"
            for query in (1.8, .2, 1.4):
                xs = [p[0] for p in visible_points(sink.events, query, prefix)]
                self.assertTrue(xs)
                self.assertTrue(all((query-.25)*.03-1e-7 < x <= query*.03+1e-7 for x in xs))
            hand_prefix = "world/devices/fixture1/trajectory/"
            self.assertFalse(visible_points(sink.events, 1.8, hand_prefix))
            self.assertTrue(visible_points(sink.events, .2, hand_prefix))
            self.assertFalse(any("/pose/model" in p and isinstance(v[0], rr.Clear) for _, p, v in sink.events))

    def test_configuration_rejects_invalid_tail_duration(self):
        raw = asdict(load_config())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"config.yaml"
            for value in (0, -1, float("inf"), float("nan"), True, "10"):
                raw["settings"]["trajectory_seconds"] = value
                path.write_text(yaml.safe_dump(raw))
                with self.assertRaisesRegex(ValueError, "trajectory_seconds"):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
