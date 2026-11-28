"""Geometry, timing, outage/replay semantics, and bounded state regression tests."""
from dataclasses import asdict, replace
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
import rerun as rr
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ego_umi_DC.config import load_config, Config
from ego_umi_DC.geometry import camera_in_world, quaternion_matrix, DisplayAnchor, normalize_quaternion
from ego_umi_DC.timeline import ClockMapper
from ego_umi_DC.transport import Packet, PacketBuffer, parse_images, parse_pose
from ego_umi_DC.visualizer import Visualizer, placeholder

rr.set_strict_mode(True)


class Capture:
    """Keep actual Rerun archetypes and their times, without a Viewer or disk sink."""
    def __init__(self):
        self.time = None
        self.events = []

    def set_time(self, timeline, duration):
        self.time = duration

    def log(self, path, *values, static=False, strict=True):
        self.events.append((None if static else self.time, path, values))


class GeometryTests(unittest.TestCase):
    def test_inverse_translation_includes_rotation(self):
        q_wc = np.array([0, 0, math.sqrt(0.5), math.sqrt(0.5)])
        p_wc = np.array([1.0, 2.0, 3.0])
        t_cw = -quaternion_matrix(q_wc).T @ p_wc
        q_cw = q_wc * [-1, -1, -1, 1]
        p, q = camera_in_world(t_cw, q_cw, "T_cw")
        np.testing.assert_allclose(p, p_wc, atol=1e-12)
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(q_wc), atol=1e-12)

    def test_anchor_preserves_relative_motion(self):
        anchor = DisplayAnchor([-1, 0, 0])
        np.testing.assert_allclose(anchor.apply([10, 20, 30]), [-1, 0, 0])
        np.testing.assert_allclose(anchor.apply([11, 18, 33]), [0, -2, 3])
        anchor.reset()
        np.testing.assert_allclose(anchor.apply([-4, 2, 1]), [-1, 0, 0])

    def test_invalid_quaternion_and_large_normalization(self):
        for q in ([0, 0, 0, 0], [0, 0, float('nan'), 1]):
            with self.assertRaises(ValueError):
                normalize_quaternion(q)
        np.testing.assert_allclose(normalize_quaternion([0, 0, 1e300, 1e300]), [0, 0, math.sqrt(.5), math.sqrt(.5)])


class ClockTests(unittest.TestCase):
    def test_late_device_does_not_start_at_session_zero(self):
        a, b = ClockMapper(), ClockMapper()
        self.assertAlmostEqual(a.image(1000, 0.2)[0], 0.2)
        self.assertAlmostEqual(b.image(98000, 3.0)[0], 3.0)
        self.assertAlmostEqual(b.pose(98000, 3.3), 3.0)

    def test_late_pose_matches_image_time_not_arrival(self):
        clock = ClockMapper()
        t, _ = clock.image(1000.1234564, 5.0)
        self.assertEqual(clock.pose(1000.123456, 5.35), t)
        self.assertAlmostEqual(clock.image(1000.2234564, 5.15)[0], 5.1)

    def test_reset_and_small_out_of_order(self):
        clock = ClockMapper()
        clock.image(100, 1)
        self.assertEqual(clock.image(99.9, 1.1), (None, False))
        stamp, reset = clock.image(0, 2)
        self.assertTrue(reset)
        self.assertEqual(stamp, 2)
        self.assertIsNone(clock.pose(100, 2.1))
        self.assertEqual(clock.epoch, 1)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.jpeg = placeholder("TEST")

    def test_wire_format(self):
        pose = parse_pose("s", b"12.5 1 2 3 0 0 0 1", 0.2)
        self.assertEqual(pose.payload, ((1, 2, 3), (0, 0, 0, 1)))
        pair = parse_images("s", [struct.pack('<d', 12.5), self.jpeg, self.jpeg], .2)
        self.assertEqual(pair.device_time, pose.device_time)
        self.assertEqual(len(pair.payload), 2)
        big = parse_images("s", [struct.pack('>d', 12.5), self.jpeg, self.jpeg], .2, "big")
        self.assertEqual(big.device_time, 12.5)

    def test_malformed_packets(self):
        for wire in (b"1 2", b"nan 1 2 3 0 0 0 1", b"1 1 2 3 0 0 0 0", b"\xff"):
            with self.assertRaises(ValueError):
                parse_pose("s", wire, 0)
        with self.assertRaises(ValueError):
            parse_images("s", [b"x", self.jpeg, self.jpeg], 0)
        with self.assertRaises(ValueError):
            parse_images("s", [struct.pack('<d', 0), b"bad", self.jpeg], 0)

    def test_overflow_drops_whole_pairs_and_bounds_pose_queue(self):
        buffer = PacketBuffer(self.cfg.devices, 2)
        sn = self.cfg.devices[0].serial
        for n in range(10):
            buffer.put(Packet(sn, "image", n, n, (bytes([n]), bytes([n]))))
            buffer.put(Packet(sn, "pose", n, n, ((0, 0, 0), (0, 0, 0, 1))))
        packets = buffer.drain()
        self.assertEqual(len(packets), 6)
        self.assertTrue(all(p.payload[0] == p.payload[1] for p in packets if p.kind == 'image'))
        self.assertEqual(buffer.snapshot()[0][(sn, 'queue_drops')], 14)

    def test_config_rejects_identity_collisions_and_nonfinite(self):
        raw = asdict(self.cfg)
        raw['devices'] = list(raw['devices'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'config.yaml'
            for change in ('serial', 'endpoint', 'fps'):
                candidate = yaml.safe_load(yaml.safe_dump(raw))
                if change == 'serial':
                    candidate['devices'][1]['serial'] = candidate['devices'][0]['serial']
                elif change == 'endpoint':
                    candidate['devices'][1]['image_endpoint'] = candidate['devices'][0]['image_endpoint']
                else:
                    candidate['settings']['image_fps'] = float('nan')
                path.write_text(yaml.safe_dump(candidate))
                with self.assertRaises(ValueError):
                    load_config(path)


class VisualizationTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.device = replace(cfg.devices[0], pose_convention="T_wc")
        self.cfg = Config((self.device,), replace(cfg.settings, image_fps=100, pose_fps=100,
                          stale_seconds=1, chunk_points=3, trajectory_chunks=2))
        self.capture = Capture()
        self.view = Visualizer(self.cfg, self.capture)
        self.sn = self.device.serial
        self.image = placeholder("LEFT")
        self.right = placeholder("RIGHT")

    def pair(self, t, device_time=None):
        return Packet(self.sn, 'image', 100+t if device_time is None else device_time, t, (self.image, self.right))

    def pose(self, t, position=(10, 20, 30), device_time=None):
        return Packet(self.sn, 'pose', 100+t if device_time is None else device_time, t, (position, (0, 0, 0, 1)))

    def test_pose_waits_for_image_clock_and_anchor(self):
        self.view.process(self.pose(0))
        self.assertEqual(self.view.metrics['poses_displayed'], 0)
        self.view.process(self.pair(0))
        state = self.view.states[self.sn]
        np.testing.assert_allclose(state.last_position, self.device.offset)
        self.view.process(self.pose(.1, (11, 20, 30)))
        np.testing.assert_allclose(state.last_position, np.array(self.device.offset)+[1, 0, 0])

    def test_stale_and_recovery_do_not_connect_gap(self):
        self.view.process(self.pair(0))
        self.view.process(self.pose(0))
        self.view.process(self.pose(.1))
        self.view.tick(1.2)
        state = self.view.states[self.sn]
        self.assertTrue(state.pose_stale)
        self.assertTrue(state.image_stale)
        self.assertEqual(state.trajectory.points, [])
        self.assertTrue(any(isinstance(v, rr.Clear) for t,p,vs in self.capture.events if t == 1.2 for v in vs))
        self.view.process(self.pair(1.3))
        self.view.process(self.pose(1.3, (12, 20, 30)))
        self.assertFalse(state.pose_stale)
        self.assertFalse(state.image_stale)
        self.assertEqual(len(state.trajectory.points), 1)
        np.testing.assert_allclose(state.last_position, np.array(self.device.offset)+[2, 0, 0])

    def test_manual_reset_rejects_delayed_old_pose_and_keeps_clock(self):
        self.view.process(self.pair(0))
        self.view.process(self.pose(0))
        state = self.view.states[self.sn]
        offset = state.clock.offset
        self.view.reset_origins(.2)
        self.view.process(self.pose(.1))
        self.assertIsNone(state.anchor.origin)
        self.view.process(self.pose(.3, (30, 40, 50)))
        np.testing.assert_allclose(state.last_position, self.device.offset)
        self.assertEqual(state.clock.offset, offset)
        self.assertEqual(state.segment, 1)

    def test_clock_restart_anchors_new_pose(self):
        self.view.process(self.pair(0))
        self.view.process(self.pose(0))
        self.view.process(self.pair(2, device_time=0))
        self.view.process(self.pair(2.1, device_time=.1))
        self.view.process(self.pose(2.1, (50, 60, 70), device_time=.1))
        state = self.view.states[self.sn]
        self.assertEqual(state.segment, 1)
        np.testing.assert_allclose(state.last_position, self.device.offset)

    def test_trajectory_is_world_fixed_bounded_and_temporal(self):
        self.view.process(self.pair(0))
        for i in range(20):
            self.view.process(self.pose(i*.05, (10+i, 20, 30)))
        events = [(t,p,vs) for t,p,vs in self.capture.events if '/trajectory/' in p]
        self.assertEqual(len({p for _,p,_ in events}), 2)
        self.assertTrue(all('/pose/' not in p for _,p,_ in events))
        for stamp, path, values in events:
            strips = values[0].strips.as_arrow_array().to_pylist()
            self.assertLessEqual(len(strips[0]), 3)
            # x increment equals frame index; no future point in a historical snapshot.
            self.assertAlmostEqual(strips[0][-1][0], round(stamp/.05), places=6)

    def test_swapped_eyes_are_bound_together(self):
        cfg = replace(self.cfg, devices=(replace(self.device, swap_eyes=True),))
        view = Visualizer(cfg, self.capture)
        view.process(self.pair(0))
        events = [vs[0] for t,p,vs in self.capture.events if p == f'images/{self.sn}/left']
        blob = events[-1].blob.as_arrow_array().to_pylist()[0]
        self.assertEqual(bytes(blob), self.right)


if __name__ == '__main__':
    unittest.main()
