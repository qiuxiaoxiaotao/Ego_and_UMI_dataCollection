"""Offline geometry/detection/replay regression tests; no camera or Viewer."""
from dataclasses import replace
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import rerun as rr

from ego_umi_DC.anchoring import PoseSample, sample_at
from ego_umi_DC.aprilgrid import (
    AprilGridDetector, BoardObservation, DetectionFrame, DetectionWorker, FisheyeCamera, Target, make_detector,
)
from ego_umi_DC.config import load_config as load_base_config
from ego_umi_DC.geometry import RelativeAnchor, quaternion_matrix, quaternion_product
from ego_umi_DC.startup_config import Selection, selected_config
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.transport import Packet, parse_pose
from ego_umi_DC.visualizer import Visualizer, placeholder

IDENTITY = np.array([0., 0., 0., 1.])


def load_config():
    # These tests exercise the retained legacy hand-marker mode, independently
    # of the shipped preset defaults.
    base = load_base_config()
    return replace(base, preset=replace(base.preset, enabled=False),
        aprilgrid=replace(base.aprilgrid, enabled=True, mode="hand_marker",
        target=str(Path(__file__).resolve().parents[1]/"target.yaml"), pose_tolerance=.25))


def z_rotation(degrees):
    angle = math.radians(degrees)/2
    return np.array([0., 0., math.sin(angle), math.cos(angle)])


class RelativeMotionTests(unittest.TestCase):
    def test_optional_tracking_epoch_preserves_uint64_precision(self):
        wire = b"1 1 2 3 0 0 0 1"
        self.assertIsNone(parse_pose("s", wire, 1).pose_epoch)
        self.assertEqual(parse_pose("s", wire + b" 18446744073709551614", 1).pose_epoch,
                         18446744073709551614)
        for extra in (b" -1", b" 1.5", b" nan", b" 1 2", b" 18446744073709551616"):
            with self.assertRaises(ValueError):
                parse_pose("s", wire + extra, 1)

    def test_initial_head_orientation_rotates_both_translation_and_rotation(self):
        anchor = RelativeAnchor([1, 2, 3], z_rotation(90), [10, 20, 30], z_rotation(-90))
        p, q = anchor.apply([10, 20, 30], z_rotation(-90))
        np.testing.assert_allclose(p, [1, 2, 3])
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(z_rotation(90)), atol=1e-12)
        p, q = anchor.apply([11, 20, 30], z_rotation(-60))
        np.testing.assert_allclose(p, [0, 2, 3], atol=1e-12)
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(z_rotation(120)), atol=1e-12)

    def test_rotation_composition_is_not_commuted(self):
        x = np.array([math.sqrt(.5), 0, 0, math.sqrt(.5)])
        z = z_rotation(45)
        np.testing.assert_allclose(quaternion_matrix(quaternion_product(x, z)),
                                   quaternion_matrix(x) @ quaternion_matrix(z), atol=1e-12)

    def test_pose_interpolation_and_age_limit(self):
        history = [PoseSample(1, np.zeros(3), z_rotation(0)),
                   PoseSample(1.2, np.ones(3), -z_rotation(90))]
        sample = sample_at(history, 1.1, .15)
        np.testing.assert_allclose(sample.position, [.5]*3)
        np.testing.assert_allclose(quaternion_matrix(sample.quaternion), quaternion_matrix(z_rotation(45)), atol=1e-12)
        self.assertIsNone(sample_at(history, 2, .15))


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.camera = FisheyeCamera(np.array([[400., 0, 320], [0, 400, 256], [0, 0, 1]]),
                                    np.array([.01, -.005, 0, 0]), (640, 512), np.eye(3), np.zeros(3))
        self.detector = AprilGridDetector(Target(6, 6, .055, .3, "tag36h11"), self.camera)
        self.jpeg = cv2.imencode(".jpg", np.full((512, 640), 255, np.uint8))[1].tobytes()

    def projected(self, p):
        return cv2.fisheye.projectPoints(self.detector.square.reshape(-1, 1, 3),
                np.array([math.pi, .08, .02]), np.array(p, float), self.camera.K, self.camera.D)[0].reshape(1, 4, 2)

    def test_fisheye_pose_with_nonzero_distortion(self):
        p = np.array([-.18, .07, .65])
        error, result = self.detector.marker_position(self.projected(p), self.camera.K)
        self.assertLess(error, 1e-4)
        np.testing.assert_allclose(result, p, atol=1e-5)

    def test_duplicate_ids_on_two_boards_are_spatially_separate(self):
        self.detector.detector = Mock()
        self.detector.detector.detectMarkers.return_value = (
            [self.projected([-.2, 0, .5]), self.projected([.2, 0, .5])], np.array([[0], [0]]), [])
        result = self.detector.detect(self.jpeg)
        self.assertEqual({r.role for r in result}, {"left_hand", "right_hand"})
        self.assertTrue(all(r.tag_count == 1 for r in result))

    def test_one_board_spanning_center_does_not_initialize_both_hands(self):
        self.detector.detector = Mock()
        self.detector.detector.detectMarkers.return_value = (
            [self.projected([-.03, 0, .5]), self.projected([.0415, 0, .5])], np.array([[0], [1]]), [])
        result = self.detector.detect(self.jpeg)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].tag_count, 2)

    def test_real_opencv_decoder_accepts_two_copies_of_same_tag(self):
        gray = np.full((512, 640), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        tag = cv2.aruco.generateImageMarker(dictionary, 7, 64)
        gray[224:288, 128:192] = tag
        gray[224:288, 448:512] = tag
        result = self.detector.detect(cv2.imencode(".jpg", gray)[1].tobytes())
        self.assertEqual({r.role for r in result}, {"left_hand", "right_hand"})

    def test_traditional_two_border_strip_keeps_original_nonzero_ids(self):
        gray = np.full((512, 640), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        # These IDs occur in the supplied PDF; a cropped strip is not renumbered.
        for column, marker_id in enumerate((79, 80, 81)):
            x = 30 + 78*column
            gray[226:286, x:x+60] = cv2.aruco.generateImageMarker(dictionary, marker_id, 60, borderBits=2)
        jpeg = cv2.imencode(".jpg", gray)[1].tobytes()
        self.assertEqual(self.detector.detect(jpeg), ())  # previous one-cell default
        target = Target(1, 3, .0225, .3, "tag36h11", border_bits=2)
        detector = AprilGridDetector(target, self.camera)
        _, ids, _ = detector.detector.detectMarkers(gray)
        self.assertEqual(set(ids.flatten()), {79, 80, 81})
        result = detector.detect(jpeg)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].role, "left_hand")
        self.assertEqual(result[0].tag_count, 3)

    def test_target_border_setting_defaults_and_rejects_invalid_values(self):
        content = "target_type: aprilgrid\ntagRows: 1\ntagCols: 3\ntagSize: 0.0225\ntagSpacing: 0.3\n"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"target.yaml"
            path.write_text(content)
            self.assertEqual(Target.load(path, "tag36h11").border_bits, 1)
            path.write_text(content + "tagBorderBits: 2\n")
            self.assertEqual(Target.load(path, "tag36h11").border_bits, 2)
            for invalid in ("0", "-1", "1.5", "true", "null"):
                with self.subTest(value=invalid):
                    path.write_text(content + f"tagBorderBits: {invalid}\n")
                    with self.assertRaises(ValueError):
                        Target.load(path, "tag36h11")

    def test_selected_camera_settings_and_preview_scaling(self):
        from pathlib import Path
        config = load_config()
        path = Path(config.devices[0].calibration)
        chosen = selected_config(config, [Selection("head", "replacement_head", path),
                                          Selection("left_hand", "replacement_hand", path)])
        detector = make_detector(chosen)
        self.assertEqual(chosen.devices[0].calibration, str(path))
        self.assertTrue(chosen.aprilgrid.enabled)
        scaled = detector.camera.scaled_intrinsics(640, 512)
        np.testing.assert_allclose(scaled[:2], detector.camera.K[:2]*.5)
        with self.assertRaises(ValueError):
            detector.camera.scaled_intrinsics(640, 480)

    def test_swapped_head_detection_converts_to_vio_reference_eye(self):
        config = load_config()
        camera = FisheyeCamera.load(replace(config.devices[0], swap_eyes=True), (1280, 1024))
        self.assertGreater(camera.reference_translation[0], .05)
        self.assertAlmostEqual(camera.K[0, 0], 419.4441434562389)


class FakeWorker:
    def __init__(self):
        self.results, self.submitted = [], []
    def submit(self, *args):
        self.submitted.append(args)
    def drain(self):
        result, self.results = self.results, []
        return result
    def close(self):
        pass


class AnchorReplayTests(unittest.TestCase):
    def setUp(self):
        base = load_config()
        self.cfg = replace(base, devices=tuple(replace(d, pose_convention="T_wc") for d in base.devices),
                           settings=replace(base.settings, pose_fps=100, image_fps=100, stale_seconds=1.5))
        self.recording, self.worker = Capture(), FakeWorker()
        self.view = Visualizer(self.cfg, self.recording, self.worker)
        self.jpeg = placeholder("OFFLINE TEST")
        self.head, self.left, self.right = [self.view.states[d.serial] for d in self.cfg.devices]
        self.drive(0)

    def tearDown(self):
        self.view.close()

    def drive(self, t, head_q=IDENTITY, left_p=(10, 20, 30), left_q=IDENTITY):
        for i, device in enumerate(self.cfg.devices):
            self.view.process(Packet(device.serial, "image", 100*(i+1)+t, t, (self.jpeg, self.jpeg)))
            p = (1, 2, 3) if i == 0 else left_p if i == 1 else (40, 50, 60)
            q = head_q if i == 0 else left_q if i == 1 else IDENTITY
            self.view.process(Packet(device.serial, "pose", 100*(i+1)+t, t, (p, q)))

    def observe(self, t, role="left_hand", position=(-.2, .1, .5), generation=None, tick=None):
        self.worker.results.append(DetectionFrame(t, self.view.generation if generation is None else generation,
            (BoardObservation(role, np.array(position), (100, 100), 1, .2),)))
        self.view.tick(t if tick is None else tick)

    def test_only_head_before_detection_all_images_keep_flowing(self):
        self.assertIsNotNone(self.head.last_position)
        np.testing.assert_allclose(self.head.last_position, [0, 0, 0])
        self.assertIsNone(self.left.last_position)
        self.assertIsNone(self.right.last_position)
        self.assertEqual(self.view.metrics["image_pairs_displayed"], 3)
        for device in self.cfg.devices[1:]:
            self.assertFalse(any(p.startswith(f"world/devices/{device.serial}") for _, p, _ in self.recording.events))

    def test_detection_initial_orientation_and_relative_motion(self):
        self.drive(.2, head_q=z_rotation(90), left_q=z_rotation(-90))
        self.observe(.2)
        np.testing.assert_allclose(self.left.last_position, [-.1, -.2, .5], atol=1e-10)
        _, q = self.left.relative.apply([10, 20, 30], z_rotation(-90))
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(z_rotation(90)), atol=1e-12)
        self.drive(.4, head_q=z_rotation(180), left_p=(11, 20, 30), left_q=z_rotation(-60))
        midpoint_turn = quaternion_matrix(z_rotation(180)) @ (
            (quaternion_matrix(z_rotation(-60))-quaternion_matrix(z_rotation(-90))) @ self.left.midpoint_offset)
        np.testing.assert_allclose(self.left.last_position, np.array([-1.1, -.2, .5])+midpoint_turn, atol=1e-10)
        self.assertIsNone(self.right.relative)
        self.observe(.4, "right_hand", (.2, 0, .5))
        self.assertIsNotNone(self.right.relative)

    def test_async_detection_starts_with_one_latest_pose_without_backfill(self):
        self.drive(.2, head_q=z_rotation(90), left_q=z_rotation(-45))
        self.drive(.6, head_q=z_rotation(180), left_p=(11, 20, 30), left_q=z_rotation(90))
        # An invalid newer pose must not replace the latest valid reference.
        self.view.process(Packet(self.left.device.serial, "pose", 200.65, .65,
                                 ((90, 90, 90), np.zeros(4))))
        self.observe(.2, tick=.7)
        root = f"world/devices/{self.left.device.serial}"
        events = [(t, p, vs) for t, p, vs in self.recording.events if p.startswith(root)]
        self.assertTrue(all(t == .7 for t, _, _ in events))
        starts = [t for t, p, _ in events if p.endswith("/start")]
        self.assertEqual(starts, [.7])
        self.assertEqual(sum(p.endswith("/pose") for _, p, _ in events), 1)
        np.testing.assert_allclose(self.left.relative.origin,
                                   np.array([11, 20, 30])+quaternion_matrix(z_rotation(90))@self.left.midpoint_offset)
        # Position uses the image-time head pose; orientation uses the latest head.
        np.testing.assert_allclose(self.left.last_position, [-.1, -.2, .5], atol=1e-10)
        _, q = self.left.relative.apply([11, 20, 30], z_rotation(90))
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(z_rotation(180)), atol=1e-12)
        self.assertEqual(len(self.left.trajectory.points), 1)
        self.view.tick(.72)
        self.assertEqual(len(self.left.trajectory.points), 1)

        self.drive(.8, head_q=z_rotation(-90), left_p=(12, 20, 30), left_q=z_rotation(120))
        midpoint_turn = quaternion_matrix(z_rotation(90)) @ (
            (quaternion_matrix(z_rotation(120))-quaternion_matrix(z_rotation(90))) @ self.left.midpoint_offset)
        np.testing.assert_allclose(self.left.last_position, np.array([-.1, .8, .5])+midpoint_turn, atol=1e-10)
        _, q = self.left.relative.apply([12, 20, 30], z_rotation(120))
        np.testing.assert_allclose(quaternion_matrix(q), quaternion_matrix(z_rotation(210)), atol=1e-12)
        self.assertEqual(len(self.left.trajectory.points), 2)

    def test_poses_delayed_past_lock_do_not_add_cached_motion(self):
        self.drive(.2)
        self.drive(.4, left_p=(11, 20, 30))
        self.observe(.2, tick=.5)
        event_count = len(self.recording.events)
        for stamp in (.35, .45, .5):
            self.view.process(Packet(self.left.device.serial, "pose", 200+stamp, .55,
                                     ((80, 80, 80), z_rotation(90))))
        self.assertEqual(len(self.recording.events), event_count)
        self.assertEqual(len(self.left.trajectory.points), 1)
        self.assertAlmostEqual(self.left.last_pose_sample, .4)
        self.assertAlmostEqual(self.left.last_pose_logged, .5)
        self.view.process(Packet(self.left.device.serial, "pose", 200.6, .65,
                                 ((12, 20, 30), IDENTITY)))
        np.testing.assert_allclose(self.left.last_position, [.8, .1, .5], atol=1e-10)
        self.assertEqual(len(self.left.trajectory.points), 2)

    def test_first_display_waits_for_a_fresh_latest_hand_pose(self):
        self.drive(.2)
        self.view.process(Packet(self.head.device.serial, "pose", 100.6, .6,
                                 ((1, 2, 3), IDENTITY)))
        self.observe(.2, tick=.6)
        self.assertIsNone(self.left.relative)
        self.assertIsNone(self.left.last_position)
        self.view.process(Packet(self.left.device.serial, "pose", 200.62, .62,
                                 ((11, 20, 30), IDENTITY)))
        self.view.tick(.63)
        np.testing.assert_allclose(self.left.relative.origin, np.array([11, 20, 30])+self.left.midpoint_offset)
        self.assertEqual(self.left.last_pose_logged, .63)
        self.assertEqual(len(self.left.trajectory.points), 1)

    def test_first_display_waits_for_a_fresh_latest_head_pose(self):
        self.drive(.2)
        self.view.process(Packet(self.left.device.serial, "pose", 200.6, .6,
                                 ((11, 20, 30), IDENTITY)))
        self.observe(.2, tick=.6)
        self.assertIsNone(self.left.relative)
        self.assertIsNone(self.left.last_position)

    def test_anchor_remains_fixed_when_tags_move_or_disappear(self):
        self.drive(.2)
        self.observe(.2)
        anchor = self.left.relative
        self.drive(.4)
        self.observe(.4, position=(10, 20, 30))
        self.assertIs(self.left.relative, anchor)
        self.assertEqual(self.view.metrics["hands_anchored"], 1)

    def test_stale_detection_or_missing_pose_cannot_anchor(self):
        self.observe(3, tick=5)
        self.assertIsNone(self.left.relative)
        self.observe(3, tick=3)
        self.assertIsNone(self.left.relative)

    def test_reset_clears_current_hand_and_rejects_inflight_old_result(self):
        self.drive(.2)
        self.observe(.2)
        generation = self.view.generation
        self.view.reset_origins(.3, self.left.device.serial)
        self.assertIsNone(self.left.last_position)
        self.drive(.4)
        self.observe(.4, generation=generation)
        self.assertIsNone(self.left.relative)
        self.observe(.4)
        self.assertIsNotNone(self.left.relative)
        self.assertTrue(any(t == .3 and p == f"world/devices/{self.left.device.serial}"
                            and isinstance(v[0], rr.Clear) for t, p, v in self.recording.events))

    def test_head_reset_invalidates_both_hands(self):
        self.drive(.2)
        self.observe(.2)
        self.observe(.2, "right_hand")
        self.view.reset_origins(.3, self.head.device.serial)
        self.assertIsNone(self.left.relative)
        self.assertIsNone(self.right.relative)
        self.assertIsNone(self.head.anchor.origin)

    def test_tracking_epoch_change_rearms_without_timestamp_reset_or_long_gap(self):
        self.drive(.2)
        self.observe(.2)
        last_position = self.left.last_position.copy()
        self.left.pose_epoch = 123
        self.view.process(Packet(self.left.device.serial, "pose", 200.3, .3,
                                 ((50, 60, 70), IDENTITY), 124))
        self.assertIsNone(self.left.relative)
        np.testing.assert_allclose(self.left.last_position, last_position)
        self.assertTrue(self.left.model_visible)
        self.assertEqual(self.left.pose_epoch, 124)
        self.assertEqual(len(self.left.history), 1)

    def test_head_tracking_epoch_change_rearms_both_hands(self):
        self.drive(.2)
        self.observe(.2)
        self.observe(.2, "right_hand")
        self.head.pose_epoch = 123
        self.view.process(Packet(self.head.device.serial, "pose", 100.3, .3,
                                 ((50, 60, 70), IDENTITY), 124))
        self.assertIsNone(self.left.relative)
        self.assertIsNone(self.right.relative)
        np.testing.assert_allclose(self.head.last_position, [0, 0, 0])

    def test_late_pose_can_complete_a_pending_first_sighting(self):
        self.left.history.clear()
        self.observe(.1)
        self.assertIsNone(self.left.relative)
        self.drive(.15)
        self.view.tick(.16)
        self.assertIsNotNone(self.left.relative)
        self.assertAlmostEqual(self.left.last_pose_logged, .16)
        self.assertEqual(len(self.left.trajectory.points), 1)

    def test_no_head_selected_still_displays_hand_images_without_fake_origin(self):
        cfg = replace(self.cfg, devices=self.cfg.devices[1:])
        worker = FakeWorker()
        recording = Capture()
        view = Visualizer(cfg, recording, worker)
        try:
            sn = cfg.devices[0].serial
            view.process(Packet(sn, "image", 100., 0., (self.jpeg, self.jpeg)))
            view.process(Packet(sn, "pose", 100., 0., ((1, 2, 3), IDENTITY)))
            view.tick(.1)
            self.assertEqual(view.metrics["image_pairs_displayed"], 1)
            self.assertIsNone(view.states[sn].last_position)
            self.assertFalse(any(p.startswith("world/") for _, p, _ in recording.events))
        finally:
            view.close()

    def test_long_vio_gap_requires_new_sighting(self):
        self.drive(.2)
        self.observe(.2)
        self.view.tick(2)
        self.assertIsNone(self.left.relative)
        np.testing.assert_allclose(self.left.last_position, [-.2,.1,.5])
        self.assertTrue(self.left.model_visible)


class WorkerTests(unittest.TestCase):
    def test_real_rerun_serializes_anchor_and_temporal_clear(self):
        config = load_config()
        stream = rr.RecordingStream("aprilgrid_serialization_test", send_properties=False)
        memory = stream.memory_recording()
        worker = FakeWorker()
        view = Visualizer(config, stream, worker)
        jpeg = placeholder("SERIALIZATION CHECK")
        try:
            for device in config.devices:
                view.process(Packet(device.serial, "image", 100., 0., (jpeg, jpeg)))
                view.process(Packet(device.serial, "pose", 100., 0., ((1, 2, 3), IDENTITY), 1))
            worker.results.append(DetectionFrame(0., view.generation,
                (BoardObservation("left_hand", np.array([-.1, 0, .5]), (100, 100), 1, .1),)))
            view.tick(.1)
            self.assertEqual(view.metrics["hands_anchored"], 1)
            view.finish(.15)
            self.assertTrue(next(iter(view.hands.values())).model_visible)
            view.reset_origins(.2)
            stream.flush(timeout_sec=2)
            self.assertGreater(len(memory.drain_as_bytes()), 1000)
        finally:
            view.close()
            stream.disconnect()

    def test_slow_detector_keeps_only_latest_pending_image_and_closes(self):
        entered, release = threading.Event(), threading.Event()
        seen = []
        class Detector:
            def detect(self, frame):
                seen.append(frame)
                if frame == b"first":
                    entered.set()
                    release.wait(timeout=2)
                return ()
        worker = DetectionWorker(Detector())
        try:
            worker.submit(0, 0, b"first")
            self.assertTrue(entered.wait(timeout=1))
            for i in range(10):
                worker.submit(i+1, 0, bytes([i]))
            self.assertEqual(worker.inputs.qsize(), 1)
            release.set()
            deadline = time.monotonic()+2
            while len(seen) < 2 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual(seen, [b"first", bytes([9])])
        finally:
            release.set()
            worker.close()
        self.assertFalse(worker.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
