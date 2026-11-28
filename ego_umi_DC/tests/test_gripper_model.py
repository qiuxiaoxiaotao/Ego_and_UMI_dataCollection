"""URDF transforms, stereo-midpoint motion and temporal model visibility.

Offline regression inputs only: no camera, VIO process or Viewer is started.
"""
from dataclasses import replace
from contextlib import redirect_stderr
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import rerun as rr

from ego_umi_DC.aprilgrid import BoardObservation, DetectionFrame
from ego_umi_DC.app import _check_vio_exits
from ego_umi_DC.geometry import quaternion_matrix
from ego_umi_DC.gripper_model import (
    BASE_IN_REFERENCE, CAMERA_IN_BASE, REFERENCE_POINT, camera_to_midpoint, load_gripper_model,
)
from ego_umi_DC.tests.test_aprilgrid import FakeWorker, IDENTITY, z_rotation, load_config
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.transport import Packet
from ego_umi_DC.visualizer import Visualizer, placeholder


def matrix(value):
    result = np.eye(4)
    if value.translation is not None:
        result[:3, 3] = value.translation.as_arrow_array().to_pylist()[0]
    if value.mat3x3 is not None:
        # Rerun serializes matrix columns, not rows.
        result[:3, :3] = np.array(value.mat3x3.as_arrow_array().to_pylist()[0]).reshape(3,3).T
    if value.quaternion is not None:
        result[:3, :3] = quaternion_matrix(value.quaternion.as_arrow_array().to_pylist()[0])
    return result


class ModelGeometryTests(unittest.TestCase):
    def test_original_three_meshes_and_prismatic_origins_are_preserved(self):
        model = load_gripper_model()
        self.assertEqual(len(model.visuals), 3)
        transforms = {v.name: v.transform for v in model.visuals}
        np.testing.assert_allclose(transforms['base_link/visual_0'], np.eye(4))
        np.testing.assert_allclose(transforms['gripper_finger_link1/visual_0'][:3,3], [0,-.0233358,0])
        np.testing.assert_allclose(transforms['gripper_finger_link2/visual_0'][:3,3], [0,.0233452,0])
        for visual in model.visuals:
            count = struct.unpack_from('<I', visual.contents, 80)[0]
            self.assertEqual(len(visual.contents), 84+50*count)
            self.assertGreater(count, 1000)

    def test_midpoint_and_camera_axes_are_mapped_to_optical_reference(self):
        transform = BASE_IN_REFERENCE
        np.testing.assert_allclose(transform @ np.r_[REFERENCE_POINT,1], [0,0,0,1], atol=1e-12)
        np.testing.assert_allclose(transform[:3,:3] @ CAMERA_IN_BASE, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(transform[:3,:3]), 1.)
        # +Y in CAD is the camera's left. The two model lens centers must
        # straddle P horizontally at exactly +/-30 mm in camera coordinates.
        for y, x in ((.03,-.03),(-.03,.03)):
            lens_center = REFERENCE_POINT + [0,y,0]
            np.testing.assert_allclose((transform @ np.r_[lens_center,1])[:3], [x,0,0], atol=1e-12)

    def test_per_camera_calibration_controls_midpoint_even_with_swapped_images(self):
        device = load_config().devices[1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'camera.yaml'
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
            fs.write('Tlr', np.column_stack((np.eye(3), [.08,.004,-.002])))
            fs.release()
            device = replace(device, calibration=str(path))
            np.testing.assert_allclose(camera_to_midpoint(device), [.04,.002,-.001])
            np.testing.assert_allclose(camera_to_midpoint(replace(device, swap_eyes=True)), [.04,.002,-.001])
            path.write_text('%YAML:1.0\ninvalid: 1\n')
            with self.assertRaises(ValueError):
                camera_to_midpoint(device)


class ModelReplayTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.cfg = replace(cfg, devices=tuple(replace(d,pose_convention='T_wc') for d in cfg.devices),
                           settings=replace(cfg.settings,pose_fps=100,image_fps=100))
        self.capture,self.worker = Capture(),FakeWorker()
        self.view = Visualizer(self.cfg,self.capture,self.worker)
        self.jpeg = placeholder('OFFLINE MODEL CHECK')
        self.head,self.left,self.right = [self.view.states[d.serial] for d in self.cfg.devices]
        self.drive(0)

    def tearDown(self):
        self.view.close()

    def drive(self, stamp, position=(0,0,0), quaternion=IDENTITY):
        for state in self.view.states.values():
            self.view.process(Packet(state.device.serial,'image',100+stamp,stamp,(self.jpeg,self.jpeg)))
            p,q = ((0,0,0),IDENTITY) if state is self.head else (position,quaternion)
            self.view.process(Packet(state.device.serial,'pose',100+stamp,stamp,(p,q)))

    def lock(self, stamp, role='left_hand'):
        self.worker.results.append(DetectionFrame(stamp,self.view.generation,
            (BoardObservation(role,np.array([.2,.1,.5]),(100,100),3,.2),)))
        self.view.tick(stamp)

    def model_events(self, state):
        root=f'world/devices/{state.device.serial}/pose/model'
        return [(t,p,v) for t,p,v in self.capture.events if p.startswith(root)]

    def test_hand_model_waits_for_its_own_anchor_and_has_no_ball(self):
        self.assertEqual(self.model_events(self.left),[])
        self.assertEqual(self.model_events(self.right),[])
        self.drive(.2)
        self.lock(.2)
        events=self.model_events(self.left)
        self.assertEqual(sum(isinstance(v,rr.Asset3D) for _,_,vs in events for v in vs),3)
        self.assertTrue(all(abs(t-.2) < 1e-9 for t,_,_ in events))
        self.assertEqual(self.model_events(self.right),[])
        for _,path,values in self.capture.events:
            if path.startswith(f'world/devices/{self.left.device.serial}/'):
                for value in values:
                    if isinstance(value,rr.Points3D):
                        self.assertTrue(path.endswith('/pose/name'))
                        self.assertEqual(value.radii.as_arrow_array().to_pylist(),[0.])
        self.assertTrue(any(path == f'world/devices/{self.head.device.serial}/pose/marker'
                            for _,path,_ in self.capture.events))
        self.drive(.4)
        self.assertEqual(len(self.model_events(self.left)),len(events))
        self.lock(.4,'right_hand')
        self.assertTrue(self.right.model_visible)

    def test_rotation_moves_midpoint_and_logged_model_P_meets_trajectory_end(self):
        # Use an exact 60 mm baseline to make the expected rotation displacement
        # independent of calibration-file rounding and implementation helpers.
        self.left.midpoint_offset = np.array([.03,0,0])
        self.drive(.2)
        self.lock(.2)
        self.drive(.4, quaternion=z_rotation(90))
        np.testing.assert_allclose(self.left.last_position,[.17,.13,.5],atol=1e-12)
        self.drive(.6, position=(1,2,3), quaternion=z_rotation(90))
        np.testing.assert_allclose(self.left.last_position,[1.17,2.13,3.5],atol=1e-12)
        root=f'world/devices/{self.left.device.serial}/pose'
        world_pose=[vs[0] for _,p,vs in self.capture.events if p == root][-1]
        model_pose=[vs[0] for _,p,vs in self.capture.events if p == root+'/model'][-1]
        model_point=(matrix(world_pose) @ matrix(model_pose) @ np.r_[REFERENCE_POINT,1])[:3]
        np.testing.assert_allclose(model_point,self.left.trajectory.points[-1],atol=2e-7)

    def test_reset_clears_mesh_and_new_anchor_relogs_geometry_without_old_motion(self):
        self.drive(.2)
        self.lock(.2)
        self.view.reset_origins(.3,self.left.device.serial)
        self.assertFalse(self.left.model_visible)
        self.assertTrue(any(t == .3 and p == f'world/devices/{self.left.device.serial}'
                            and isinstance(vs[0],rr.Clear) for t,p,vs in self.capture.events))
        self.drive(.4, position=(10,20,30))
        self.assertIsNone(self.left.relative)
        self.lock(.4)
        self.assertEqual(len(self.left.trajectory.points),1)
        self.assertEqual(sum(abs(t-.4) < 1e-9 and any(isinstance(v,rr.Asset3D) for v in vs)
                             for t,_,vs in self.model_events(self.left)),3)

    def test_published_tcw_is_inverted_before_applying_midpoint_offset(self):
        self.left.midpoint_offset = np.array([.03,0,0])
        self.drive(.2)
        self.lock(.2)
        self.left.device = replace(self.left.device,pose_convention='T_cw')
        self.view.process(Packet(self.left.device.serial,'pose',100.4,.4,
                                 ((-2,1,-3),z_rotation(-90))))
        np.testing.assert_allclose(self.left.last_position,[1.17,2.13,3.5],atol=1e-12)

    def name_events(self):
        return [(t,vs[0]) for t,p,vs in self.capture.events
                if p == f'world/devices/{self.left.device.serial}/pose/name']

    def test_head_has_only_current_marker_and_no_fixed_start_ball(self):
        self.drive(.2)
        prefix=f'world/devices/{self.head.device.serial}'
        self.assertFalse(any(p == prefix+'/start' for _,p,_ in self.capture.events))
        self.assertTrue(any(p == prefix+'/pose/marker' for _,p,_ in self.capture.events))
        self.assertTrue(any(p.startswith(prefix+'/trajectory/') for _,p,_ in self.capture.events))

    def test_tracking_timeout_freezes_model_and_only_grays_its_name(self):
        self.drive(.2)
        self.lock(.2)
        self.drive(.4,position=(1,2,3),quaternion=z_rotation(60))
        last_position=self.left.last_position.copy()
        events_before=len(self.capture.events)
        model_events=self.model_events(self.left)
        self.view.tick(3.)
        self.assertTrue(self.left.model_visible)
        self.assertIsNone(self.left.relative)
        np.testing.assert_allclose(self.left.last_position,last_position)
        self.assertEqual(self.model_events(self.left),model_events)
        for _,path,values in self.capture.events[events_before:]:
            if self.left.device.serial in path:
                self.assertNotIn('/trajectory/',path)
                if any(isinstance(v,rr.Clear) for v in values):
                    self.assertTrue(path.endswith('/axes'))
                self.assertFalse(any(isinstance(v,rr.Transform3D) for v in values))
        stamp,label=self.name_events()[-1]
        self.assertEqual(stamp,3.)
        self.assertEqual(label.colors.as_arrow_array().to_pylist(),[0x828282FF])
        self.assertTrue(label.labels.as_arrow_array().to_pylist()[0].endswith(' Stale'))
        self.assertEqual(label.radii.as_arrow_array().to_pylist(),[0.])
        self.assertFalse(any(p.endswith('/marker') and self.left.device.serial in p
                             for _,p,_ in self.capture.events))

    def test_reanchor_restores_name_color_with_no_bridge_or_mesh_reload(self):
        self.drive(.2)
        self.lock(.2)
        active_color=self.name_events()[-1][1].colors.as_arrow_array().to_pylist()
        self.view.tick(3.)
        geometry_count=len(self.model_events(self.left))
        self.drive(3.1,position=(10,20,30))
        self.drive(3.2,position=(11,20,30))
        self.assertTrue(self.left.model_visible)
        self.assertTrue(self.left.pose_stale)
        self.assertEqual(self.name_events()[-1][1].colors.as_arrow_array().to_pylist(),[0x828282FF])
        self.lock(3.2)
        self.assertFalse(self.left.pose_stale)
        self.assertEqual(len(self.left.trajectory.points),1)
        self.assertEqual(len(self.model_events(self.left)),geometry_count)
        self.assertEqual(self.name_events()[-1][1].colors.as_arrow_array().to_pylist(),active_color)
        # Label updates are temporal: earlier valid/stale frames keep their colors.
        colors=[(t,v.colors.as_arrow_array().to_pylist()) for t,v in self.name_events()]
        self.assertEqual([c for t,c in colors if t < 1][-1],active_color)
        self.assertEqual([c for t,c in colors if t == 3.][-1],[0x828282FF])

    def test_vio_exit_is_reported_once_and_only_ended_input_is_blocked(self):
        self.drive(.2)
        self.lock(.2)
        self.lock(.2,'right_hand')
        position=self.left.last_position.copy()
        live,ended=Mock(),Mock()
        live.poll.return_value=None
        ended.poll.return_value=1
        ended.tail.return_value='publisher exited'
        processes={self.left.device.serial:ended,self.right.device.serial:live}
        reported=set()
        with redirect_stderr(io.StringIO()) as log:
            _check_vio_exits(processes,self.view,.3,reported)
            _check_vio_exits(processes,self.view,.4,reported)
        self.assertEqual(log.getvalue().count('publisher exited'),1)
        self.assertEqual(ended.poll.call_count,1)
        self.assertTrue(self.left.input_ended)
        self.assertTrue(self.left.model_visible)
        self.assertFalse(self.right.input_ended)
        self.assertFalse(self.right.pose_stale)
        submitted=len(self.worker.submitted)
        self.drive(.6,position=(10,20,30))
        self.assertEqual(len(self.worker.submitted),submitted)
        np.testing.assert_allclose(self.left.last_position,position)
        self.assertAlmostEqual(self.right.last_pose_sample,.6)
        self.lock(.6)
        self.assertIsNone(self.left.relative)

    def test_finish_preserves_geometry_and_writes_final_gray_labels_once(self):
        self.drive(.2)
        self.lock(.2)
        geometry_count=len(self.model_events(self.left))
        self.view.finish(.4)
        self.assertTrue(self.left.model_visible)
        self.assertEqual(len(self.model_events(self.left)),geometry_count)
        self.assertEqual(self.name_events()[-1][1].colors.as_arrow_array().to_pylist(),[0x828282FF])
        event_count=len(self.capture.events)
        self.view.finish(.5)
        self.assertEqual(len(self.capture.events),event_count)


if __name__ == '__main__':
    unittest.main()
