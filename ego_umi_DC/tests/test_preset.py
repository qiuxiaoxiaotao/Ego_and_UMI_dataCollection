"""Preset placement, temporary recovery, and terminal map reset (no cameras)."""
from dataclasses import replace, asdict
import math
import tempfile
from pathlib import Path
import unittest

import numpy as np
import yaml
import rerun as rr

from ego_umi_DC.config import load_config
from ego_umi_DC.geometry import quaternion_matrix, matrix_quaternion
from ego_umi_DC.gripper_model import BASE_IN_REFERENCE
from ego_umi_DC.preset_visualizer import PresetVisualizer
from ego_umi_DC.recording.controller import anchor_snapshot
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.transport import Packet, parse_pose
from ego_umi_DC.visualizer import placeholder
from ego_umi_DC.startup_config import selected_config, Selection, StartupConfig
from ego_umi_DC.vio_launcher import LaunchSession, Readiness


class PresetTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config = replace(self.config, devices=tuple(replace(d, pose_convention="T_wc") for d in self.config.devices))
        self.output = Capture()
        self.view = PresetVisualizer(self.config, self.output)
        self.jpeg = placeholder("OFFLINE TEST")
        self.q = matrix_quaternion(np.array([[0.,-1,0],[1,0,0],[0,0,1]]))

    def tearDown(self):
        self.view.close()

    def packets(self, t, role=0, p=None, valid=True, loss=7, epoch=2, q=None):
        d = self.config.devices[role]
        return [Packet(d.serial, "image", 100+t, t, (self.jpeg,self.jpeg)),
                Packet(d.serial, "pose", 100+t, t,
                       (np.array([4.,5.,6.]) if p is None else p, self.q if q is None else q),epoch,valid,loss)]

    def feed(self, t, **kw):
        self.view.process_batch(self.packets(t, **kw))

    def test_approved_positions_orientations_and_urdf_stand_upright(self):
        self.assertTrue(self.config.preset.enabled)
        self.assertFalse(self.config.aprilgrid.enabled)
        for i,d in enumerate(self.config.devices):
            self.feed(0.,role=i)
            s=self.view.states[d.serial];preset=getattr(self.config.preset,d.role)
            np.testing.assert_allclose(s.last_position,preset.position_m,atol=1e-12)
            R=s.relative.matrix@quaternion_matrix(self.q)
            np.testing.assert_allclose(R@np.array([0,0,1]),[0,math.cos(math.radians(20)),-math.sin(math.radians(20))],atol=1e-12)
            if i:
                np.testing.assert_allclose((R@BASE_IN_REFERENCE[:3,:3])[:,2],[0,0,1],atol=1e-12)
            self.assertEqual(len(s.trajectory.points),1)
        self.assertIsNone(self.view.worker)

    def test_initial_pose_uses_latest_batch_then_keeps_real_motion(self):
        packets=[]
        for i in range(8): packets.extend(self.packets(i*.1,p=np.array([i,2.,3.])))
        self.view.process_batch(packets)
        s=self.view.head
        np.testing.assert_allclose(s.relative.origin,[7,2,3])
        self.assertEqual(len(s.trajectory.points),1)
        self.feed(.8,p=np.array([7.1,2.2,3.3]))
        np.testing.assert_allclose(s.last_position,s.relative.matrix@np.array([.1,.2,.3]),atol=1e-12)
        snap=anchor_snapshot(self.view,[s.device],.8)['head']
        self.assertEqual(snap['map_rebuild'],'freeze_until_restart')
        self.assertEqual(snap['temporary_tracking_loss'],'hold_color_and_resume')
        self.assertEqual(snap['initial_pose']['position_m'],(0.,0.,0.))

    def test_temporary_loss_keeps_color_and_resumes_with_original_transform(self):
        self.feed(0.,role=1)
        hand=self.view.states[self.config.devices[1].serial]
        initial=hand.last_position.copy();anchor=hand.relative;index=len(self.output.events)
        self.feed(.1,role=1,valid=False,loss=8)
        self.assertIn(hand.device.serial,self.view.waiting)
        self.assertFalse(self.view.frozen)
        self.assertFalse(hand.pose_stale)
        np.testing.assert_allclose(hand.last_position,initial)
        with self.assertRaisesRegex(ValueError,'恢复'):
            anchor_snapshot(self.view,[hand.device],.1)
        # Neither a gray label nor a changed model is emitted while waiting.
        self.assertFalse(any(p.startswith('world/') for _,p,_ in self.output.events[index:]))
        self.feed(.2,role=1,p=np.array([4.2,5.,6.]),loss=8)
        self.assertIs(hand.relative,anchor)
        self.assertFalse(self.view.waiting)
        np.testing.assert_allclose(hand.last_position,initial+anchor.matrix@np.array([.2,0,0]))
        self.assertEqual(len(hand.trajectory.points),1)  # no invented line through the gap

    def test_map_rebuild_freezes_only_one_and_rgb_keeps_running(self):
        for i in range(3):self.feed(0.,role=i)
        hand=self.view.states[self.config.devices[1].serial]
        initial=hand.last_position.copy();index=len(self.output.events)
        self.feed(.1,role=1,valid=False,loss=8,epoch=3)
        self.assertIn(hand.device.serial,self.view.frozen)
        self.assertTrue(hand.pose_stale and hand.model_visible)
        self.feed(.2,role=1,p=np.array([9.,9.,9.]),loss=8,epoch=3)
        self.view.reset_origins(.3,hand.device.serial)
        self.feed(.4,role=1,loss=8,epoch=3)
        np.testing.assert_allclose(hand.last_position,initial)
        self.assertAlmostEqual(hand.last_image_sample,.4)
        self.feed(.4,role=2,p=np.array([4.1,5.,6.]))
        self.assertNotIn(self.config.devices[2].serial,self.view.frozen)
        with self.assertRaisesRegex(ValueError,'冻结'):
            anchor_snapshot(self.view,[hand.device],.4)
        for _,p,vs in self.output.events[index:]:
            if p==f'world/devices/{hand.device.serial}/pose':
                self.assertFalse(any(isinstance(v,rr.Clear) for v in vs))

    def test_missed_loss_and_long_timeout_can_resume_but_new_map_latches(self):
        for i in range(3):self.feed(0.,role=i)
        self.feed(.1,role=0,loss=8)  # recovered status, missing invalid event
        self.feed(.1,role=1,epoch=3)  # replacement map
        self.view.tick(2.)  # missing stream, no valid packet to report loss
        head,hand,right=[self.view.states[d.serial] for d in self.config.devices]
        self.assertEqual(self.view.frozen,{hand.device.serial})
        self.assertEqual(self.view.waiting,{head.device.serial,right.device.serial})
        self.assertFalse(head.pose_stale or right.pose_stale)
        old=[s.last_position.copy() for s in (head,hand,right)]
        for i in range(3):self.feed(2.1,role=i,p=np.array([4.1,5.,6.]),loss=8)
        np.testing.assert_allclose(hand.last_position,old[1])
        self.assertFalse(self.view.waiting)
        for s,p in ((head,old[0]),(right,old[2])):
            np.testing.assert_allclose(s.last_position,p+s.relative.matrix@np.array([.1,0,0]))

    def test_clock_reset_alone_does_not_change_preset_or_freeze(self):
        self.feed(0.)
        anchor=self.view.head.relative
        for packet in self.packets(.2):
            self.view.process(replace(packet,device_time=1.))
        self.assertIs(self.view.head.relative,anchor)
        self.assertFalse(self.view.frozen or self.view.waiting)
        self.assertFalse(self.view.head.pose_stale)

    def test_hand_turn_preserves_midpoint_motion_and_vio_orientation(self):
        self.feed(0.,role=1)
        state=self.view.states[self.config.devices[1].serial]
        p=np.array([4.1,5.2,6.3]);q=np.array([0.,0.,0.,1.])
        self.feed(.1,role=1,p=p,q=q)
        expected_p,expected_q=state.relative.apply(p+state.midpoint_offset,q)
        np.testing.assert_allclose(state.last_position,expected_p)
        transforms=[v for _,path,values in self.output.events if path==f'world/devices/{state.device.serial}/pose'
                    for v in values if isinstance(v,rr.Transform3D)]
        actual_q=transforms[-1].quaternion.as_arrow_array().to_pylist()[0]
        np.testing.assert_allclose(quaternion_matrix(actual_q),quaternion_matrix(expected_q),atol=1e-6)

    def test_initial_invalid_status_is_not_counted_as_post_start_loss(self):
        self.feed(0.,valid=False,loss=20)
        self.assertFalse(self.view.frozen)
        self.feed(.1,loss=20)
        self.assertIsNotNone(self.view.head.relative)
        self.assertFalse(self.view.frozen)

    def test_role_presets_survive_different_serials_and_partial_selection(self):
        selection=Selection('right_hand','replacement123',Path('/params/replacement123.yaml'))
        cfg=selected_config(self.config,[selection])
        self.assertEqual(cfg.devices[0].serial,'replacement123')
        self.assertEqual(cfg.preset.right_hand.position_m,(.25,.30,-.331))
        session=LaunchSession(cfg,StartupConfig(),[selection],'/bin/rerun')
        env=session.processes['replacement123'].env
        self.assertEqual(env['VIO_ENV_BOARD'],'0')
        self.assertEqual(env['VIO_BOARD_ENDPOINT'],'')
        self.assertEqual(env['VIO_POSE_STATUS'],'1')
        self.assertEqual(env['VIO_STABLE_WORLD'],'1')

    def test_config_rejects_both_modes_and_bad_pose(self):
        for edit in ('both','nan','quaternion'):
            data=asdict(self.config)
            if edit=='both':data['aprilgrid']['enabled']=True
            elif edit=='nan':data['preset']['head']['position_m']=[0,0,float('nan')]
            else:data['preset']['head']['quaternion_xyzw']=[0,0,0,0]
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'config.yaml';p.write_text(yaml.safe_dump(data))
                with self.assertRaises(ValueError):load_config(p)

    def test_status_wire_uint64_and_readiness(self):
        p=parse_pose('s',b'1 0 0 0 0 0 0 1 18446744073709551615 0 17',.1)
        self.assertFalse(p.pose_valid);self.assertEqual(p.loss_count,17)
        self.assertEqual(p.pose_epoch,2**64-1)
        for suffix in (b'2 0',b'1 -1',b'1 18446744073709551616'):
            with self.assertRaises(ValueError):parse_pose('s',b'1 0 0 0 0 0 0 1 1 '+suffix,0)
        ready=Readiness(self.config.devices,StartupConfig())
        ready.observe(self.packets(0.)[1]);self.assertTrue(ready.states[self.config.devices[0].serial].poses)
        ready.observe(self.packets(.1,valid=False,loss=8)[1])
        self.assertFalse(ready.states[self.config.devices[0].serial].poses)


if __name__ == '__main__': unittest.main()
