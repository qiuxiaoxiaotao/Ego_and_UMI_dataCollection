"""Upper-body geometry and temporal rendering; no hardware or GUI."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rerun as rr
import yaml

from ego_umi_DC.config import load_config, skeleton_settings
from ego_umi_DC.geometry import quaternion_matrix, quaternion_product
from ego_umi_DC.preset_visualizer import PresetVisualizer
from ego_umi_DC.replay.config import ReplayConfig
from ego_umi_DC.replay.loader import load_recording
from ego_umi_DC.replay.player import fingerprint, prepare_replay
from ego_umi_DC.replay.renderer import render_upper_body, render
from ego_umi_DC.tests.test_core import Capture
from ego_umi_DC.tests.test_replay import raw_fixture
from ego_umi_DC.transport import Packet
from ego_umi_DC.upper_body import BodyPose, ROOT, UpperBodyRenderer, estimate_upper_body, horizontal_basis
from ego_umi_DC.visualizer import placeholder


def latest(events, path, query):
    candidates = [(t, i, values[0]) for i, (t, p, values) in enumerate(events) if p == path and t <= query]
    return max(candidates, key=lambda v: v[:2])[2] if candidates else None


def strip(value):
    return np.asarray(value.strips.as_arrow_array().to_pylist()[0])


class UpperBodyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.settings = self.config.skeleton
        self.poses = {r: BodyPose(getattr(self.config.preset, r).position_m,
                                 getattr(self.config.preset, r).quaternion_xyzw)
                      for r in ("head", "left_hand", "right_hand")}

    def test_seven_segments_and_real_endpoints_with_nominal_arm_lengths(self):
        parts = estimate_upper_body(self.poses, self.settings)
        self.assertEqual(sum(len(line)-1 for line, _, _ in parts.values()), 7)
        self.assertEqual(sum(len(joints) for _, joints, _ in parts.values()), 5)
        np.testing.assert_allclose(parts['neck'][0][0], self.poses['head'].position)
        left = parts['left_hand'][0]; right = parts['right_hand'][0]
        np.testing.assert_allclose(left*[-1,1,1], right)
        self.assertAlmostEqual(np.linalg.norm(left[1]-right[1]), self.settings.shoulder_width_m)
        for role in ('left_hand','right_hand'):
            line, _, stale = parts[role]
            np.testing.assert_allclose(line[-1], self.poses[role].position)
            self.assertAlmostEqual(np.linalg.norm(line[2]-line[1]), self.settings.upper_arm_m)
            self.assertAlmostEqual(np.linalg.norm(line[3]-line[2]), self.settings.forearm_m)
            self.assertLess(line[2,2], line[1,2])
            self.assertFalse(stale)

    def test_yaw_rotates_body_but_nodding_keeps_shoulders_level(self):
        qz = np.array([0,0,math.sqrt(.5),math.sqrt(.5)])
        R = quaternion_matrix(qz)
        shift = np.array([2.,3.,4.])
        moved = {r: BodyPose(R@p.position+shift, quaternion_product(qz,p.quaternion)) for r,p in self.poses.items()}
        expected = estimate_upper_body(self.poses, self.settings)
        for role, (line, _, _) in estimate_upper_body(moved, self.settings).items():
            np.testing.assert_allclose(line, expected[role][0]@R.T+shift, atol=1e-12)
        for angle in (-180, -110, -90, 0, 90, 180):
            q = [math.sin(math.radians(angle)/2),0,0,math.cos(math.radians(angle)/2)]
            right, forward = horizontal_basis(q)
            np.testing.assert_allclose(right, [1,0,0], atol=1e-12)
            np.testing.assert_allclose(forward, [0,1,0], atol=1e-12)

    def test_degenerate_and_far_targets_do_not_move_device_endpoints(self):
        shoulder = estimate_upper_body(self.poses, self.settings)['left_hand'][0][1]
        for target in (shoulder, shoulder+[0,0,1e-10], shoulder+[0,0,3], shoulder+[10,0,0]):
            poses = dict(self.poses, left_hand=BodyPose(target, [0,0,0,1]))
            line = estimate_upper_body(poses, self.settings)['left_hand'][0]
            self.assertTrue(np.isfinite(line).all())
            np.testing.assert_allclose(line[-1], target)
        right, forward = horizontal_basis([0,math.sqrt(.5),0,math.sqrt(.5)])
        self.assertTrue(np.isfinite(right).all() and np.isfinite(forward).all())

    def test_partial_selection_and_temporal_clear_never_invent_devices(self):
        for roles in (('head',), ('left_hand','right_hand')):
            self.assertFalse(estimate_upper_body({r:self.poses[r] for r in roles},self.settings))
        renderer = UpperBodyRenderer(self.settings)
        events = []
        emit = lambda t,p,*v: events.append((t,p,v))
        renderer.log(1., {r:self.poses[r] for r in ('head','left_hand')}, emit)
        self.assertEqual(set(renderer.cache), {'neck','left_hand'})
        renderer.log(2., {}, emit)
        self.assertIsInstance(latest(events,ROOT+'/left_hand',2.),rr.Clear)
        self.assertIsInstance(latest(events,ROOT+'/left_hand/bones',1.),rr.LineStrips3D)
        self.assertFalse(estimate_upper_body(self.poses,replace(self.settings,enabled=False)))

    def test_live_midpoint_endpoint_temporary_loss_and_permanent_freeze(self):
        cfg = replace(self.config,devices=tuple(replace(d,pose_convention='T_wc') for d in self.config.devices))
        sink = Capture(); view = PresetVisualizer(cfg,sink); jpg = placeholder('OFFLINE')
        def feed(role,t,epoch=1,valid=True,p=(0,0,0),loss=0):
            d=next(d for d in cfg.devices if d.role==role)
            view.process(Packet(d.serial,'image',100+t,t,(jpg,jpg)))
            view.process(Packet(d.serial,'pose',100+t,t,(p,[0,0,0,1]),epoch,valid,loss))
        try:
            for role in self.poses:feed(role,0.)
            for role, hand in view.hands.items():
                line = strip(latest(sink.events,ROOT+f'/{role}/bones',.01))
                np.testing.assert_allclose(line[-1],hand.last_position,atol=1e-7)
            before=len(sink.events)
            feed('left_hand',.1,valid=False,loss=1)
            self.assertFalse(any(p.startswith(ROOT) for _,p,_ in sink.events[before:]))
            feed('left_hand',.2,loss=1,p=(.1,0,0))
            feed('left_hand',.3,epoch=2,valid=False,loss=2)
            old=view.hands['left_hand'].last_position.copy()
            feed('left_hand',.4,epoch=2,p=(9,9,9),loss=2)
            feed('right_hand',.4,p=(.2,0,0))
            line=latest(sink.events,ROOT+'/left_hand/bones',.5)
            np.testing.assert_allclose(strip(line)[-1],old,atol=1e-7)
            left_color=line.colors.as_arrow_array().to_pylist()
            right_color=latest(sink.events,ROOT+'/right_hand/bones',.5).colors.as_arrow_array().to_pylist()
            self.assertNotEqual(left_color,right_color)
            np.testing.assert_allclose(view.hands['left_hand'].last_position,old)
        finally:
            view.close()

    def test_replay_merges_times_and_seeking_does_not_show_future_positions(self):
        with tempfile.TemporaryDirectory() as folder:
            data=load_recording(raw_fixture(folder,count=8),'raw')
            hand=data.devices[1]
            hand.times=hand.times+.1
            events=[]
            render_upper_body(data,lambda t,p,*v:events.append((t,p,v)))
            self.assertIsNone(latest(events,ROOT+'/left_hand/bones',.05))
            for query in (.3,.1,.5,.2):
                arm=strip(latest(events,ROOT+'/left_hand/bones',query))
                idx=np.searchsorted(hand.times,query,side='right')-1
                np.testing.assert_allclose(arm[-1],hand.poses[idx,:3],atol=1e-6)
            paths={p for _,p,_ in events}
            self.assertEqual(len(paths),6)  # three fixed parts, no red history entities
            final=max(t for t,_,_ in events)
            self.assertNotEqual(latest(events,ROOT+'/left_hand/bones',final).colors.as_arrow_array().to_pylist(),
                                latest(events,ROOT+'/left_hand/bones',.3).colors.as_arrow_array().to_pylist())

    def test_current_preferences_override_old_display_settings_and_invalidate_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root=raw_fixture(Path(folder)/'capture',count=4,roles=('head','left_hand'))
            path=root/'recording.json';saved=json.loads(path.read_text())
            saved['viewer_config']={'settings':{'trajectory_seconds':10},'skeleton':{'enabled':False}}
            path.write_text(json.dumps(saved))
            before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            options=ReplayConfig('raw',Path(folder)/'cache','4GiB')
            with patch('ego_umi_DC.vio_launcher.resolve_rerun',return_value='/bin/rerun'), \
                 patch('ego_umi_DC.replay.player.render',wraps=render) as rendered:
                prepared=prepare_replay(root,options,viewer_config=self.config,progress=lambda message:None)
                data=rendered.call_args.args[0]
                self.assertEqual(data.config.settings.trajectory_seconds,5.)
                self.assertTrue(data.config.skeleton.enabled)
                self.assertGreater(prepared.path.stat().st_size,0)
            key=fingerprint(data)
            data.config=replace(data.config,skeleton=replace(data.config.skeleton,shoulder_width_m=.5))
            self.assertNotEqual(key,fingerprint(data))
            self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_configuration_validates_estimated_dimensions(self):
        for raw in ({'enabled':'yes'}, {'upper_arm_m':0}, {'shoulder_width_m':float('nan')}, {'forearm_m':True}):
            with self.assertRaises(ValueError):skeleton_settings(raw)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.yaml'
            raw=asdict(self.config);raw['skeleton']['enabled']=False
            path.write_text(yaml.safe_dump(raw))
            self.assertFalse(load_config(path).skeleton.enabled)
        self.assertEqual(self.config.settings.trajectory_seconds,5.)


if __name__ == '__main__':
    unittest.main()
